# Copyright 2021-2023 AIPlan4EU project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""This module defines an interface for generic external FOND planners."""

from abc import abstractmethod
import tempfile
import os
import time
import unified_planning as up
import unified_planning.engines as engines
from unified_planning.engines.engine import OperationMode
import unified_planning.engines.mixins as mixins
from unified_planning.engines.results import (
    LogLevel,
    LogMessage,
    PlanGenerationResult,
    PlanGenerationResultStatus,
)
from unified_planning.engines.pddl_planner import run_command
from unified_planning.io import PDDLWriter
from typing import IO, Callable, List, Optional, Tuple, Union


class FONDPDDLPlanner(engines.engine.Engine, mixins.OneshotPlannerMixin):
    """Interface for FOND planners invoked through a subprocess call."""

    def __init__(self, needs_requirements: bool = True, rewrite_bool_assignments=False):
        engines.engine.Engine.__init__(self)
        mixins.OneshotPlannerMixin.__init__(self)
        self._mode_running = OperationMode.ONESHOT_PLANNER
        self._needs_requirements = needs_requirements
        self._rewrite_bool_assignments = rewrite_bool_assignments
        self._process = None
        self._writer = None

    @abstractmethod
    def _get_cmd(self, domain_filename: str, problem_filename: str, output_dir: str) -> List[str]:
        """Returns the command used to solve the given FOND PDDL files."""
        raise NotImplementedError

    @abstractmethod
    def _policy_from_files(
        self,
        problem: "up.model.Problem",
        output_dir: str,
        get_item_named: Callable[[str], "up.io.pddl_writer.WithName"],
        retval: Optional[int] = None,
        domain_pddl: Optional[str] = None,
        problem_pddl: Optional[str] = None,
    ) -> Optional["up.plans.Plan"]:
        """Parses planner output files and returns the generated policy-like plan."""
        raise NotImplementedError

    def _solve(
        self,
        problem: "up.model.AbstractProblem",
        heuristic: Optional[Callable[["up.model.state.State"], Optional[float]]] = None,
        timeout: Optional[float] = None,
        output_stream: Optional[Union[Tuple[IO[str], IO[str]], IO[str]]] = None,
    ) -> "up.engines.results.PlanGenerationResult":
        assert isinstance(problem, up.model.Problem)
        pddl_writer = PDDLWriter(
            problem, self._needs_requirements, self._rewrite_bool_assignments
        )
        self._writer = pddl_writer
        if hasattr(output_stream, "pddl_writer"):
            setattr(output_stream, "pddl_writer", pddl_writer)

        policy_plan: Optional["up.plans.Plan"] = None
        logs: List[LogMessage] = []
        with tempfile.TemporaryDirectory() as tempdir:
            domain_filename = os.path.join(tempdir, "domain.pddl")
            problem_filename = os.path.join(tempdir, "problem.pddl")
            pddl_writer.write_domain(domain_filename)
            pddl_writer.write_problem(problem_filename)
            with open(domain_filename, encoding="utf-8") as d_file:
                domain_pddl = d_file.read()
            with open(problem_filename, encoding="utf-8") as p_file:
                problem_pddl = p_file.read()

            cmd = self._get_cmd(domain_filename, problem_filename, tempdir)
            process_start = time.time()
            timeout_occurred, (proc_out, proc_err), retval = run_command(
                self,
                cmd,
                output_stream=output_stream,
                timeout=timeout,
                cwd=tempdir,
            )
            process_end = time.time()

            logs.append(LogMessage(LogLevel.INFO, "".join(proc_out)))
            logs.append(LogMessage(LogLevel.ERROR, "".join(proc_err)))

            policy_plan = self._policy_from_files(
                problem,
                tempdir,
                pddl_writer.get_item_named,
                retval=retval,
                domain_pddl=domain_pddl,
                problem_pddl=problem_pddl,
            )

            metrics = {"engine_internal_time": str(process_end - process_start)}
            if timeout_occurred and retval != 0:
                return PlanGenerationResult(
                    PlanGenerationResultStatus.TIMEOUT,
                    plan=policy_plan,
                    engine_name=self.name,
                    log_messages=logs,
                    metrics=metrics,
                )

        status = self._result_status(problem, policy_plan, retval, logs)
        return PlanGenerationResult(
            status,
            policy_plan,
            engine_name=self.name,
            log_messages=logs,
            metrics=metrics,
        )

    @abstractmethod
    def _result_status(
        self,
        problem: "up.model.Problem",
        plan: Optional["up.plans.Plan"],
        retval: int,
        log_messages: Optional[List[LogMessage]] = None,
    ) -> PlanGenerationResultStatus:
        """Returns the status corresponding to the parsed policy output."""
        raise NotImplementedError
