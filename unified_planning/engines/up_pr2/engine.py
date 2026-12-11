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

import os
import re
import logging
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

import unified_planning as up
from unified_planning.engines.fond_pddl_planner import FONDPDDLPlanner
from unified_planning.engines.results import LogMessage, PlanGenerationResultStatus
from unified_planning.exceptions import UPException, UPUsageError
from unified_planning.model.problem_kind import ProblemKind


logger = logging.getLogger(__name__)

PR2_STRONG_CYCLIC_EXIT_CODE = 9
PR2_STRONG_EXIT_CODE = 10
PR2_NOT_STRONG_CYCLIC_EXIT_CODE = 11
_STRONG_CYCLIC_MESSAGE = "Strong cyclic solution found."
_UNREACHABLE_MESSAGE = "No relaxed solution! Generating unsolvable task..."
_NO_STRONG_CYCLIC_MESSAGES = (
    "No strong cyclic plan exists.",
    "No strong (a)cyclic solution found.",
)


def _discover_pr2_root() -> Optional[Path]:
    local_candidate = Path(__file__).resolve().parent / "pr2" / "pr2"
    if local_candidate.is_file():
        return local_candidate.parent
    return None


_FD_ACTION_SUFFIX = re.compile(r"(?:__or_variant\d+|_ver\d+)+$")


def _strip_fd_action_suffix(action_name: str) -> str:
    """The action's own name: PR2's translator appends ``__or_variant<n>`` to each variant of an action with a disjunctive
    precondition and ``_ver<n>`` to each version of one with several, only at the end."""
    return _FD_ACTION_SUFFIX.sub("", action_name)


def _negate_literal(literal: str) -> str:
    """Return the syntactic negation of a SAS-style literal.

    Handles both ``foo(args)`` -> ``not(foo(args))`` and the inverse
    (``not(foo(args))`` -> ``foo(args)``). Used to expand PR2's synthetic
    ``<none of those>`` mutex-group catch-all into the conjunction of
    negated sibling atoms.
    """
    text = literal.strip()
    if text.startswith("not(") and text.endswith(")"):
        return text[4:-1].strip()
    return f"not({text})"


def _parse_sas_mapping(sas_path: str) -> Tuple[Dict[str, str], Dict[str, FrozenSet[str]]]:
    """Parse the FD-translator SAS file used by PR2.

    Returns
    -------
    mapping : ``Dict[str, str]``
        ``"<varname>:<idx>"`` -> literal string. For mutex groups of size
        2, the synthetic ``<none of those>`` slot is collapsed to
        ``!other_atom`` (legacy behaviour). For mutex groups of size
        >= 3, the placeholder slot maps to a sentinel of the form
        ``"<none of those>@<varname>"`` so that downstream parsing can
        look it up in ``placeholder_expansion``.
    placeholder_expansion : ``Dict[str, FrozenSet[str]]``
        Sentinel -> conjunction of negated sibling atoms representing the
        meaning of the catch-all slot ("none of the listed atoms hold").
    """
    mapping: Dict[str, str] = {}
    placeholder_expansion: Dict[str, FrozenSet[str]] = {}
    try:
        with open(sas_path, encoding="utf-8") as f:
            lines = [line.rstrip("\n") for line in f.readlines()]
    except OSError as err:
        logger.warning("Could not read SAS mapping file '%s': %s", sas_path, err)
        return mapping, placeholder_expansion

    idx = 0
    for i, line in enumerate(lines):
        if "end_metric" in line:
            idx = i + 1
            break

    while idx < len(lines) and "begin_state" not in lines[idx]:
        if lines[idx] != "begin_variable":
            idx += 1
            continue

        idx += 1
        name = lines[idx]
        idx += 2
        try:
            num_values = int(lines[idx])
        except (ValueError, IndexError) as err:
            logger.warning("Malformed SAS variable section in '%s' at line %s: %s", sas_path, idx + 1, err)
            break
        idx += 1

        values: List[str] = []
        for _ in range(num_values):
            raw = lines[idx]
            idx += 1
            if raw.startswith("NegatedAtom"):
                values.append(f"not({raw.split('Atom ', 1)[-1]})")
            else:
                values.append(raw.split("Atom ", 1)[-1])

        if len(values) == 2:
            if values[0] == "<none of those>":
                values[0] = f"!{values[1]}"
            elif values[1] == "<none of those>":
                values[1] = f"!{values[0]}"
        elif len(values) >= 3 and "<none of those>" in values:
            # Mutex group with 3+ atoms: the catch-all slot means "none of
            # the sibling atoms hold". Expand it to the conjunction of
            # ``not(sibling)`` literals so downstream consumers (BT
            # builder, policy graph, simulator, causal analysis) never
            # see the raw placeholder string.
            sibling_negations = frozenset(
                _negate_literal(v) for v in values if v != "<none of those>"
            )
            sentinel = f"<none of those>@{name}"
            placeholder_expansion[sentinel] = sibling_negations
            values = [sentinel if v == "<none of those>" else v for v in values]

        for value_idx, value in enumerate(values):
            mapping[f"{name}:{value_idx}"] = value

        if idx < len(lines) and lines[idx] == "end_variable":
            idx += 1

    return mapping, placeholder_expansion


def _parse_policy_file(
    file_path: str,
    mapping: Dict[str, str],
    placeholder_expansion: Optional[Dict[str, FrozenSet[str]]] = None,
) -> List[Tuple[FrozenSet[str], str, str, Tuple[str, ...]]]:
    entries: List[Tuple[FrozenSet[str], str, str, Tuple[str, ...]]] = []
    expansion = placeholder_expansion or {}

    try:
        with open(file_path, encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
    except OSError as err:
        logger.warning("Could not read policy file '%s': %s", file_path, err)
        return entries

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("If"):
            logger.warning("Skipping malformed policy line in '%s': %s", file_path, line)
            i += 1
            continue

        items = line.split(" ")[2:]
        literal_set: set = set()
        for item in items:
            mapped = mapping.get(item, item)
            if mapped in expansion:
                literal_set.update(expansion[mapped])
            else:
                literal_set.add(mapped)
        literals = frozenset(literal_set)

        i += 1
        if i >= len(lines):
            logger.warning("Incomplete policy entry in '%s' after line: %s", file_path, line)
            break

        action_line = lines[i]
        action_part = action_line.split(": ", 1)[-1].strip()
        if " / " in action_part:
            action_part = action_part.split(" / ", 1)[0].strip()

        action_tokens = action_part.split()
        if not action_tokens:
            logger.warning("Skipping policy entry with empty action in '%s': %s", file_path, action_line)
            i += 1
            continue

        action_name = _strip_fd_action_suffix(action_tokens[0])
        action_args = tuple(action_tokens[1:])
        entries.append((literals, " ".join([action_name, *action_args]).strip(), action_name, action_args))
        i += 1

    return entries


def _parse_condition_literal(literal: str) -> Tuple[str, List[str], bool]:
    text = literal.strip()
    is_negative = False

    if text.startswith("not(") and text.endswith(")"):
        is_negative = True
        text = text[4:-1].strip()
    elif text.startswith("!"):
        is_negative = True
        text = text[1:].strip()
    elif text.startswith("not "):
        is_negative = True
        text = text[4:].strip()

    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()

    if text.startswith("Atom "):
        text = text[5:].strip()

    if "(" in text and text.endswith(")"):
        name, args_text = text.split("(", 1)
        args = [a.strip() for a in args_text[:-1].split(",") if a.strip()]
    else:
        tokens = text.replace(",", " ").split()
        if not tokens:
            raise ValueError("empty literal")
        name = tokens[0]
        args = tokens[1:]

    return name.strip(), args, is_negative


class UPPR2Engine(FONDPDDLPlanner):
    """PR2 FOND planner integrated as a UP Oneshot engine."""

    def __init__(
        self,
        pr2_root: Optional[str] = None,
        disable_object_sampling: bool = True,
        extra_args: Optional[List[str]] = None,
    ):
        super().__init__(needs_requirements=True, rewrite_bool_assignments=False)
        env_pr2_root = os.environ.get("PR2_ROOT")
        resolved_root: Optional[Path] = None
        if pr2_root is not None:
            resolved_root = Path(pr2_root)
        elif env_pr2_root:
            resolved_root = Path(env_pr2_root)
        else:
            resolved_root = _discover_pr2_root()

        self._pr2_root = resolved_root
        self._disable_object_sampling = disable_object_sampling
        self._extra_args = list(extra_args) if extra_args is not None else []

    @property
    def name(self) -> str:
        return "pr2"

    @staticmethod
    def supported_kind() -> ProblemKind:
        supported_kind = ProblemKind()
        supported_kind.set_problem_class("ACTION_BASED")
        supported_kind.set_effects_kind("NON_DETERMINISTIC_EFFECTS")
        supported_kind.set_typing("FLAT_TYPING")
        supported_kind.set_typing("HIERARCHICAL_TYPING")
        supported_kind.set_conditions_kind("NEGATIVE_CONDITIONS")
        supported_kind.set_conditions_kind("DISJUNCTIVE_CONDITIONS")
        supported_kind.set_conditions_kind("EQUALITIES")
        supported_kind.set_conditions_kind("EXISTENTIAL_CONDITIONS")
        supported_kind.set_conditions_kind("UNIVERSAL_CONDITIONS")
        supported_kind.set_effects_kind("CONDITIONAL_EFFECTS")
        supported_kind.set_effects_kind("FORALL_EFFECTS")
        supported_kind.set_initial_state("UNDEFINED_INITIAL_SYMBOLIC")
        return supported_kind

    @staticmethod
    def supports(problem_kind):
        return problem_kind <= UPPR2Engine.supported_kind()

    def _get_cmd(self, domain_filename: str, problem_filename: str, output_dir: str) -> List[str]:
        if self._pr2_root is None:
            raise UPUsageError(
                "Unable to locate PR2 root automatically. Set PR2_ROOT or pass pr2_root to the engine constructor."
            )

        pr2_script = self._pr2_root / "pr2"
        if not pr2_script.is_file():
            raise UPUsageError(f"PR2 script not found at: {pr2_script}")

        cmd = [str(pr2_script)]
        if self._disable_object_sampling:
            cmd.append("--disable-object-sampling")
        cmd.extend([domain_filename, problem_filename])
        cmd.extend(self._extra_args)
        return cmd

    def _policy_from_files(
        self,
        problem: "up.model.Problem",
        output_dir: str,
        get_item_named: Callable[[str], "up.io.pddl_writer.WithName"],
        retval: Optional[int] = None,
        domain_pddl: Optional[str] = None,
        problem_pddl: Optional[str] = None,
    ) -> Optional["up.plans.Plan"]:
        sas_path = os.path.join(output_dir, "output.sas")
        policy_path = os.path.join(output_dir, "policy.out")
        fsap_path = os.path.join(output_dir, "policy.fsap")
        if not os.path.exists(sas_path):
            logger.warning("Expected PR2 translator output is missing: %s", sas_path)

        mapping, placeholder_expansion = _parse_sas_mapping(sas_path)
        policy_entries = _parse_policy_file(policy_path, mapping, placeholder_expansion)
        fsap_entries = _parse_policy_file(fsap_path, mapping, placeholder_expansion)

        policy_rules: List[up.plans.PolicyRule] = []
        for literals, _, action_name, action_args in policy_entries:
            if action_name == "goal":
                continue
            ai = self._resolve_action_instance(problem, get_item_named, action_name, action_args)
            if ai is None:
                logger.warning(
                    "Skipping policy rule with unresolved action '%s %s'",
                    action_name,
                    " ".join(action_args),
                )
                continue
            condition = self._resolve_condition(problem, get_item_named, literals)
            policy_rules.append(
                up.plans.PolicyRule(
                    condition,
                    ai,
                    action_name=action_name,
                    action_args=action_args,
                    raw_condition_literals=literals,
                )
            )

        fsaps: List[up.plans.ForbiddenStateActionPair] = []
        for literals, _, action_name, action_args in fsap_entries:
            ai = self._resolve_action_instance(problem, get_item_named, action_name, action_args)
            if ai is None:
                logger.warning(
                    "Skipping FSAP with unresolved action '%s %s'",
                    action_name,
                    " ".join(action_args),
                )
                continue
            condition = self._resolve_condition(problem, get_item_named, literals)
            fsaps.append(
                up.plans.ForbiddenStateActionPair(
                    condition,
                    ai,
                    action_name=action_name,
                    action_args=action_args,
                    raw_condition_literals=literals,
                )
            )

        return up.plans.PolicyPlan(
            policy=policy_rules,
            fsaps=fsaps,
            is_strong_cyclic=retval in (PR2_STRONG_CYCLIC_EXIT_CODE, PR2_STRONG_EXIT_CODE),
            environment=problem.environment,
            domain_pddl=domain_pddl,
            problem_pddl=problem_pddl,
        )

    def _result_status(
        self,
        problem: "up.model.Problem",
        plan: Optional["up.plans.Plan"],
        retval: int,
        log_messages: Optional[List[LogMessage]] = None,
    ) -> PlanGenerationResultStatus:
        text = ""
        if log_messages is not None:
            text = "\n".join(m.message for m in log_messages)

        # The search's exit code is the verdict. When PR2 finds no strong cyclic policy it still writes its best
        # policy (exit 11, "No strong cyclic plan exists."): that is not a solution.
        if retval in (PR2_STRONG_CYCLIC_EXIT_CODE, PR2_STRONG_EXIT_CODE):
            if isinstance(plan, up.plans.PolicyPlan) and len(plan.policy) > 0:
                return PlanGenerationResultStatus.SOLVED_SATISFICING
            return PlanGenerationResultStatus.INTERNAL_ERROR

        if retval == PR2_NOT_STRONG_CYCLIC_EXIT_CODE:
            return PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY

        if _UNREACHABLE_MESSAGE in text:      # the translator proved the goal unreachable (the search then crashes)
            return PlanGenerationResultStatus.UNSOLVABLE_PROVEN

        if retval != 0:
            return PlanGenerationResultStatus.INTERNAL_ERROR

        # Exit 0: a wrapper that drops the search's exit code (an older pr2 script); read PR2's messages instead.
        if any(m in text for m in _NO_STRONG_CYCLIC_MESSAGES):
            return PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY
        if _STRONG_CYCLIC_MESSAGE in text and isinstance(plan, up.plans.PolicyPlan) and len(plan.policy) > 0:
            plan._is_strong_cyclic = True
            return PlanGenerationResultStatus.SOLVED_SATISFICING
        return PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY

    def _resolve_action_instance(
        self,
        problem: "up.model.Problem",
        get_item_named: Callable[[str], "up.io.pddl_writer.WithName"],
        action_name: str,
        action_args: Tuple[str, ...],
    ) -> Optional["up.plans.ActionInstance"]:
        try:
            maybe_action = get_item_named(action_name)
        except UPException:
            maybe_action = None

        action = None
        if isinstance(maybe_action, up.model.Action):
            action = maybe_action
        else:
            try:
                action = problem.action(action_name)
            except Exception:
                return None

        actual_parameters = []
        em = problem.environment.expression_manager
        for arg in action_args:
            try:
                maybe_obj = get_item_named(arg)
                if isinstance(maybe_obj, up.model.Object):
                    actual_parameters.append(em.ObjectExp(maybe_obj))
                    continue
            except UPException:
                pass
            try:
                actual_parameters.append(em.ObjectExp(problem.object(arg)))
            except Exception:
                logger.warning(
                    "Could not resolve action argument '%s' for action '%s'",
                    arg,
                    action_name,
                )
                return None

        try:
            return up.plans.ActionInstance(action, tuple(actual_parameters))
        except Exception:
            logger.warning(
                "Could not create ActionInstance for action '%s' with args %s",
                action_name,
                action_args,
            )
            return None

    def _resolve_condition(
        self,
        problem: "up.model.Problem",
        get_item_named: Callable[[str], "up.io.pddl_writer.WithName"],
        literals: FrozenSet[str],
    ) -> Dict["up.model.FNode", "up.model.FNode"]:
        condition: Dict["up.model.FNode", "up.model.FNode"] = {}
        em = problem.environment.expression_manager

        for literal in literals:
            try:
                fluent_name, arg_names, is_negative = _parse_condition_literal(literal)
            except ValueError:
                logger.warning("Skipping unparsable condition literal: %s", literal)
                continue

            try:
                maybe_fluent = get_item_named(fluent_name)
            except UPException:
                maybe_fluent = None

            fluent = None
            if isinstance(maybe_fluent, up.model.Fluent):
                fluent = maybe_fluent
            else:
                try:
                    fluent = problem.fluent(fluent_name)
                except Exception:
                    logger.warning("Could not resolve fluent '%s' in condition literal: %s", fluent_name, literal)
                    continue

            args = []
            skip_literal = False
            for arg_name in arg_names:
                try:
                    maybe_obj = get_item_named(arg_name)
                    if isinstance(maybe_obj, up.model.Object):
                        args.append(em.ObjectExp(maybe_obj))
                        continue
                except UPException:
                    pass
                try:
                    args.append(em.ObjectExp(problem.object(arg_name)))
                except Exception:
                    logger.warning(
                        "Could not resolve object '%s' in condition literal: %s",
                        arg_name,
                        literal,
                    )
                    skip_literal = True
                    break
            if skip_literal:
                continue

            fluent_exp = em.FluentExp(fluent, tuple(args))
            condition[fluent_exp] = em.FALSE() if is_negative else em.TRUE()

        return condition
