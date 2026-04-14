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

import unified_planning as up
import unified_planning.plans as plans
from unified_planning.exceptions import UPUsageError
from typing import Callable, Dict, List, Optional


class PolicyRule:
    """Represents a policy rule mapping a state condition to an action."""

    def __init__(
        self,
        condition: Dict["up.model.FNode", "up.model.FNode"],
        action_instance: "plans.plan.ActionInstance",
        action_name: str = "",
        action_args: tuple = tuple(),
        raw_condition_literals: Optional[frozenset] = None,
    ):
        self._condition = dict(condition)
        self._action_instance = action_instance
        self._action_name = action_name or action_instance.action.name
        self._action_args = action_args or tuple(
            map(str, action_instance.actual_parameters)
        )
        self._raw_condition_literals = (
            raw_condition_literals if raw_condition_literals is not None else frozenset()
        )

    @property
    def condition(self) -> Dict["up.model.FNode", "up.model.FNode"]:
        return self._condition

    @property
    def action_instance(self) -> "plans.plan.ActionInstance":
        return self._action_instance

    @property
    def action_name(self) -> str:
        return self._action_name

    @property
    def action_args(self) -> tuple:
        return self._action_args

    @property
    def raw_condition_literals(self) -> frozenset:
        return self._raw_condition_literals

    @property
    def environment(self) -> "up.environment.Environment":
        return self._action_instance.action.environment

    def replace_action_instance(
        self,
        replace_function: Callable[
            ["plans.plan.ActionInstance"], Optional["plans.plan.ActionInstance"]
        ],
    ) -> Optional["PolicyRule"]:
        ai = replace_function(self._action_instance)
        if ai is None:
            return None
        return PolicyRule(
            self._condition,
            ai,
            action_name=self._action_name,
            action_args=self._action_args,
            raw_condition_literals=self._raw_condition_literals,
        )

    def __eq__(self, oth: object) -> bool:
        return (
            isinstance(oth, PolicyRule)
            and self._condition == oth._condition
            and self._action_instance.is_semantically_equivalent(oth._action_instance)
            and self._action_name == oth._action_name
            and self._action_args == oth._action_args
            and self._raw_condition_literals == oth._raw_condition_literals
        )

    def __hash__(self) -> int:
        return hash(
            (
                tuple(sorted((hash(k), hash(v)) for k, v in self._condition.items())),
                hash(self._action_instance.action),
                hash(self._action_instance.actual_parameters),
                self._action_name,
                self._action_args,
                tuple(sorted(self._raw_condition_literals)),
            )
        )

    def __repr__(self) -> str:
        return (
            "PolicyRule("
            f"condition={self._condition}, "
            f"action_instance={self._action_instance}, "
            f"action_name={self._action_name}, "
            f"action_args={self._action_args}, "
            f"raw_condition_literals={self._raw_condition_literals})"
        )


class ForbiddenStateActionPair:
    """Represents a state condition where an action must not be chosen."""

    def __init__(
        self,
        condition: Dict["up.model.FNode", "up.model.FNode"],
        action_instance: "plans.plan.ActionInstance",
        action_name: str = "",
        action_args: tuple = tuple(),
        raw_condition_literals: Optional[frozenset] = None,
    ):
        self._condition = dict(condition)
        self._action_instance = action_instance
        self._action_name = action_name or action_instance.action.name
        self._action_args = action_args or tuple(
            map(str, action_instance.actual_parameters)
        )
        self._raw_condition_literals = (
            raw_condition_literals if raw_condition_literals is not None else frozenset()
        )

    @property
    def condition(self) -> Dict["up.model.FNode", "up.model.FNode"]:
        return self._condition

    @property
    def action_instance(self) -> "plans.plan.ActionInstance":
        return self._action_instance

    @property
    def action_name(self) -> str:
        return self._action_name

    @property
    def action_args(self) -> tuple:
        return self._action_args

    @property
    def raw_condition_literals(self) -> frozenset:
        return self._raw_condition_literals

    @property
    def environment(self) -> "up.environment.Environment":
        return self._action_instance.action.environment

    def replace_action_instance(
        self,
        replace_function: Callable[
            ["plans.plan.ActionInstance"], Optional["plans.plan.ActionInstance"]
        ],
    ) -> Optional["ForbiddenStateActionPair"]:
        ai = replace_function(self._action_instance)
        if ai is None:
            return None
        return ForbiddenStateActionPair(
            self._condition,
            ai,
            action_name=self._action_name,
            action_args=self._action_args,
            raw_condition_literals=self._raw_condition_literals,
        )

    def __eq__(self, oth: object) -> bool:
        return (
            isinstance(oth, ForbiddenStateActionPair)
            and self._condition == oth._condition
            and self._action_instance.is_semantically_equivalent(oth._action_instance)
            and self._action_name == oth._action_name
            and self._action_args == oth._action_args
            and self._raw_condition_literals == oth._raw_condition_literals
        )

    def __hash__(self) -> int:
        return hash(
            (
                tuple(sorted((hash(k), hash(v)) for k, v in self._condition.items())),
                hash(self._action_instance.action),
                hash(self._action_instance.actual_parameters),
                self._action_name,
                self._action_args,
                tuple(sorted(self._raw_condition_literals)),
            )
        )

    def __repr__(self) -> str:
        return (
            "ForbiddenStateActionPair("
            f"condition={self._condition}, "
            f"action_instance={self._action_instance}, "
            f"action_name={self._action_name}, "
            f"action_args={self._action_args}, "
            f"raw_condition_literals={self._raw_condition_literals})"
        )


class PolicyPlan(plans.plan.Plan):
    """Represents a reactive policy as a set of condition-action rules."""

    def __init__(
        self,
        policy: List[PolicyRule],
        fsaps: Optional[List[ForbiddenStateActionPair]] = None,
        is_strong_cyclic: bool = False,
        environment: Optional["up.environment.Environment"] = None,
        domain_pddl: Optional[str] = None,
        problem_pddl: Optional[str] = None,
    ):
        if environment is not None or (not policy and not fsaps):
            plans.plan.Plan.__init__(self, plans.plan.PlanKind.POLICY_PLAN, environment)
        elif policy:
            plans.plan.Plan.__init__(
                self,
                plans.plan.PlanKind.POLICY_PLAN,
                policy[0].action_instance.action.environment,
            )
        else:
            assert fsaps is not None and len(fsaps) > 0
            plans.plan.Plan.__init__(
                self,
                plans.plan.PlanKind.POLICY_PLAN,
                fsaps[0].action_instance.action.environment,
            )

        self._policy = list(policy)
        self._fsaps = list(fsaps) if fsaps is not None else []
        self._is_strong_cyclic = is_strong_cyclic
        self._domain_pddl = domain_pddl
        self._problem_pddl = problem_pddl

        for rule in self._policy:
            self._validate_entry_environment(rule.condition, rule.action_instance)
        for fsap in self._fsaps:
            self._validate_entry_environment(fsap.condition, fsap.action_instance)

    def _validate_entry_environment(
        self,
        condition: Dict["up.model.FNode", "up.model.FNode"],
        action_instance: "plans.plan.ActionInstance",
    ):
        if action_instance.action.environment != self._environment:
            raise UPUsageError(
                "The environment given to the plan is not the same of the actions in the plan."
            )
        for fluent, value in condition.items():
            if not (
                fluent.environment == value.environment == action_instance.action.environment
            ):
                raise UPUsageError("Different environments can not be mixed.")

    @property
    def policy(self) -> List[PolicyRule]:
        return self._policy

    @property
    def rules(self) -> List[PolicyRule]:
        return self._policy

    @property
    def fsaps(self) -> List[ForbiddenStateActionPair]:
        return self._fsaps

    @property
    def is_strong_cyclic(self) -> bool:
        return self._is_strong_cyclic

    @property
    def domain_pddl(self) -> Optional[str]:
        return self._domain_pddl

    @property
    def problem_pddl(self) -> Optional[str]:
        return self._problem_pddl

    def __str__(self) -> str:
        ret = ["PolicyPlan:", "  Rules:"]

        def condition_to_str(condition: Dict["up.model.FNode", "up.model.FNode"]) -> str:
            if len(condition) == 0:
                return "<true>"
            return ", ".join(f"{k}={v}" for k, v in condition.items())

        for index, rule in enumerate(self._policy):
            ret.append(
                f"    {index}) if {condition_to_str(rule.condition)} -> {rule.action_instance}"
            )

        ret.append("  Forbidden:")
        for index, fsap in enumerate(self._fsaps):
            ret.append(
                f"    {index}) if {condition_to_str(fsap.condition)} !-> {fsap.action_instance}"
            )

        ret.append(f"  Strong cyclic: {self._is_strong_cyclic}")
        return "\n".join(ret)

    def __repr__(self) -> str:
        return (
            "PolicyPlan("
            f"policy={self._policy}, "
            f"fsaps={self._fsaps}, "
            f"is_strong_cyclic={self._is_strong_cyclic}, "
            f"domain_pddl={self._domain_pddl is not None}, "
            f"problem_pddl={self._problem_pddl is not None})"
        )

    def __eq__(self, oth: object) -> bool:
        return (
            isinstance(oth, PolicyPlan)
            and self._policy == oth._policy
            and self._fsaps == oth._fsaps
            and self._is_strong_cyclic == oth._is_strong_cyclic
            and self._domain_pddl == oth._domain_pddl
            and self._problem_pddl == oth._problem_pddl
        )

    def __hash__(self) -> int:
        return hash(
            (
                tuple(self._policy),
                tuple(self._fsaps),
                self._is_strong_cyclic,
                self._domain_pddl,
                self._problem_pddl,
            )
        )

    def __contains__(self, item: object) -> bool:
        if isinstance(item, plans.plan.ActionInstance):
            for rule in self._policy:
                if item.is_semantically_equivalent(rule.action_instance):
                    return True
            for fsap in self._fsaps:
                if item.is_semantically_equivalent(fsap.action_instance):
                    return True
            return False
        return False

    def replace_action_instances(
        self,
        replace_function: Callable[
            ["plans.plan.ActionInstance"], Optional["plans.plan.ActionInstance"]
        ],
    ) -> "up.plans.plan.Plan":
        new_policy: List[PolicyRule] = []
        for rule in self._policy:
            replaced_rule = rule.replace_action_instance(replace_function)
            if replaced_rule is not None:
                new_policy.append(replaced_rule)

        new_fsaps: List[ForbiddenStateActionPair] = []
        for fsap in self._fsaps:
            replaced_fsap = fsap.replace_action_instance(replace_function)
            if replaced_fsap is not None:
                new_fsaps.append(replaced_fsap)

        new_env = self._environment
        if new_policy:
            new_env = new_policy[0].action_instance.action.environment
        elif new_fsaps:
            new_env = new_fsaps[0].action_instance.action.environment
        return PolicyPlan(
            policy=new_policy,
            fsaps=new_fsaps,
            is_strong_cyclic=self._is_strong_cyclic,
            environment=new_env,
            domain_pddl=self._domain_pddl,
            problem_pddl=self._problem_pddl,
        )

    def convert_to(
        self,
        plan_kind: "plans.plan.PlanKind",
        problem: "up.model.AbstractProblem",
    ) -> "plans.plan.Plan":
        if plan_kind == self._kind:
            return self
        raise UPUsageError(f"{type(self)} can't be converted to {plan_kind}.")
