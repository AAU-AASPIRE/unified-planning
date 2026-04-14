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

from unified_planning.test import unittest_TestCase
from unified_planning.shortcuts import *
from unified_planning.exceptions import UPUsageError
from unified_planning.plans import (
    ActionInstance,
    PlanKind,
    PolicyPlan,
    PolicyRule,
    ForbiddenStateActionPair,
)


class TestPolicyPlan(unittest_TestCase):
    def test_policy_plan_basics(self):
        problem = Problem("policy-plan")
        at_goal = Fluent("at_goal")

        move = InstantaneousAction("move")
        move.add_effect(at_goal, True)

        problem.add_fluent(at_goal, default_initial_value=False)
        problem.add_action(move)

        ai = ActionInstance(move)
        true_node = problem.environment.expression_manager.TRUE()
        rule = PolicyRule({at_goal(): true_node}, ai)
        plan = PolicyPlan([rule], is_strong_cyclic=True)

        self.assertEqual(plan.kind, PlanKind.POLICY_PLAN)
        self.assertEqual(len(plan.policy), 1)
        self.assertEqual(plan.rules, plan.policy)
        self.assertEqual(plan.fsaps, [])
        self.assertTrue(plan.is_strong_cyclic)
        self.assertIn(ai, plan)
        self.assertEqual(plan.policy[0].action_name, "move")
        self.assertEqual(plan.policy[0].action_args, tuple())
        self.assertEqual(plan.policy[0].raw_condition_literals, frozenset())

    def test_replace_action_instances(self):
        problem = Problem("policy-replace")
        done = Fluent("done")

        move = InstantaneousAction("move")
        move.add_effect(done, True)

        wait = InstantaneousAction("wait")
        wait.add_effect(done, True)

        problem.add_fluent(done, default_initial_value=False)
        problem.add_actions([move, wait])

        true_node = problem.environment.expression_manager.TRUE()
        move_ai = ActionInstance(move)
        fsap = ForbiddenStateActionPair({done(): true_node}, move_ai)
        rule = PolicyRule({done(): true_node}, move_ai)
        plan = PolicyPlan([rule], fsaps=[fsap])

        def replace(ai: ActionInstance):
            if ai.action.name == "move":
                return ActionInstance(wait)
            return ai

        replaced = plan.replace_action_instances(replace)
        self.assertEqual(replaced.policy[0].action_instance.action.name, "wait")
        self.assertEqual(replaced.fsaps[0].action_instance.action.name, "wait")

    def test_metadata_is_preserved(self):
        problem = Problem("policy-metadata")
        done = Fluent("done")

        move = InstantaneousAction("move")
        move.add_effect(done, True)

        problem.add_fluent(done, default_initial_value=False)
        problem.add_action(move)

        ai = ActionInstance(move)
        true_node = problem.environment.expression_manager.TRUE()
        rule = PolicyRule(
            {done(): true_node},
            ai,
            action_name="move-custom",
            action_args=("loc1", "loc2"),
            raw_condition_literals=frozenset({"done"}),
        )
        fsap = ForbiddenStateActionPair(
            {done(): true_node},
            ai,
            action_name="move-custom",
            action_args=("loc1", "loc2"),
            raw_condition_literals=frozenset({"not(done)"}),
        )

        plan = PolicyPlan([rule], fsaps=[fsap])
        self.assertEqual(plan.policy[0].action_name, "move-custom")
        self.assertEqual(plan.policy[0].action_args, ("loc1", "loc2"))
        self.assertEqual(plan.policy[0].raw_condition_literals, frozenset({"done"}))
        self.assertEqual(
            plan.fsaps[0].raw_condition_literals,
            frozenset({"not(done)"}),
        )

    def test_convert_not_supported(self):
        problem = Problem("policy-convert")
        done = Fluent("done")

        move = InstantaneousAction("move")
        move.add_effect(done, True)

        problem.add_fluent(done, default_initial_value=False)
        problem.add_action(move)

        true_node = problem.environment.expression_manager.TRUE()
        plan = PolicyPlan([PolicyRule({done(): true_node}, ActionInstance(move))])

        with self.assertRaises(UPUsageError):
            plan.convert_to(PlanKind.SEQUENTIAL_PLAN, problem)
