# Copyright 2021-2023 AIPlan4EU project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""PR2's verdict comes from the search's exit code: 9 strong cyclic, 10 strong, 11 none (PR2 still writes its best
policy then, which is not a solution). The integration tests need a built PR2 (`build.py release64` in
`engines/up_pr2/pr2`, or PR2_ROOT)."""

import os
import unittest

import unified_planning as up
from unified_planning.engines import PlanGenerationResultStatus as Status
from unified_planning.engines.results import LogMessage, LogLevel
from unified_planning.engines.up_pr2.engine import UPPR2Engine
from unified_planning.engines.up_pr2.engine import _strip_fd_action_suffix
from unified_planning.shortcuts import And, BoolType, InstantaneousAction, Not, Or, Problem, UserType, get_environment
from unified_planning.test import main, unittest_TestCase


def filling(recovery: bool, either: bool = False) -> Problem:
    product = UserType("Product")
    problem = Problem("filling")
    filled = problem.add_fluent("filled", BoolType(), default_initial_value=False, u=product)
    in_tol = problem.add_fluent("in_tol", BoolType(), default_initial_value=False, u=product)
    out_tol = problem.add_fluent("out_tol", BoolType(), default_initial_value=False, u=product)
    fill = InstantaneousAction("filling", u=product)
    u = fill.parameter("u")
    fill.add_precondition(Not(filled(u)))
    fill.add_effect(filled(u), True)
    fill.add_oneof_effect([[(in_tol(u), True)], [(out_tol(u), True)]], labels=("InTolerance", "OutOfTolerance"))
    problem.add_action(fill)
    if recovery:
        reject = InstantaneousAction("rejecting", u=product)
        u = reject.parameter("u")
        reject.add_precondition(Or(out_tol(u), And(out_tol(u), filled(u))) if either else out_tol(u))
        reject.add_effect(out_tol(u), False)
        reject.add_effect(filled(u), False)
        problem.add_action(reject)
    unit = problem.add_object("unit", product)
    problem.add_goal(filled(unit))
    problem.add_goal(in_tol(unit))
    return problem


def _policy(problem: Problem) -> "up.plans.PolicyPlan":
    rule = up.plans.PolicyRule([],
                               up.plans.ActionInstance(problem.action("filling"), (problem.object("unit"),)))
    return up.plans.PolicyPlan(policy=[rule], environment=problem.environment)


class TestPR2Status(unittest_TestCase):
    def setUp(self):
        self.engine = UPPR2Engine(pr2_root="/nonexistent")
        self.problem = filling(False)

    def status(self, retval: int, text: str = "", plan=True) -> Status:
        logs = [LogMessage(LogLevel.INFO, text)]
        return self.engine._result_status(self.problem, _policy(self.problem) if plan else None, retval, logs)

    def test_the_exit_code_decides(self):
        self.assertEqual(self.status(9), Status.SOLVED_SATISFICING)
        self.assertEqual(self.status(10), Status.SOLVED_SATISFICING)
        self.assertEqual(self.status(11), Status.UNSOLVABLE_INCOMPLETELY)
        self.assertEqual(self.status(1), Status.INTERNAL_ERROR)
        self.assertEqual(self.status(9, plan=False), Status.INTERNAL_ERROR)
        self.assertEqual(self.status(-11, "No relaxed solution! Generating unsolvable task...", plan=False),
                         Status.UNSOLVABLE_PROVEN)

    def test_a_best_effort_policy_is_not_a_solution(self):
        """An older wrapper exits 0; PR2's dead-end message then decides, though a policy was written."""
        text = "Found the initial state to be a failed one. No strong cyclic plan exists.\nNo strong (a)cyclic solution found."
        self.assertEqual(self.status(0, text), Status.UNSOLVABLE_INCOMPLETELY)
        self.assertEqual(self.status(0, "Strong cyclic solution found."), Status.SOLVED_SATISFICING)
        self.assertEqual(self.status(0, ""), Status.UNSOLVABLE_INCOMPLETELY)


class TestPR2ActionNames(unittest_TestCase):
    def test_only_the_translators_suffixes_go(self):
        self.assertEqual(_strip_fd_action_suffix("rejecting__or_variant2"), "rejecting")
        self.assertEqual(_strip_fd_action_suffix("rejecting__or_variant1_ver0"), "rejecting")
        self.assertEqual(_strip_fd_action_suffix("move_ver3"), "move")
        self.assertEqual(_strip_fd_action_suffix("x_verify"), "x_verify")
        self.assertEqual(_strip_fd_action_suffix("deliver_version_a"), "deliver_version_a")


def _built() -> bool:
    root = os.environ.get("PR2_ROOT") or os.path.join(os.path.dirname(up.engines.up_pr2.engine.__file__), "pr2")
    return os.path.isfile(os.path.join(root, "builds", "release64", "bin", "downward"))


@unittest.skipUnless(_built(), "PR2 is not built")
class TestPR2Solves(unittest_TestCase):
    def solve(self, problem: Problem):
        get_environment().credits_stream = None
        return UPPR2Engine().solve(problem, timeout=120)

    def test_a_dead_end_is_not_strong_cyclic(self):
        result = self.solve(filling(False))
        self.assertEqual(result.status, Status.UNSOLVABLE_INCOMPLETELY)
        self.assertTrue(result.plan is None or not result.plan.is_strong_cyclic)

    def test_a_recovery_makes_it_strong_cyclic(self):
        result = self.solve(filling(True))
        self.assertEqual(result.status, Status.SOLVED_SATISFICING)
        self.assertTrue(result.plan.is_strong_cyclic)
        self.assertEqual({r.action_instance.action.name for r in result.plan.policy}, {"filling", "rejecting"})


    def test_an_action_with_a_disjunctive_precondition_keeps_its_rules(self):
        """The translator splits it into __or_variant actions; every rule still resolves to it."""
        result = self.solve(filling(True, either=True))
        self.assertEqual(result.status, Status.SOLVED_SATISFICING)
        self.assertEqual({r.action_instance.action.name for r in result.plan.policy}, {"filling", "rejecting"})


if __name__ == "__main__":
    main()
