# Copyright 2021-2023 AIPlan4EU project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import os
import tempfile

from unified_planning.io import PDDLReader, PDDLWriter
from unified_planning.shortcuts import BoolType, InstantaneousAction, Not, Problem, UserType
from unified_planning.test import main, unittest_TestCase

class TestNondeterministicPddlIO(unittest_TestCase):
    def _build_problem(self):
        location_type = UserType("Location")
        problem = Problem("nondet_move")

        robot_at = problem.add_fluent("robot_at", BoolType(), loc=location_type)
        connected = problem.add_fluent("connected", BoolType(), src=location_type, dst=location_type)
        operational = problem.add_fluent("operational", BoolType())

        move = InstantaneousAction("move", src=location_type, dst=location_type)
        src = move.parameter("src")
        dst = move.parameter("dst")
        move.add_precondition(robot_at(src))
        move.add_precondition(connected(src, dst))
        move.add_precondition(operational)
        move.add_precondition(Not(robot_at(dst)))
        move.add_effect(robot_at(src), False)
        move.add_effect(robot_at(dst), True)
        move.add_oneof_effect(
            [
                [],
                [(operational, False)],
            ],
            labels=("ok", "break"),
        )
        problem.add_action(move)

        repair = InstantaneousAction("repair")
        repair.add_precondition(Not(operational))
        repair.add_effect(operational, True)
        problem.add_action(repair)

        l1 = problem.add_object("l1", location_type)
        l2 = problem.add_object("l2", location_type)
        problem.set_initial_value(robot_at(l1), True)
        problem.set_initial_value(robot_at(l2), False)
        problem.set_initial_value(connected(l1, l2), True)
        problem.set_initial_value(connected(l2, l1), False)
        problem.set_initial_value(operational, True)
        problem.add_goal(robot_at(l2))
        problem.add_goal(operational)
        return problem

    def test_writer_emits_oneof_action_effects(self):
        problem = self._build_problem()
        writer = PDDLWriter(problem)
        domain = _normalize(writer.get_domain())

        self.assertIn(":non-deterministic", domain)
        self.assertIn("(oneof", domain)

    def test_reader_roundtrip_oneof_action_effects(self):
        problem = self._build_problem()
        writer = PDDLWriter(problem)

        with tempfile.TemporaryDirectory() as tmpdir:
            domain_file = os.path.join(tmpdir, "domain.pddl")
            problem_file = os.path.join(tmpdir, "problem.pddl")
            with open(domain_file, "w") as f:
                f.write(writer.get_domain())
            with open(problem_file, "w") as f:
                f.write(writer.get_problem())

            reader = PDDLReader(disable_warnings=True)
            parsed = reader.parse_problem(domain_file, problem_file)

        move = parsed.action("move")
        self.assertEqual(len(move.oneof_effects), 1)
        group = move.oneof_effects[0]
        self.assertEqual(len(group.outcomes), 2)
        self.assertEqual(len(group.outcomes[0]), 0)
        self.assertEqual(len(group.outcomes[1]), 1)
        self.assertTrue(group.outcomes[1][0].value.is_false())


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


if __name__ == "__main__":
    main()
