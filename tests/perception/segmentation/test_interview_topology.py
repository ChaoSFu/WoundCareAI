"""Exercise deterministic routing on synthetic SOP questions and facts."""

from __future__ import annotations

from copy import deepcopy
import unittest

from src.perception.segmentation.interview_topology import (
    TopologyValidationError,
    branching_nodes,
    choose_transition,
    normalize_topology,
)


NODES = [
    {"question_id": "Q01", "concept_ids": ["demo.reported"]},
    {"question_id": "Q02", "concept_ids": []},
    {"question_id": "Q03", "concept_ids": []},
]
CATALOG = [{"concept_id": "demo.reported", "value_type": "boolean"}]


def fallback(source: str, target: str | None) -> dict:
    return {"from_node_id": source, "field": "default", "operator": "always", "to_node_id": target}


def condition(field: str, value: object, target: str | None, priority: int) -> dict:
    return {"from_node_id": "Q01", "concept_id": "demo.reported", "field": field, "operator": "eq",
            "value": value, "to_node_id": target, "priority": priority}


class InterviewTopologyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.topology = {
            "entry_node_id": "Q01",
            "rules": [
                fallback("Q01", "Q03"),
                fallback("Q03", None),
                condition("value", True, "Q02", 2),
                condition("state", "unknown", "Q02", 1),
                fallback("Q02", None),
            ],
        }

    def validate(self, topology: dict | None = None, nodes: list[dict] | None = None) -> dict:
        return normalize_topology(
            self.topology if topology is None else topology,
            NODES if nodes is None else nodes,
            CATALOG,
        )

    def route(self, state: str, value: object, assertion: str = "present") -> dict:
        return choose_transition(self.validate(), "Q01", [{
            "concept_id": "demo.reported", "state": state, "value": value, "assertion_status": assertion,
        }])

    def test_canonical_order_and_explicit_terminal(self) -> None:
        normalized = self.validate()
        self.assertEqual([1, 2, None, None, None], [rule["priority"] for rule in normalized["rules"]])
        shuffled = {**self.topology, "rules": list(reversed(self.topology["rules"]))}
        self.assertEqual(normalized, self.validate(shuffled))
        self.assertIsNone(choose_transition(normalized, "Q03", [])["to_node_id"])

    def test_routes_known_value_and_unknown_condition_separately(self) -> None:
        self.assertEqual("value", self.route("known", True)["field"])
        self.assertEqual("Q02", self.route("known", True)["to_node_id"])
        self.assertEqual("state", self.route("unknown", None, "unknown")["field"])
        self.assertEqual("Q02", self.route("unknown", None, "unknown")["to_node_id"])
        self.assertEqual("Q03", self.route("known", False, "absent")["to_node_id"])
        self.assertEqual("Q03", self.route("known", 1)["to_node_id"])

    def test_unresolved_values_do_not_fire_exact_conditions(self) -> None:
        for state in ("missing", "conflicting", "uncertain", "declined", "not_applicable"):
            with self.subTest(state=state):
                self.assertEqual("default", self.route(state, True)["field"])

    def test_assertion_check_supports_explicit_absence_without_value(self) -> None:
        self.topology["rules"].append(condition("assertion_status", "absent", None, 3))
        known = self.route("known", None, "absent")
        self.assertEqual("assertion_status", known["field"])
        self.assertIsNone(known["to_node_id"])
        self.assertEqual("default", self.route("conflicting", None, "absent")["field"])

    def test_condition_priority_resolves_overlap(self) -> None:
        self.topology["rules"].append(condition("state", "known", "Q03", 3))
        self.assertEqual("value", self.route("known", True)["field"])
        self.topology["rules"][-1]["priority"] = 1
        self.topology["rules"][3]["priority"] = 4
        self.assertEqual("state", self.route("known", True)["field"])

    def test_branch_detection_checks_distinct_destinations_and_priority(self) -> None:
        self.assertEqual(branching_nodes(self.validate(), CATALOG), ["Q01"])
        chain = [fallback("Q01", "Q02"), fallback("Q02", "Q03"), fallback("Q03", None)]
        cases = (
            [],
            [condition("value", True, "Q02", 1)],
            [condition("state", "known", "Q02", 1), condition("value", True, "Q03", 2)],
        )
        for rules in cases:
            with self.subTest(rules=rules):
                normalized = self.validate({"entry_node_id": "Q01", "rules": chain + rules})
                self.assertEqual(branching_nodes(normalized, CATALOG), [])

    def test_rejects_cycles_and_unreachable_nodes(self) -> None:
        self.topology["rules"][4]["to_node_id"] = "Q01"
        with self.assertRaisesRegex(TopologyValidationError, "循环"):
            self.validate()
        self.topology["rules"][4]["to_node_id"] = None
        self.topology["rules"][0]["to_node_id"] = "Q02"
        with self.assertRaisesRegex(TopologyValidationError, "无法到达.*Q03"):
            self.validate()

    def test_rejects_references_to_rejected_nodes(self) -> None:
        nodes = deepcopy(NODES)
        nodes[-1]["review"] = {"decision": "reject"}
        with self.assertRaisesRegex(TopologyValidationError, "目标节点"):
            self.validate(nodes=nodes)

    def test_rejects_incompatible_rules_and_implicit_terminal(self) -> None:
        scenarios = (
            ({**condition("value", 1, "Q02", 2)}, "符合该字段的类型"),
            (condition("value", None, "Q02", 2), "有效标量"),
            (condition("assertion_status", "unknown", "Q02", 2), "肯定或否定"),
            (condition("state", [], "Q02", 2), "字段状态无效"),
            ({**condition("value", True, "Q02", 2), "concept_id": "other.field"}, "起点节点采集"),
            ({**condition("value", True, "Q02", 2), "operator": "eval"}, "等于条件"),
            ({**condition("value", True, "Q02", 2), "priority": True}, "正整数"),
            ({"from_node_id": "Q01", "field": "default", "operator": "always"}, "明确结束"),
        )
        for rule, message in scenarios:
            with self.subTest(rule=rule):
                topology = deepcopy(self.topology)
                topology["rules"][2] = rule
                with self.assertRaisesRegex(TopologyValidationError, message):
                    self.validate(topology)

    def test_rejects_ambiguous_fallback_and_priority(self) -> None:
        self.topology["rules"].append(fallback("Q01", "Q02"))
        with self.assertRaisesRegex(TopologyValidationError, "有且仅有一个默认去向"):
            self.validate()
        self.topology["rules"][-1] = condition("state", "missing", "Q02", 2)
        with self.assertRaisesRegex(TopologyValidationError, "优先级须各不相同"):
            self.validate()
        self.topology["rules"][-1] = condition("state", "unknown", "Q03", 3)
        with self.assertRaisesRegex(TopologyValidationError, "重复条件"):
            self.validate()

    def test_priority_ties_can_be_resolved_when_they_have_the_same_destination(self) -> None:
        rules = [fallback("Q01", "Q02"), fallback("Q02", "Q03"), fallback("Q03", None),
                 condition("state", "known", "Q03", 2), condition("value", True, "Q03", 2)]
        topology = normalize_topology({"entry_node_id": "Q01", "rules": rules}, NODES, CATALOG, resolve_priority_ties=True)
        self.assertEqual([rule["priority"] for rule in topology["rules"][:2]], [1, 2])

    def test_priority_tie_checks_only_states_that_missed_earlier_rules(self) -> None:
        rules = [fallback("Q01", "Q02"), fallback("Q02", "Q03"), fallback("Q03", None),
                 condition("state", "known", "Q02", 2), condition("assertion_status", "present", "Q03", 2)]
        topology = {"entry_node_id": "Q01", "rules": rules}
        with self.assertRaisesRegex(TopologyValidationError, "优先级 2 有条件可同时匹配"):
            normalize_topology(topology, NODES, CATALOG, resolve_priority_ties=True)
        rules.append(condition("value", True, "Q03", 1))
        normalized = normalize_topology(topology, NODES, CATALOG, resolve_priority_ties=True)
        self.assertEqual([rule["priority"] for rule in normalized["rules"][:3]], [1, 2, 3])
        self.assertEqual("Q03", choose_transition(normalized, "Q01", [{
            "concept_id": "demo.reported", "state": "known", "assertion_status": "present", "value": True,
        }])["to_node_id"])

    def test_repeated_model_conditions_preserve_the_unique_first_destination(self) -> None:
        rules = [fallback("Q01", "Q02"), fallback("Q02", "Q03"), fallback("Q03", None),
                 condition("value", True, "Q02", 5), condition("value", True, "Q03", 1), condition("value", True, "Q03", 1)]
        topology = {"entry_node_id": "Q01", "rules": rules}
        normalized = normalize_topology(topology, NODES, CATALOG, collapse_duplicate_conditions=True)
        self.assertEqual(len(normalized["rules"]), 4)
        self.assertEqual(normalized["rules"][0]["to_node_id"], "Q03")
        rules.append(condition("value", True, "Q02", 1))
        with self.assertRaisesRegex(TopologyValidationError, "同一条件.*多个去向"):
            normalize_topology(topology, NODES, CATALOG, collapse_duplicate_conditions=True)


if __name__ == "__main__":
    unittest.main()
