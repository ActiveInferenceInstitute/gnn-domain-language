import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from language_study import study
from language_study.core import HELD_OUT_GROUPS, MAX_TURNS_BY_BUDGET, POLICIES, TRAIN_GROUPS


class LanguageStudyTests(unittest.TestCase):
    def test_protocol_explicitly_synthetic_and_grouped(self):
        protocol = study.collect_protocol()
        self.assertEqual(protocol["scenes"]["train_groups"], list(TRAIN_GROUPS))
        self.assertEqual(protocol["scenes"]["held_out_groups"], list(HELD_OUT_GROUPS))
        self.assertEqual(protocol["respondent_and_policies"]["max_turns_by_budget"], list(MAX_TURNS_BY_BUDGET))
        self.assertEqual(set(protocol["respondent_and_policies"]["policies"]), set(POLICIES))
        self.assertIn("CoDraw-iCR", " ".join(protocol["limitations"]))

    def test_pilot_gate_rejects_group_leakage(self):
        train, held, rows = study.run_all()
        gate = study.summarize([*train[:-1], held[0]], held, rows)["gate_checks"]
        self.assertFalse(gate["scene_group_split_disjoint"])
        self.assertFalse(gate["pilot_gate_satisfied"])

    def test_pilot_gate_rejects_duplicate_held_scene_with_matching_truncated_rows(self):
        train, held, rows = study.run_all()
        # Replace a scene within its existing group and keep the aggregate count.
        malformed = [held[1], *held[1:]]
        rows = [row for row in rows if row["scene_id"] != held[0].scene_id]
        gate = study.summarize(train, malformed, rows)["gate_checks"]
        self.assertTrue(gate["scene_group_split_disjoint"])
        self.assertEqual(gate["held_out_scenes"], len(held))
        self.assertFalse(gate["all_policies_share_respondent_and_budgets"])
        self.assertFalse(gate["pilot_gate_satisfied"])

    def test_pilot_gate_rejects_malformed_training_inventory(self):
        train, held, rows = study.run_all()
        for altered in (
            train[1],
            replace(train[0], scene_id=-1),
            replace(train[0], scene_id=False),
            replace(train[0], group_id=TRAIN_GROUPS[1]),
        ):
            with self.subTest(scene=altered):
                gate = study.summarize([altered, *train[1:]], held, rows)["gate_checks"]
                self.assertTrue(gate["scene_group_split_disjoint"])
                self.assertTrue(gate["all_policies_share_respondent_and_budgets"])
                self.assertFalse(gate["pilot_gate_satisfied"])

    def test_published_evidence_replays_with_current_source_receipt(self):
        result = study.verify_existing()
        self.assertTrue(result["ok"])
        self.assertEqual(result["replayed_files"], 5)

    def test_pilot_gate_rejects_an_over_budget_run(self):
        train, held, rows = study.run_all()
        self.assertTrue(study.summarize(train, held, rows)["gate_checks"]["pilot_gate_satisfied"])
        rows[0]["turns"] = rows[0]["max_turns"] + 1
        gate = study.summarize(train, held, rows)["gate_checks"]
        self.assertFalse(gate["all_policies_share_respondent_and_budgets"])
        self.assertFalse(gate["pilot_gate_satisfied"])

    def test_pilot_gate_rejects_an_inconsistent_answer(self):
        train, held, rows = study.run_all()
        row = next(row for row in rows if row["respondent_answers"])
        attribute, value = row["respondent_answers"][0]
        row["respondent_answers"][0] = (attribute, value + "-corrupted")
        gate = study.summarize(train, held, rows)["gate_checks"]
        self.assertFalse(gate["all_policies_share_respondent_and_budgets"])
        self.assertFalse(gate["pilot_gate_satisfied"])

    def test_pilot_gate_rejects_nonfinite_baseline_loss(self):
        train, held, rows = study.run_all()
        baseline = study.empirical_clarification_baseline(train, held)
        baseline["held_out_log_loss"] = float("inf")
        with patch.object(study, "empirical_clarification_baseline", return_value=baseline):
            gate = study.summarize(train, held, rows)["gate_checks"]
        self.assertFalse(gate["clarification_baseline_finite"])
        self.assertFalse(gate["pilot_gate_satisfied"])

    def test_generate_and_verify_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "evidence"
            study.generate_all(target)
            analysis = json.loads((target / "analysis.json").read_text())
            gate = analysis["gate_checks"]
            self.assertTrue(gate["pilot_gate_satisfied"])
            self.assertTrue(gate["scene_group_split_disjoint"])
            self.assertTrue(gate["train_labels_both_classes"])
            self.assertTrue(gate["held_out_labels_both_classes"])
            self.assertEqual(gate["held_out_scenes"], 48)
            for policy in POLICIES:
                self.assertIn(policy, analysis["policies"])
                self.assertIn("clarification_prediction", analysis["policies"][policy])
                self.assertEqual(len(analysis["policies"][policy]["simulation_by_turn_budget"]), 3)
            old = study.EVIDENCE_DIR
            try:
                study.EVIDENCE_DIR = target
                result = study.verify_existing()
                self.assertTrue(result["ok"])
                self.assertEqual(result["replayed_files"], 5)
            finally:
                study.EVIDENCE_DIR = old


if __name__ == "__main__":
    unittest.main()
