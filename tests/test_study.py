import json
import tempfile
import unittest
from pathlib import Path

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
