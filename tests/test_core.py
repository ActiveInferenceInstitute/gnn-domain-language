import math
import unittest

from language_study.core import (
    ATTRIBUTES,
    ENTROPY_THRESHOLD_BITS,
    HELD_OUT_GROUPS,
    MAX_TURNS_BY_BUDGET,
    N_GROUPS,
    POLICIES,
    SCENES_PER_GROUP,
    TRAIN_GROUPS,
    answer,
    clarification_summary,
    empirical_clarification_baseline,
    entropy_uniform,
    generate_scene,
    generate_scenes,
    run_policy,
    split_scenes,
)


class LanguageCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = generate_scenes()
        cls.train, cls.held = split_scenes(cls.scenes)

    def test_scene_generation_and_group_split(self):
        self.assertEqual(len(self.scenes), N_GROUPS * SCENES_PER_GROUP)
        self.assertEqual(len(self.train), 6 * SCENES_PER_GROUP)
        self.assertEqual(len(self.held), 2 * SCENES_PER_GROUP)
        self.assertTrue(set(TRAIN_GROUPS).isdisjoint(HELD_OUT_GROUPS))
        self.assertFalse({s.group_id for s in self.train} & {s.group_id for s in self.held})
        self.assertEqual(self.scenes[0], generate_scene(0))
        for scene in self.scenes:
            self.assertEqual(len(scene.objects), 4)
            self.assertTrue(0 <= scene.target_index < 4)
            self.assertIn(scene.target_index, scene.initial_candidates)
            self.assertTrue(scene.utterance)
            self.assertIn(scene.human_asked, (0, 1))
            self.assertTrue(all(attr in ATTRIBUTES for attr in scene.utterance))

    def test_entropy_and_respondent(self):
        self.assertEqual(entropy_uniform(1), 0.0)
        self.assertAlmostEqual(entropy_uniform(2), 1.0)
        scene = self.held[0]
        for attr in ATTRIBUTES:
            self.assertIn(answer(attr, scene), scene.objects[scene.target_index].values())

    def test_all_policies_and_turn_budgets(self):
        for scene in self.held[:8]:
            for policy in POLICIES:
                results = [run_policy(scene, policy, max_turns=b) for b in MAX_TURNS_BY_BUDGET]
                for result in results:
                    self.assertIn(result["success"], (0, 1))
                    self.assertGreaterEqual(result["turns"], 1)
                    self.assertLessEqual(result["turns"], result["max_turns"])
                    self.assertGreaterEqual(result["questions"], 0)
                    self.assertLessEqual(result["turns"], 3)
                # Allowing more turns cannot reduce success for these deterministic policies.
                successes = [r["success"] for r in results]
                self.assertEqual(successes, sorted(successes))
        with self.assertRaises(ValueError):
            run_policy(self.held[0], "unknown")

    def test_policy_behaviour_contracts(self):
        ambiguous = next(s for s in self.held if len(s.initial_candidates) > 1)
        never = run_policy(ambiguous, "never_ask", max_turns=3)
        always = run_policy(ambiguous, "always_ask", max_turns=3)
        entropy = run_policy(ambiguous, "entropy_threshold", max_turns=3)
        self.assertEqual(never["questions"], 0)
        self.assertGreater(always["questions"], 0)
        self.assertTrue(entropy["questions"] >= 1)
        self.assertLessEqual(entropy["questions"], always["questions"])
        unique = next(s for s in self.held if len(s.initial_candidates) == 1)
        self.assertEqual(run_policy(unique, "never_ask", max_turns=3)["success"], 1)
        self.assertEqual(run_policy(unique, "entropy_threshold", max_turns=3)["questions"], 0)
        self.assertGreater(run_policy(unique, "always_ask", max_turns=3)["questions"], 0)

    def test_clarification_and_baseline(self):
        train_ask = sum(s.human_asked for s in self.train)
        held_ask = sum(s.human_asked for s in self.held)
        self.assertGreater(train_ask, 0)
        self.assertLess(train_ask, len(self.train))
        self.assertGreater(held_ask, 0)
        self.assertLess(held_ask, len(self.held))
        base = empirical_clarification_baseline(self.train, self.held)
        self.assertTrue(math.isfinite(base["held_out_brier"]))
        self.assertTrue(math.isfinite(base["held_out_log_loss"]))
        self.assertEqual(len(base["rows"]), len(self.held))
        for policy in POLICIES:
            summary = clarification_summary(self.held, policy)
            self.assertEqual(summary["n"], len(self.held))
            self.assertGreaterEqual(summary["brier"], 0.0)
            self.assertLessEqual(summary["brier"], 1.0)


if __name__ == "__main__":
    unittest.main()
