"""Synthetic reference-game scenes, human clarification labels and policies."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

N_GROUPS = 8
TRAIN_GROUPS = tuple(range(6))
HELD_OUT_GROUPS = (6, 7)
SCENES_PER_GROUP = 24
ATTRIBUTES = ("color", "shape", "size")
VALUES = {
    "color": ("red", "blue", "green", "yellow"),
    "shape": ("circle", "square", "triangle", "star"),
    "size": ("small", "large"),
}
POLICIES = ("never_ask", "always_ask", "entropy_threshold")
ENTROPY_THRESHOLD_BITS = 0.5
MAX_TURNS_BY_BUDGET = (1, 2, 3)
SEED_BASE = 16000
GROUP_BIASES = (-0.9, -0.5, -0.2, 0.1, 0.5, 0.8, 0.35, -0.25)


@dataclass(frozen=True)
class Scene:
    scene_id: int
    group_id: int
    objects: tuple[dict[str, str], ...]
    target_index: int
    utterance: dict[str, str]
    human_asked: int

    @property
    def initial_candidates(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, obj in enumerate(self.objects)
            if all(obj[attr] == value for attr, value in self.utterance.items())
        )


def entropy_uniform(count: int) -> float:
    return math.log2(count) if count > 1 else 0.0


def generate_scene(scene_id: int) -> Scene:
    group_id = scene_id // SCENES_PER_GROUP
    if group_id >= N_GROUPS:
        raise ValueError("Scene id outside group range")
    rng = random.Random(SEED_BASE + scene_id)
    # Four distinct objects in each scene.
    objects = []
    while len(objects) < 4:
        obj = {
            attr: rng.choice(VALUES[attr])
            for attr in ATTRIBUTES
        }
        if all(
            tuple(obj[a] for a in ATTRIBUTES) != tuple(other[a] for a in ATTRIBUTES)
            for other in objects
        ):
            objects.append(obj)
    target_index = rng.randrange(4)
    target = objects[target_index]
    # Speaker mentions one or two attributes of the target; group alters pattern.
    mention_two_prob = 0.35 + 0.05 * ((group_id % 4) - 1.5)
    count = 2 if rng.random() < mention_two_prob else 1
    attrs = list(ATTRIBUTES)
    rng.shuffle(attrs)
    mentioned_attrs = attrs[:count]
    utterance = {attr: target[attr] for attr in mentioned_attrs}
    candidates = tuple(
        i
        for i, obj in enumerate(objects)
        if all(obj[a] == utterance[a] for a in utterance)
    )
    entropy = entropy_uniform(len(candidates))
    bias = GROUP_BIASES[group_id]
    probability = 0.14 + 0.38 * entropy + 0.12 * bias
    probability = max(0.05, min(0.95, probability))
    human_asked = int(rng.random() < probability)
    return Scene(scene_id, group_id, tuple(objects), target_index, utterance, human_asked)


def generate_scenes() -> list[Scene]:
    return [generate_scene(i) for i in range(N_GROUPS * SCENES_PER_GROUP)]


def split_scenes(scenes: list[Scene]) -> tuple[list[Scene], list[Scene]]:
    train = [s for s in scenes if s.group_id in TRAIN_GROUPS]
    held = [s for s in scenes if s.group_id in HELD_OUT_GROUPS]
    if {s.group_id for s in train} & {s.group_id for s in held}:
        raise AssertionError("Group leakage")
    return train, held


def answer(attribute: str, scene: Scene) -> str:
    return scene.objects[scene.target_index][attribute]


def expected_entropy_after(candidates: list[int], scene: Scene, attribute: str) -> float:
    groups: dict[str, list[int]] = {}
    for index in candidates:
        value = scene.objects[index][attribute]
        groups.setdefault(value, []).append(index)
    total = len(candidates)
    return sum((len(indices) / total) * entropy_uniform(len(indices)) for indices in groups.values())


def choose_attribute(candidates: list[int], scene: Scene, unasked: list[str]) -> str:
    if not unasked:
        raise ValueError("No unasked attribute")
    # Maximize expected entropy reduction; deterministic tie by ATTRIBUTES order.
    scored = [
        (expected_entropy_after(candidates, scene, attr), -ATTRIBUTES.index(attr), attr)
        for attr in unasked
    ]
    scored.sort()
    return scored[0][2]


def run_policy(
    scene: Scene,
    policy: str,
    max_turns: int = 3,
    clarification_probability_floor: float = 0.1,
    *,
    answers: list[tuple[str, str]] | None = None,
) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy}")
    candidates = list(scene.initial_candidates)
    asked: list[str] = []
    turns = 0
    questions = 0
    success = False
    initial_entropy = entropy_uniform(len(candidates))
    while turns < max_turns:
        can_ask = turns < max_turns - 1  # keep one final turn for a guess
        unasked = [a for a in ATTRIBUTES if a not in asked]
        attribute = None
        if can_ask and unasked:
            if policy == "always_ask":
                attribute = unasked[0]
            elif policy == "entropy_threshold":
                if len(candidates) > 1 and entropy_uniform(len(candidates)) > ENTROPY_THRESHOLD_BITS:
                    attribute = choose_attribute(candidates, scene, unasked)
        if attribute is None:
            guess = min(candidates)
            success = guess == scene.target_index
            turns += 1
            break
        value = answer(attribute, scene)
        if answers is not None:
            answers.append((attribute, value))
        candidates = [i for i in candidates if scene.objects[i][attribute] == value]
        asked.append(attribute)
        questions += 1
        turns += 1
    if turns == 0:
        raise AssertionError("Policy produced no turn")
    decision_ask = 1 if (
        policy == "always_ask"
        or (policy == "entropy_threshold" and initial_entropy > ENTROPY_THRESHOLD_BITS)
    ) else 0
    return {
        "policy": policy,
        "max_turns": max_turns,
        "success": int(success),
        "questions": questions,
        "turns": turns,
        "initial_candidate_count": len(scene.initial_candidates),
        "initial_entropy_bits": round(entropy_uniform(len(scene.initial_candidates)), 9),
        "clarification_decision": decision_ask,
        "human_asked": scene.human_asked,
    }


def clarification_summary(scenes: list[Scene], policy: str) -> dict:
    rows = [run_policy(scene, policy, max_turns=3) for scene in scenes]
    labels = [scene.human_asked for scene in scenes]
    n = len(rows)
    brier = sum((row["clarification_decision"] - row["human_asked"]) ** 2 for row in rows) / n
    accuracy = sum(row["clarification_decision"] == row["human_asked"] for row in rows) / n
    probs = [0.9 if row["clarification_decision"] else 0.1 for row in rows]
    log_loss = 0.0
    for prob, label in zip(probs, labels):
        log_loss -= math.log(prob if label else (1.0 - prob))
    return {
        "policy": policy,
        "n": n,
        "accuracy": round(accuracy, 9),
        "brier": round(brier, 9),
        "log_loss": round(log_loss / n, 9),
        "predicted_ask_rate": round(sum(row["clarification_decision"] for row in rows) / n, 9),
    }


def empirical_clarification_baseline(train: list[Scene], held: list[Scene]) -> dict:
    """Laplace-smoothed probability by initial candidate count fit on train groups."""
    train_counts: dict[int, dict[int, int]] = {}
    for scene in train:
        k = len(scene.initial_candidates)
        entry = train_counts.setdefault(k, {0: 0, 1: 0})
        entry[scene.human_asked] += 1
    probabilities = {
        k: (entry[1] + 1.0) / (entry[0] + entry[1] + 2.0)
        for k, entry in train_counts.items()
    }
    # Fallback prior for unseen counts.
    prior = (sum(s.human_asked for s in train) + 1.0) / (len(train) + 2.0)
    rows = []
    for scene in held:
        k = len(scene.initial_candidates)
        prob = probabilities.get(k, prior)
        brier = (prob - scene.human_asked) ** 2
        log_loss = -(math.log(prob) if scene.human_asked else math.log(1.0 - prob))
        rows.append(
            {
                "scene_id": scene.scene_id,
                "group_id": scene.group_id,
                "initial_candidate_count": k,
                "human_asked": scene.human_asked,
                "baseline_probability": round(prob, 9),
                "brier": brier,
                "log_loss": log_loss,
            }
        )
    return {
        "train_clarification_rate": round(sum(s.human_asked for s in train) / len(train), 9),
        "train_labels": {"asked": sum(s.human_asked for s in train), "not_asked": sum(1 - s.human_asked for s in train)},
        "held_out_labels": {"asked": sum(s.human_asked for s in held), "not_asked": sum(1 - s.human_asked for s in held)},
        "probability_by_candidate_count": {str(k): round(v, 9) for k, v in sorted(probabilities.items())},
        "held_out_brier": round(sum(row["brier"] for row in rows) / len(rows), 9),
        "held_out_log_loss": round(sum(row["log_loss"] for row in rows) / len(rows), 9),
        "rows": rows,
    }
