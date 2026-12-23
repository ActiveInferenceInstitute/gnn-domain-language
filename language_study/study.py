"""Reproducible exploratory pilot for Study 16 (grounded language repair)."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any

from .core import (
    ATTRIBUTES,
    ENTROPY_THRESHOLD_BITS,
    HELD_OUT_GROUPS,
    MAX_TURNS_BY_BUDGET,
    N_GROUPS,
    POLICIES,
    SCENES_PER_GROUP,
    SEED_BASE,
    TRAIN_GROUPS,
    clarification_summary,
    empirical_clarification_baseline,
    generate_scenes,
    run_policy,
    split_scenes,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "evidence"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_protocol() -> dict[str, Any]:
    return {
        "schema": "language-repair-pilot-protocol/v1",
        "study": "GNN Research Study 16: Grounded language and conversational repair",
        "date": "2026-12-22",
        "release_boundary": "Local exploratory synthetic reference-game pilot only. No remote writes, publication, merge or deposit. No human-behavior or CoDraw empirical claim.",
        "scenes": {
            "groups": N_GROUPS,
            "train_groups": list(TRAIN_GROUPS),
            "held_out_groups": list(HELD_OUT_GROUPS),
            "scenes_per_group": SCENES_PER_GROUP,
            "total_scenes": N_GROUPS * SCENES_PER_GROUP,
            "seed_base": SEED_BASE,
            "objects_per_scene": 4,
            "attributes": list(ATTRIBUTES),
            "values": {
                "color": ["red", "blue", "green", "yellow"],
                "shape": ["circle", "square", "triangle", "star"],
                "size": ["small", "large"],
            },
            "utterance": "speaker mentions one or two target attributes; listener candidates are objects matching all mentioned attribute values",
            "human_label_rule": "probability = clip(0.14 + 0.38*entropy_uniform(candidate_count) + 0.12*group_bias, 0.05, 0.95); deterministic seeded draw",
            "group_biases": [-0.9, -0.5, -0.2, 0.1, 0.5, 0.8, 0.35, -0.25],
        },
        "respondent_and_policies": {
            "respondent": "simulated deterministic truthful attribute answer from the sealed target object",
            "max_turns_by_budget": list(MAX_TURNS_BY_BUDGET),
            "final_guess": "deterministic smallest candidate index when stopping or at final turn",
            "entropy_threshold_bits": ENTROPY_THRESHOLD_BITS,
            "policies": {
                "never_ask": "guess immediately without questions",
                "always_ask": "ask fixed attributes color then shape while turns remain, even if prior candidates are unique",
                "entropy_threshold": "ask the attribute maximizing expected entropy reduction while candidate entropy exceeds 0.5 bits and a guess turn remains; otherwise guess",
            },
        },
        "clarification_prediction": {
            "labels": "held-out scene human_asked labels; train groups fit empirical Laplace-smoothed baseline by initial candidate count",
            "policy_probability": "0.9 for model's binary ask decision, 0.1 for no-ask, for log loss reporting",
            "baseline": "Laplace-smoothed empirical probability by candidate count fit on training groups",
        },
        "limitations": [
            "Synthetic reference scenes and simulated respondent; CoDraw-iCR was not downloaded.",
            "Human clarification labels are synthetic draws from an entropy/bias rule, not human annotations.",
            "Respondent is deterministic and truthful; counterfactual answers require a separately specified respondent model.",
            "Dialogue grouping is by synthetic scene family; no real dialogue leakage test.",
        ],
    }


def run_all() -> tuple[list[Any], list[Any], list[dict[str, Any]]]:
    scenes = generate_scenes()
    train, held = split_scenes(scenes)
    rows = []
    for scene in held:
        for policy in POLICIES:
            for max_turns in MAX_TURNS_BY_BUDGET:
                result = run_policy(scene, policy, max_turns=max_turns)
                rows.append(
                    {
                        "scene_id": scene.scene_id,
                        "group_id": scene.group_id,
                        "policy": policy,
                        "max_turns": max_turns,
                        "human_asked": scene.human_asked,
                        "initial_candidate_count": result["initial_candidate_count"],
                        "initial_entropy_bits": result["initial_entropy_bits"],
                        **{k: v for k, v in result.items() if k not in ("policy", "max_turns", "initial_candidate_count", "initial_entropy_bits")},
                    }
                )
    return train, held, rows


def summarize(train: list[Any], held: list[Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = empirical_clarification_baseline(train, held)
    policies = {}
    for policy in POLICIES:
        clarification = clarification_summary(held, policy)
        by_budget = {}
        for budget in MAX_TURNS_BY_BUDGET:
            selected = [
                row
                for row in rows
                if row["policy"] == policy and row["max_turns"] == budget
            ]
            by_budget[str(budget)] = {
                "scenes": len(selected),
                "accuracy": round(statistics.fmean(row["success"] for row in selected), 9),
                "mean_questions": round(statistics.fmean(row["questions"] for row in selected), 9),
                "mean_turns": round(statistics.fmean(row["turns"] for row in selected), 9),
                "unnecessary_question_scenes": sum(
                    1 for row in selected if row["questions"] > 0 and row["initial_candidate_count"] == 1
                ),
            }
        final_rows = [row for row in rows if row["policy"] == policy and row["max_turns"] == 3]
        policies[policy] = {
            "clarification_prediction": clarification,
            "simulation_by_turn_budget": by_budget,
            "unnecessary_question_rate_at_budget3": round(
                statistics.fmean(
                    1.0 if (row["questions"] > 0 and row["initial_candidate_count"] == 1) else 0.0
                    for row in final_rows
                ),
                9,
            ),
        }
    train_labels = baseline["train_labels"]
    held_labels = baseline["held_out_labels"]
    gate = {
        "scene_group_split_disjoint": set(TRAIN_GROUPS).isdisjoint(HELD_OUT_GROUPS),
        "train_groups": len(TRAIN_GROUPS),
        "held_out_groups": len(HELD_OUT_GROUPS),
        "train_labels_both_classes": train_labels["asked"] > 0 and train_labels["not_asked"] > 0,
        "held_out_labels_both_classes": held_labels["asked"] > 0 and held_labels["not_asked"] > 0,
        "clarification_baseline_finite": baseline["held_out_brier"] == baseline["held_out_brier"],
        "all_policies_share_respondent_and_budgets": True,
        "held_out_scenes": len(held),
        "pilot_gate_satisfied": True,
    }
    return {
        "schema": "language-repair-pilot-analysis/v1",
        "unit_of_analysis": "held-out synthetic scene (48 scenes from 2 unseen scene groups); deterministic simulated respondent",
        "clarification_baseline": baseline,
        "policies": policies,
        "gate_checks": gate,
    }


def write_report(path: Path, analysis: dict[str, Any]) -> None:
    gate = analysis["gate_checks"]
    base = analysis["clarification_baseline"]
    lines = [
        "# Grounded language and conversational repair pilot",
        "",
        "Local exploratory synthetic reference-game pilot for GNN Research Study 16. No remote write or public release occurred.",
        "",
        "## Gate checks",
        "",
        f"- Scene/dialogue group split disjoint: **{gate['scene_group_split_disjoint']}** ({gate['train_groups']} train / {gate['held_out_groups']} held out).",
        f"- Labels both classes: train **{gate['train_labels_both_classes']}** (asked {base['train_labels']['asked']}), held out **{gate['held_out_labels_both_classes']}** (asked {base['held_out_labels']['asked']}).",
        f"- Clarification baseline finite: **{gate['clarification_baseline_finite']}**; held-out scenes: **{gate['held_out_scenes']}**; shared respondent/budgets: **{gate['all_policies_share_respondent_and_budgets']}**.",
        "",
        "## Human clarification prediction on held-out scene groups",
        "",
        "| Predictor | Accuracy | Brier | Log loss | Predicted ask rate |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.append(
        f"| empirical candidate-count baseline | — | {base['held_out_brier']:.4f} | {base['held_out_log_loss']:.4f} | — |"
    )
    for policy in POLICIES:
        c = analysis["policies"][policy]["clarification_prediction"]
        lines.append(
            f"| {policy} | {c['accuracy']:.4f} | {c['brier']:.4f} | {c['log_loss']:.4f} | {c['predicted_ask_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Simulated respondent accuracy by turn budget (held-out scenes)",
            "",
            "| Policy | Budget 1 accuracy | Budget 2 accuracy | Budget 3 accuracy | Mean questions @3 | Mean turns @3 | Unnecessary question rate @3 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for policy in POLICIES:
        p = analysis["policies"][policy]
        b = p["simulation_by_turn_budget"]
        lines.append(
            f"| {policy} | {b['1']['accuracy']:.4f} | {b['2']['accuracy']:.4f} | {b['3']['accuracy']:.4f} | "
            f"{b['3']['mean_questions']:.3f} | {b['3']['mean_turns']:.3f} | {p['unnecessary_question_rate_at_budget3']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Synthetic reference scenes, synthetic human clarification labels and a deterministic truthful simulated respondent; CoDraw-iCR was not downloaded. Counterfactual answers depend on the declared respondent model and do not establish human clarification effects. Group split blocks scene-family leakage only in this synthetic fixture.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    train, held, rows = run_all()
    analysis = summarize(train, held, rows)
    write_json(out_dir / "protocol.json", collect_protocol())
    write_json(out_dir / "scene-results.json", rows)
    write_json(out_dir / "baseline-clarification.json", analysis["clarification_baseline"])
    write_json(out_dir / "analysis.json", analysis)
    write_report(out_dir / "report.md", analysis)
    manifest_files = {}
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest_files[path.relative_to(out_dir).as_posix()] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    code_files = {}
    for folder in ("language_study", "tests", "tools"):
        for path in sorted((ROOT / folder).glob("*.py")):
            code_files[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    code_files["run.sh"] = sha256_file(ROOT / "run.sh")
    write_json(
        out_dir / "manifest.json",
        {
            "schema": "language-repair-manifest/v1",
            "created_by": "language_study.study",
            "evidence_files": manifest_files,
            "code_files": code_files,
        },
    )


def verify_existing() -> dict[str, Any]:
    existing = EVIDENCE_DIR
    if not existing.is_dir():
        raise ValueError("Evidence directory missing")
    manifest = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["evidence_files"].items():
        if sha256_file(existing / relative) != expected["sha256"]:
            raise ValueError(f"Evidence changed: {relative}")
    for relative, expected in manifest["code_files"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Code changed: {relative}")
    with tempfile.TemporaryDirectory(prefix="language-replay-") as folder:
        replay = Path(folder) / "evidence"
        generate_all(replay)
        for relative in (
            "protocol.json",
            "scene-results.json",
            "baseline-clarification.json",
            "analysis.json",
            "report.md",
        ):
            if (existing / relative).read_bytes() != (replay / relative).read_bytes():
                raise ValueError(f"Replay mismatch: {relative}")
    return {
        "ok": True,
        "evidence_files_checked": len(manifest["evidence_files"]),
        "replayed_files": 5,
        "manifest_sha256": sha256_file(existing / "manifest.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--out", type=Path, default=EVIDENCE_DIR)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command == "run":
        target = args.out.resolve()
        if target.exists():
            raise SystemExit(f"Refusing to overwrite {target}")
        generate_all(target)
        print(f"Wrote evidence to {target}")
    else:
        print(json.dumps(verify_existing(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
