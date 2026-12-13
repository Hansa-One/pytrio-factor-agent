"""Build a time-forward revision-choice SFT set from archived 2022 Q2 runs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .data import load_market
from .factors import compile_factor
from .revision_judge import SYSTEM, THRESHOLD
from .scoring import Scorer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "corpora" / "revision-accept-v1"
VARIANTS = ("base", "mean-example", "action-schema")


def packed(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _score(scorer: Scorer, expression: str) -> dict:
    result = scorer.score(compile_factor(expression, chinese=True))
    if not result["valid"]:
        raise ValueError(f"unscorable archived factor: {expression}")
    return result


def build(output: Path = OUTPUT) -> Path:
    """Create immutable messages and an evaluator-only provenance sidecar."""
    train_messages = []
    evaluator_rows = []
    source_hashes = {}
    for variant in VARIANTS:
        source = ROOT / "examples" / "zh1-q2-2022" / variant
        config_path = source / "config.json"
        turns_path = source / "turns.jsonl"
        report_path = source / "report.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        task = config["task"]
        market_dir = ROOT / "work" / "revision-train-2022"
        manifest_path = market_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"prepare ModelScope data first: {manifest_path}")
        source_hashes[str(config_path.relative_to(ROOT))] = digest(config_path)
        source_hashes[str(turns_path.relative_to(ROOT))] = digest(turns_path)
        source_hashes[str(report_path.relative_to(ROOT))] = digest(report_path)
        source_hashes[str(manifest_path.relative_to(ROOT))] = digest(manifest_path)

        turns = [json.loads(line) for line in turns_path.read_text(encoding="utf-8").splitlines()]
        candidates = []
        seen_expressions = set()
        for turn in turns:
            action = json.loads(turn["action"])
            response = turn.get("feedback", {}).get("feedback", {})
            if action.get("action") != "evaluate" or not response.get("valid"):
                continue
            expression = action["expression"]
            if expression in seen_expressions:
                continue
            seen_expressions.add(expression)
            candidates.append({
                "id": turn["feedback"]["id"],
                "expression": expression,
                "feedback": response,
            })
        if len(candidates) < 2:
            continue

        market = load_market(market_dir / "market.parquet")
        scored = {}
        for window in ("feedback", "judge"):
            start, end = task[window]
            scorer = Scorer(
                {name: frame.loc[:end] for name, frame in market.items()},
                start,
                end,
                pool_size=task["pool_size"],
                top_k=task["top_k"],
                cost_bps=task["cost_bps"],
            )
            for candidate in candidates:
                expression = candidate["expression"]
                result = _score(scorer, expression)
                if window == "feedback":
                    recorded = candidate["feedback"]
                    if abs(result["net_active"] - recorded["net_active"]) > 1e-12:
                        raise ValueError(f"visible score mismatch: 2022/{variant}/{candidate['id']}")
                scored[(window, expression)] = result

        original = candidates[0]
        for revision in candidates[1:]:
            delta = scored[("judge", revision["expression"])]["net_active"] - scored[("judge", original["expression"])]["net_active"]
            action = "accept_revision" if delta > THRESHOLD else "retain_original" if delta < -THRESHOLD else "insufficient_evidence"
            visible = {}
            for name, candidate in (("original", original), ("revision", revision)):
                result = scored[("feedback", candidate["expression"])]
                visible[name] = {
                    "net_active": result["net_active"],
                    "coverage": result["coverage"],
                    "turnover": result["turnover"],
                    "periods": [
                        {"ordinal": period["ordinal"], "active": period["strategy_net"] - period["benchmark_net"]}
                        for period in result["periods"]
                    ],
                }
            identifier = f"q2-2022-{variant}-{revision['id']}"
            user = {"original": original["expression"], "revision": revision["expression"], "visible": visible}
            train_messages.append({
                "id": identifier,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))},
                    {"role": "assistant", "content": json.dumps({"action": action}, separators=(",", ":"))},
                ],
            })
            evaluator_rows.append({
                "id": identifier,
                "source": f"examples/zh1-q2-2022/{variant}",
                "original_id": original["id"],
                "revision_id": revision["id"],
                "action": action,
                "delta": delta,
                "judge": {
                    name: scored[("judge", candidate["expression"])]["net_active"]
                    for name, candidate in (("original", original), ("revision", revision))
                },
            })

    if len(train_messages) != 10:
        raise ValueError(f"expected 10 distinct Q2 2022 revision pairs, got {len(train_messages)}")
    if len({row["id"] for row in train_messages}) != len(train_messages):
        raise ValueError("duplicate training IDs")
    counts = Counter(json.loads(row["messages"][-1]["content"])["action"] for row in train_messages)

    earliest_dev_feedback = "9999-12-31"
    for year in (2022, 2023, 2024):
        task_cfg = json.loads((ROOT / "examples" / "alpha-active-autumn" / str(year) / "lora" / "config.json").read_text(encoding="utf-8"))["task"]
        earliest_dev_feedback = min(earliest_dev_feedback, task_cfg["feedback"][0])
    latest_train_judge = max(
        json.loads((ROOT / "examples" / "zh1-q2-2022" / variant / "config.json").read_text(encoding="utf-8"))["task"]["judge"][1]
        for variant in VARIANTS
    )
    if latest_train_judge >= earliest_dev_feedback:
        raise ValueError("training judge window overlaps or follows the development feedback window")

    output.mkdir(parents=True, exist_ok=False)
    train_dir = output / "train"
    train_dir.mkdir()
    (train_dir / "messages.jsonl").write_text("".join(packed(row) + "\n" for row in train_messages), encoding="utf-8")
    (train_dir / "evaluator.jsonl").write_text("".join(packed(row) + "\n" for row in evaluator_rows), encoding="utf-8")
    messages_path = train_dir / "messages.jsonl"
    evaluator_path = train_dir / "evaluator.jsonl"
    manifest = {
        "version": "revision-accept-v1",
        "split": "training_only",
        "task": "accept_revision / retain_original / insufficient_evidence",
        "model_target": "Qwen/Qwen3.8-27B",
        "source_model": "Qwen/Qwen3.5-4B",
        "source_runs": [f"examples/zh1-q2-2022/{variant}" for variant in VARIANTS],
        "train_pairs": len(train_messages),
        "class_counts": dict(counts),
        "threshold_net_active": str(THRESHOLD),
        "train_feedback_window": ["2022-04-08", "2022-05-13"],
        "train_judge_window": ["2022-05-16", latest_train_judge],
        "development_feedback_starts_after": latest_train_judge,
        "development_earliest_feedback": earliest_dev_feedback,
        "development_sources": [f"examples/alpha-active-autumn/{year}/lora" for year in (2022, 2023, 2024)],
        "independent_windows": 1,
        "limitations": "Ten pairs come from three prompt variants on one 2022 Q2 market window; this supports only a bounded pilot, not a generalization claim. Development cases are public and not a blind test.",
        "files": {
            "train/messages.jsonl": digest(messages_path),
            "train/evaluator.jsonl": digest(evaluator_path),
        },
        "inputs": source_hashes,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({"output": str(output), "train_pairs": len(train_messages), "class_counts": dict(counts), "latest_train_judge": latest_train_judge, "earliest_dev_feedback": earliest_dev_feedback})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    build(parser.parse_args().output)
