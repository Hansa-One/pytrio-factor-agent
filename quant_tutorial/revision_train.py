"""One-step PyTRIO revision-choice SFT; default invocation is offline preflight."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from .revision_judge import ACTIONS, SYSTEM, THRESHOLD, sha

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.8-27B"
TRAIN_MESSAGES = ROOT / "corpora" / "revision-accept-v1" / "train" / "messages.jsonl"
TRAIN_MANIFEST = ROOT / "corpora" / "revision-accept-v1" / "manifest.json"
TOKENIZER_PATH = ROOT / "work" / "qwen38-27b-tokenizer"
CHECKPOINT_PATH = ROOT / "reproduce" / "feedback_rl" / "results" / "train" / "checkpoint.json"
DEV_FOLDERS = ("revision-judge-dev1", "revision-judge-dev2")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_for(case: dict) -> str:
    delta = case["judge"]["revision"]["net_active"] - case["judge"]["original"]["net_active"]
    return "accept_revision" if delta > THRESHOLD else "retain_original" if delta < -THRESHOLD else "insufficient_evidence"


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def development_cases() -> list[dict]:
    cases = []
    for folder in DEV_FOLDERS:
        path = ROOT / "examples" / folder
        plan = read(path / "plan.json")
        questions = plan.get("questions", plan.get("cases"))
        answers = {row["id"]: row for row in read(path / "answers.json")}
        if len(questions) != 3:
            raise ValueError(f"expected three frozen development cases in {folder}")
        for case in questions:
            if case["id"] not in answers:
                raise ValueError(f"missing archived base answer for {case['id']}")
            answer = answers[case["id"]]
            prediction = answer.get("action", answer.get("prediction"))
            visible = case["visible"]
            messages = [
                {"role": "system", "content": plan["system"]},
                {"role": "user", "content": json.dumps(
                    {"original": case["original"], "revision": case["revision"], "visible": visible},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )},
            ]
            cases.append({
                "id": case["id"],
                "messages": messages,
                "base_prediction": prediction,
                "label": label_for(case),
                "judge": case["judge"],
            })
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate development case IDs")
    return cases


def build_datums(tokenizer):
    import pytrio as trio

    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer has no EOS token")
    records = read_jsonl(TRAIN_MESSAGES)
    manifest = read(TRAIN_MANIFEST)
    if manifest.get("split") != "training_only" or manifest.get("train_pairs") != len(records):
        raise ValueError("training corpus manifest mismatch")
    if sha(TRAIN_MESSAGES) != manifest["files"]["train/messages.jsonl"]:
        raise ValueError("training messages differ from the frozen corpus")
    datums = []
    input_tokens = 0
    supervised_tokens = 0
    class_counts = Counter()
    prompt_hashes = []
    for record in records:
        messages = record["messages"]
        if ([m['role'] for m in messages] != ['system', 'user', 'assistant']
                or messages[0]['content'] != SYSTEM):
            raise ValueError(f"unexpected training conversation format: {record['id']}")
        user = json.loads(messages[1]["content"])
        if set(user) != {"original", "revision", "visible"}:
            raise ValueError(f"unexpected training prompt fields: {record['id']}")
        answer = json.loads(messages[2]["content"])
        if set(answer) != {"action"} or answer["action"] not in ACTIONS:
            raise ValueError(f"invalid training action: {record['id']}")
        prefix = prompt_ids(tokenizer, messages[:-1])
        target = tokenizer.encode(messages[-1]["content"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if not prefix or not target:
            raise ValueError(f"empty model sequence: {record['id']}")
        model_input = prefix + target[:-1]
        target_tokens = np.zeros(len(model_input), dtype=np.int32)
        weights = np.zeros(len(model_input), dtype=np.float32)
        start = len(prefix) - 1
        target_tokens[start:start + len(target)] = target
        weights[start:start + len(target)] = 1.0
        datum = trio.Datum(
            model_input=trio.ModelInput.from_ints(model_input),
            loss_fn_inputs={"target_tokens": target_tokens, "weights": weights},
        )
        datums.append(datum)
        input_tokens += len(model_input)
        supervised_tokens += len(target)
        class_counts[answer["action"]] += 1
        prompt_hashes.append(digest(prefix))
    if len(datums) != 10 or supervised_tokens <= 10:
        raise ValueError("unexpected revision training batch size or target mask")
    return datums, {
        "train_pairs": len(datums),
        "class_counts": dict(class_counts),
        "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "prompt_hashes": prompt_hashes,
        "manifest_sha256": digest(manifest),
    }


def preflight(checkpoint_path=CHECKPOINT_PATH):
    from transformers import AutoTokenizer

    if not TRAIN_MESSAGES.is_file() or not TRAIN_MANIFEST.is_file():
        raise FileNotFoundError("build corpora/revision-accept-v1 first")
    if not (TOKENIZER_PATH / "tokenizer.json").is_file():
        raise FileNotFoundError(f"missing local tokenizer: {TOKENIZER_PATH}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing Part 2 checkpoint record: {checkpoint_path}")
    source = read(checkpoint_path)
    if source['status'] != 'completed' or source['confirmed_optimizer_updates'] != 1 or source['optimizer_result_uncertain']:
        raise ValueError('expected a completed Part 2 checkpoint')
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    datums, train_summary = build_datums(tokenizer)
    dev = development_cases()
    baseline = metrics_for({case["id"]: case["base_prediction"] for case in dev}, dev, "base")
    config = {
        "model": MODEL,
        "source_state_reference_sha256": digest(source['final_state']),
        "train_manifest_sha256": train_summary["manifest_sha256"],
        "train_pairs": train_summary["train_pairs"],
        "train_classes": train_summary["class_counts"],
        "input_tokens": train_summary["input_tokens"],
        "supervised_tokens": train_summary["supervised_tokens"],
        "learning_rate": 1e-5,
        "optimizer_updates": 1,
        "loss": "cross_entropy",
        "dev_cases": len(dev),
        "archived_base_dev": {key: value for key, value in baseline.items() if key != "rows"},
        "development_only": True,
        "training_prompt_hashes": train_summary["prompt_hashes"],
    }
    return datums, dev, config


def metrics_for(predictions: dict[str, str | None], cases: list[dict], prefix: str) -> dict:
    rows = []
    for case in cases:
        prediction = predictions.get(case["id"])
        delta = case["judge"]["revision"]["net_active"] - case["judge"]["original"]["net_active"]
        chosen_delta = delta if prediction == "accept_revision" else 0.0
        rows.append({"id": case["id"], "prediction": prediction, "label": case["label"], "chosen_delta": chosen_delta})
    return {
        f"{prefix}/accuracy": sum(row["prediction"] == row["label"] for row in rows) / len(rows),
        f"{prefix}/mean_chosen_delta": sum(row["chosen_delta"] for row in rows) / len(rows),
        f"{prefix}/accept_revision": sum(row["prediction"] == "accept_revision" for row in rows),
        f"{prefix}/retain_original": sum(row["prediction"] == "retain_original" for row in rows),
        f"{prefix}/insufficient_evidence": sum(row["prediction"] == "insufficient_evidence" for row in rows),
        f"{prefix}/invalid": sum(row["prediction"] is None for row in rows),
        "rows": rows,
    }


def execute(args, datums, dev, config):
    import pytrio as trio
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "reproduce" / "feedback_rl"))
    from train import append, json_file, online_logger, safe_metrics

    for key in ("PYTRIO_API_KEY", "SWANLAB_API_KEY", "SWANLAB_PROJ_NAME"):
        if not os.environ.get(key):
            raise ValueError(f"Missing {key}; training has not started")
    state_uri = read(args.checkpoint)['final_state']
    if digest(state_uri) != config['source_state_reference_sha256']:
        raise ValueError('Part 2 checkpoint changed after preflight')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    json_file(out / "config.json", config)
    checkpoint = {"status": "starting", "confirmed_optimizer_updates": 0, "optimizer_result_uncertain": False}
    json_file(out / "checkpoint.json", checkpoint)
    sw = None
    try:
        sw = online_logger(out, config)
        sw.log({'archive/' + key: value for key, value in config['archived_base_dev'].items()}, step=0)
        service = trio.ServiceClient(api_key=os.environ["PYTRIO_API_KEY"])
        trainer = service.create_training_client_from_state(state_uri)
        run_name = "revision-accept-" + sw.id
        checkpoint["initial_sampler"] = trainer.save_weights_for_sampler(name=run_name + "-initial").result().path
        checkpoint["status"] = "initial_saved"
        json_file(out / "checkpoint.json", checkpoint)

        append(out / "events.jsonl", {"event": "forward_backward_requested", "loss": "cross_entropy"})
        fw = trainer.forward_backward(datums, loss_fn="cross_entropy", auto_shift=False).result()
        training_metrics = safe_metrics(fw, "train")
        checkpoint["optimizer_requested"] = True
        checkpoint["optimizer_result_uncertain"] = True
        checkpoint["status"] = "optimizer_requested"
        json_file(out / "checkpoint.json", checkpoint)
        append(out / "events.jsonl", {"event": "optimizer_requested"})
        op = trainer.optim_step(trio.AdamParams(learning_rate=1e-5, grad_clip_norm=1.0)).result()
        checkpoint["confirmed_optimizer_updates"] = 1
        checkpoint["optimizer_result_uncertain"] = False
        checkpoint["status"] = "updated"
        training_metrics.update(safe_metrics(op, "optimizer"))
        training_metrics["train/optimizer_updates"] = 1
        json_file(out / "checkpoint.json", checkpoint)
        append(out / "events.jsonl", {"event": "optimizer_confirmed", "metrics": training_metrics})
        sw.log(training_metrics, step=1)

        checkpoint["final_state"] = trainer.save_state(name=run_name + "-state").result().path
        checkpoint["final_sampler"] = trainer.save_weights_for_sampler(name=run_name + "-final").result().path
        checkpoint["status"] = "evaluating"
        json_file(out / "checkpoint.json", checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
        sampler = service.create_sampling_client(base_model=MODEL, model_path=checkpoint["final_sampler"])
        predictions = {}
        answers_path = out / "answers.jsonl"
        for case in dev:
            ids = prompt_ids(tokenizer, case["messages"])
            result = sampler.sample(
                trio.ModelInput.from_ints(ids),
                num_samples=1,
                sampling_params=trio.SamplingParams(seed=17, temperature=0, max_tokens=48, stop=[tokenizer.eos_token_id]),
            ).result()
            seq = result.sequences[0]
            token_ids = list(seq.tokens)
            raw = tokenizer.decode(
                token_ids[:-1] if token_ids[-1:] == [tokenizer.eos_token_id] else token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            try:
                obj = json.loads(raw)
                action = obj.get("action") if isinstance(obj, dict) and set(obj) == {"action"} else None
            except ValueError:
                action = None
            if not isinstance(action, str) or action not in ACTIONS:
                action = None
            predictions[case["id"]] = action
            append(answers_path, {
                "id": case["id"],
                "raw": raw,
                "action": action,
                "tokens": token_ids,
                "logprobs": list(seq.logprobs),
            })
        result_metrics = metrics_for(predictions, dev, "trained")
        sw.log({k: v for k, v in result_metrics.items() if k != "rows"}, step=1)
        report = {"training": training_metrics, "trained_dev": result_metrics, "dev_cases": len(dev)}
        json_file(out / "report.json", report)
        checkpoint["status"] = "completed"
        json_file(out / "checkpoint.json", checkpoint)
        sw.finish()
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except BaseException as exc:
        checkpoint["status"] = "failed"
        json_file(out / "checkpoint.json", checkpoint)
        json_file(out / "failure.json", {
            "type": type(exc).__name__,
            "confirmed_optimizer_updates": checkpoint["confirmed_optimizer_updates"],
            "optimizer_result_uncertain": checkpoint["optimizer_result_uncertain"],
            "instruction": "Inspect the remote run before any retry.",
        })
        if sw is not None:
            sw.finish(state="crashed", error=type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="perform one paid update and six development samples")
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "revision-accept-run1")
    parser.add_argument('--checkpoint', type=Path, help='your completed Part 2 checkpoint.json')
    args = parser.parse_args()
    if args.execute and not args.checkpoint:
        parser.error('--execute requires your own --checkpoint from Part 2')
    datums, dev, config = preflight(args.checkpoint or CHECKPOINT_PATH)
    if not args.execute:
        print(json.dumps({**config, "training": False}, ensure_ascii=False, indent=2))
        return
    execute(args, datums, dev, config)


if __name__ == "__main__":
    main()
