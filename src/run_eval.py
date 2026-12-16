"""Runs the baseline and Key Condition Verification on the same questions and compares them."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (compare, extract_choice, extract_number, load_config, number_is_correct,  # noqa: E402
                    read_jsonl, write_jsonl)

ROOT = Path(__file__).resolve().parent.parent


def load_items(task, cfg):
    n = cfg["n_arithmetic"] if task == "arithmetic" else cfg["n_commonsense"]
    if cfg["source"] == "sample":
        rows = read_jsonl(ROOT / "data" / f"sample_{task}.jsonl")[: n or None]
        return [dict(task=task, question=r["question"], choices=r.get("choices"), gold=r["answer"]) for r in rows]

    from datasets import load_dataset
    if task == "arithmetic":
        ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=cfg["seed"])
        ds = ds.select(range(min(n or len(ds), len(ds))))
        return [dict(task=task, question=r["question"], choices=None,
                     gold=r["answer"].split("####")[-1].strip().replace(",", "")) for r in ds]
    ds = load_dataset("tau/commonsense_qa", split="validation").shuffle(seed=cfg["seed"])
    ds = ds.select(range(min(n or len(ds), len(ds))))
    return [dict(task=task, question=r["question"],
                 choices=dict(zip(r["choices"]["label"], r["choices"]["text"])), gold=r["answerKey"]) for r in ds]


def is_correct(item, text):
    if item["task"] == "arithmetic":
        return number_is_correct(extract_number(text), item["gold"])
    return extract_choice(text, "".join(item["choices"].keys())) == item["gold"]


def main():
    from modeling import load_model_and_tokenizer, make_llm_batch
    from verifier import run_pipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=["arithmetic", "commonsense", "both"], default="both")
    args = ap.parse_args()
    cfg = load_config(args.config)

    model, tok = load_model_and_tokenizer(cfg["model"], cfg["load_in_4bit"])
    llm = make_llm_batch(model, tok, cfg["max_new_tokens"], cfg["batch_size"])
    tasks = ["arithmetic", "commonsense"] if args.task == "both" else [args.task]

    for task in tasks:
        items = load_items(task, cfg)
        print(f"== {task}: {len(items)} questions with {cfg['model']} ==")
        records = run_pipeline(llm, items)

        base = [is_correct(it, r["draft"]) for it, r in zip(items, records)]
        ver = [is_correct(it, r["final"]) for it, r in zip(items, records)]
        summary = compare(base, ver)
        summary.update({
            "task": task, "model": cfg["model"], "seed": cfg["seed"], "source": cfg["source"],
            "flagged_share": round(sum(r["flagged"] for r in records) / len(records), 4),
            "unparsed_verdicts": sum(not r["verdict_parsed"] for r in records),
            "avg_llm_calls_per_question": round(sum(r["llm_calls"] for r in records) / len(records), 3),
        })

        out = [dict(question=it["question"], gold=it["gold"], base_correct=b, verifier_correct=v, **r)
               for it, b, v, r in zip(items, base, ver, records)]
        write_jsonl(ROOT / "results" / f"records_{task}.jsonl", out)
        (ROOT / "results" / f"summary_{task}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
