"""Replay saved tokenized prompts under a common B7 scheduling budget."""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from bench_mtp_dspark import MODES, dump, read, rows, schedule_plan, validate_resume


def choose(n, count, indices):
    if indices:
        if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= n:
            raise ValueError("Invalid or duplicate original indices")
        return indices
    if count < 0:
        raise ValueError("Count must be nonnegative")
    if not count or count >= n:
        return list(range(n))
    selected = [i for i in (20, 27) if i < n][:count]
    selected += [i for i in range(n) if i not in selected][: count - len(selected)]
    return sorted(selected)


def prepare(source, out, dataset, count, indices):
    cfg = read(source / "config.json")
    meta = read(source / "manifest.json")[dataset]
    picks = choose(meta["selected"], count, indices)
    if cfg["batch"] != 1:
        raise ValueError("Use a BATCH=1 source for per-request chunk alignment")
    draft = read(Path(cfg["draft"]) / "config.json")
    if (
        draft["block_size"] != 7
        or draft.get("sample_from_anchor") is not True
        or draft.get("markov_head_type", "vanilla") != "vanilla"
    ):
        raise ValueError("Expected anchor-first B7 vanilla Markov checkpoint")
    cfg.update(
        block_size=draft["block_size"],
        speed_only=False,
        repeat=1,
        datasets=[cfg["datasets"][dataset]],
        replay_source=str(source),
        replay_dataset=dataset,
        original_indices=picks,
    )
    cfg["aligned_schedule"] = schedule_plan(cfg)
    if out is None:
        out = Path(tempfile.mkdtemp(prefix="bench_aligned_", dir=source.parent))
    else:
        out.mkdir(parents=True, exist_ok=False)
    print("Results:", out, flush=True)
    lookup = set(picks)
    saved = {}
    for i, row in enumerate(rows(source / f"input_{dataset}.jsonl")):
        if i in lookup:
            if not row["ids"] or len(row["ids"]) + cfg["tokens"] + 7 > cfg["max_len"]:
                raise ValueError(f"Invalid length for sample {i}")
            saved[i] = json.dumps(row, ensure_ascii=False)
        if len(saved) == len(picks):
            break
    if len(saved) != len(picks):
        raise ValueError("Incomplete source inputs")
    with (out / "input_0.jsonl").open("w", encoding="utf-8") as f:
        for i in picks:
            print(saved[i], file=f)
    dump(out / "config.json", cfg)
    dump(
        out / "manifest.json",
        [
            {
                "name": meta["name"],
                "selected": len(picks),
                "skipped_long": 0,
                "original_skipped_long": meta["skipped_long"],
            }
        ],
    )
    return out


def histogram(records):
    hist = Counter()
    for row in records:
        if not row["exact"]:
            pos = row["first_diff"]
            bucket = next(
                (
                    name
                    for end, name in [
                        (1, "0"),
                        (8, "1-7"),
                        (32, "8-31"),
                        (64, "32-63"),
                        (128, "64-127"),
                        (256, "128-255"),
                    ]
                    if pos < end
                ),
                "256+",
            )
            hist[bucket] += 1
    return dict(hist)


def collect(out, cfg):
    source = Path(cfg["replay_source"])
    j = cfg["replay_dataset"]
    picks = cfg["original_indices"]
    old_target = {r["index"]: r["output"] for r in rows(source / f"target_{j}.jsonl")}
    new_target = list(rows(out / "target_0.jsonl"))
    if [r["index"] for r in new_target] != list(range(len(picks))):
        raise ValueError("Incomplete new target")
    report = {
        "prompts": len(picks),
        "budget": cfg["aligned_schedule"]["max_num_scheduled_tokens"],
        "target_first_changed": [
            i for i, r in zip(picks, new_target) if old_target[i][:1] != r["output"][:1]
        ],
        "original_indices": picks,
        "modes": {},
    }
    for mode in MODES[1:]:
        old = {
            r["index"]: r
            for r in rows(source / f"{mode}_{j}.jsonl")
            if r.get("repeat", 0) == 0
        }
        before = [old[i] for i in picks]
        after = list(rows(out / f"{mode}_0.jsonl"))
        if [r["index"] for r in after] != list(range(len(picks))):
            raise ValueError(f"Incomplete {mode} results")

        def pos(row):
            return None if row["exact"] else row["first_diff"]

        stats = {
            "before": sum(not r["exact"] for r in before),
            "after": sum(not r["exact"] for r in after),
            "before_hist": histogram(before),
            "after_hist": histogram(after),
            "resolved": [
                i
                for i, a, b in zip(picks, before, after)
                if not a["exact"] and b["exact"]
            ],
            "new_mismatches": [
                i
                for i, a, b in zip(picks, before, after)
                if a["exact"] and not b["exact"]
            ],
            "first_diff_by_original_index": {
                str(i): [pos(a), pos(b)] for i, a, b in zip(picks, before, after)
            },
        }
        report["modes"][mode] = stats
        print(
            f"{mode}: mismatch {stats['before']} -> {stats['after']} / {len(picks)}, first_diff {stats['after_hist']}"
        )
    dump(out / "alignment_report.json", report)
    print("Report:", out / "alignment_report.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="Original completed four-mode bench directory"
    )
    p.add_argument("--dataset", type=int, default=0)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--count", type=int, default=20, help="0 = all, default includes 20 and 27"
    )
    group.add_argument(
        "--indices", type=int, nargs="+", help="Original input row indices, zero based"
    )
    p.add_argument("--out", type=Path, help="New output directory")
    p.add_argument(
        "--resume", action="store_true", help="Resume an aligned replay with --out"
    )
    a = p.parse_args()
    source = a.source.resolve()
    out = a.out.resolve() if a.out else None
    if a.resume:
        if not out or not (out / "config.json").exists():
            p.error("Specify the existing aligned replay with --out")
        cfg = read(out / "config.json")
        if cfg.get("replay_source") != str(source):
            p.error("Replay source differs")
        validate_resume(out, cfg)
    else:
        if a.dataset < 0:
            p.error("Invalid dataset index")
        for mode in MODES:
            if not (source / f"{mode}_{a.dataset}.jsonl").is_file():
                p.error(f"Missing {mode} source results")
        out = prepare(source, out, a.dataset, a.count, a.indices)
        cfg = read(out / "config.json")
    print(
        "Schedule:",
        cfg["aligned_schedule"],
        "samples:",
        len(cfg["original_indices"]),
        flush=True,
    )
    here = Path(__file__).resolve().parent
    rc = subprocess.call(
        [
            sys.executable,
            str(here / "bench_mtp_dspark.py"),
            "--out",
            str(out),
            "--resume",
        ],

    )
    if all((out / f"{mode}.done.json").is_file() for mode in MODES):
        validate_resume(out, cfg)
        collect(out, cfg)
    sys.exit(rc)


if __name__ == "__main__":
    main()
