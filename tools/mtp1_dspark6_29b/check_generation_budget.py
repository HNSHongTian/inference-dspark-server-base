"""Inspect a prepared/full benchmark and optionally export a clean input-only copy."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--row", type=int, default=48, help="1-based row in each input file")
    p.add_argument("--tokens", type=int)
    p.add_argument(
        "--out", type=Path, help="New directory, never overwrite the original"
    )
    args = p.parse_args()
    src = args.source

    def read(name):
        return json.loads((src / name).read_text(encoding="utf-8-sig"))

    cfg = read("config.json")
    manifest = read("manifest.json")
    print(
        "Run:",
        {
            k: cfg.get(k)
            for k in (
                "tokens",
                "max_len",
                "respect_eos",
                "batch",
                "enable_tree_mtp_dspark",
                "full_source",
            )
        },
    )
    tokens = cfg["tokens"] if args.tokens is None else args.tokens
    reserve = cfg.get("block_size", 7)
    max_len = cfg["max_len"]
    budget = max_len - tokens - reserve
    if tokens < 8 or budget < 1 or reserve != 7 or args.row < 1:
        p.error("Expected B7, tokens>=8, positive prompt budget and row")
    print(f"Prompt budget={budget}, generation={tokens}, draft reserve={reserve}")

    def rows(path):
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                yield line, json.loads(line)

    for j, ds in enumerate(manifest):
        path = src / f"input_{j}.jsonl"
        total = kept = 0
        for total, (_, row) in enumerate(rows(path), 1):
            n = len(row["ids"])
            kept += n <= budget
            if total == args.row or n > budget:
                print(
                    ds["name"],
                    "row",
                    total,
                    "index",
                    total - 1,
                    "record",
                    row.get("record"),
                    "prompt",
                    n,
                    "available",
                    max_len - n,
                    "status",
                    "OVER_CONTEXT"
                    if n + tokens > max_len
                    else "RESERVE_ONLY"
                    if n > budget
                    else "OK",
                )
        print(ds["name"], "total", total, "kept", kept, "excluded", total - kept)
        if total != ds["selected"] or kept == 0:
            p.error(f"{path}: unexpected count or no eligible rows")
        ds["selected"] = kept
        ds["skipped_long"] = ds.get("skipped_long", 0) + total - kept
        ds["eligible"] = kept
    if not args.out:
        return
    cfg.update(tokens=tokens, respect_eos=False)
    for key in (
        "full_source",
        "reference_mode",
        "speed_only",
        "aligned_schedule",
        "enable_tree_mtp_dspark",
    ):
        cfg.pop(key, None)
    args.out.mkdir(parents=True, exist_ok=False)
    for j in range(len(manifest)):
        name = f"input_{j}.jsonl"
        with (args.out / name).open("x", encoding="utf-8") as f:
            for line, row in rows(src / name):
                if len(row["ids"]) <= budget:
                    f.write(line.rstrip("\r\n") + "\n")
    for name, data in (("manifest.json", manifest), ("config.json", cfg)):
        (args.out / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print("Prepared:", args.out)


if __name__ == "__main__":
    main()
