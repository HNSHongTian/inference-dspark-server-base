"""Offline diagnostics. Only score complete seven-token windows in the exact common prefix."""

import argparse
import json
from pathlib import Path


def inspect_run(target, hybrid):
    if target["prompt_ids"] != hybrid["prompt_ids"]:
        raise ValueError("Prompt mismatch")
    a, b = target["generated"], hybrid["generated"]
    if (
        not a
        or len(a) != len(b)
        or any(len(x["generated"]) != x["tokens"] for x in (target, hybrid))
    ):
        raise ValueError("Incomplete or unequal output lengths")
    prefix = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), len(a))
    start = len(target["prompt_ids"])
    report = {"exact": prefix == len(a), "common_prefix": prefix, "total": len(a)}
    if prefix < len(a):
        report["first_diff"] = {
            "index": prefix,
            "absolute_position": start + prefix,
            "target": a[prefix],
            "hybrid": b[prefix],
        }
    rows = [(i, r) for i, r in enumerate(hybrid["rows"]) if r["anchor_pos"] >= start]
    if not rows or rows[0][1]["anchor_pos"] != start:
        raise ValueError("Missing first decode anchor")
    hist = {m: [0] * 7 for m in ("dspark7", "hybrid7")}
    n = won = lost = same = 0
    for k, (i, r) in enumerate(rows):
        p = r["anchor_pos"]
        j = p - start
        if j >= prefix:
            break
        if (
            r["anchor"] != b[j]
            or r["mtp_anchor"] != b[j]
            or r["mtp_anchor_pos"] != p
            or r["sample_positions"] != list(range(p + 1, p + 8))
            or not r["slots_ok"]
            or len(r["dspark7"]) != 7
            or len(r["hybrid7"]) != 7
            or r["mtp1"] != r["hybrid7"][0]
            or r["markov_inputs"] != r["hybrid7"][:6]
        ):
            raise ValueError(f"Invalid trace at round {i}")
        step = rows[k + 1][1]["anchor_pos"] - p if k + 1 < len(rows) else None
        if step is not None and not 1 <= step <= 8:
            raise ValueError(f"Invalid advance at round {i}: {step}")
        if (
            prefix < len(a)
            and j < prefix <= j + 8
            and (step is None or prefix <= j + step)
        ):
            offset = prefix - j - 1
            kind = (
                "unknown"
                if step is None
                else (
                    "accepted"
                    if offset < step - 1
                    else ("bonus" if step == 8 else "replacement")
                )
            )
            report["boundary_round"] = {
                "round_index": i,
                "anchor_pos": p,
                "advance": step,
                "offset": offset,
                "inferred_kind": kind,
                "mtp1": r["mtp1"],
                "dspark7": r["dspark7"],
                "hybrid7": r["hybrid7"],
                "output_in_round": b[j + 1 : prefix + 1],
            }
        if j + 7 >= prefix:
            continue
        ref = a[j + 1 : j + 8]
        lengths = {}
        for method, h in hist.items():
            size = next((t for t in range(7) if r[method][t] != ref[t]), 7)
            lengths[method] = size
            for t in range(size):
                h[t] += 1
        if r["dspark7"][0] == r["mtp1"]:
            same += 1
            if r["dspark7"] != r["hybrid7"]:
                raise ValueError(f"Same first token, different chains at round {i}")
        if step != lengths["hybrid7"] + 1 and j + 8 < prefix:
            raise ValueError(f"Invalid advance within shared prefix at round {i}")
        won += lengths["hybrid7"] > lengths["dspark7"]
        lost += lengths["hybrid7"] < lengths["dspark7"]
        n += 1
    if prefix and rows[-1][1]["anchor_pos"] + 8 < start + prefix - 1:
        raise ValueError("Incomplete trace")
    report["complete_common_windows"] = n
    if n:
        metrics = {
            m: {"AL": 1 + sum(h) / n, "pos": [v / n for v in h]}
            for m, h in hist.items()
        }
        report["common_prefix_only"] = {
            **metrics,
            "delta_AL": metrics["hybrid7"]["AL"] - metrics["dspark7"]["AL"],
            "rescued": won,
            "regressed": lost,
            "same_first": same,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    report = inspect_run(
        *(
            json.loads((root / f"{name}.json").read_text())
            for name in ("target", "hybrid")
        )
    )
    print(json.dumps(report, indent=2))
