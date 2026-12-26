"""Compare saved full and fast paired runs offline, without importing vLLM."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def prompts(root, j):
    for r in rows(root / f"input_{j}.jsonl"):
        yield hashlib.sha256(json.dumps(r["ids"], separators=(",", ":")).encode()).hexdigest(), len(r["ids"])


def score(pairs):
    n = sum(p["anchors"] for p in pairs)
    if not n:
        return {"prompts": len(pairs), "anchors": 0}
    al = [1 + sum(sum(p["hist"][m]) for p in pairs) / n for m in (0, 1)]
    return {"prompts": len(pairs), "anchors": n, "dspark_AL": al[0], "hybrid_AL": al[1], "delta_AL": al[1] - al[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("full", type=Path)
    ap.add_argument("fast", type=Path)
    ap.add_argument("--dataset", type=int, default=0)
    a = ap.parse_args()
    j = a.dataset
    f, g = a.full, a.fast
    cache = g / f"fast_al_t{read(g / 'config.json')['tokens']}_cache"
    c, d = (
        read(f / "config.json"),
        read(cache / "config.json") if (cache / "config.json").exists() else read(g / "config.json"),
    )
    keys = ["model", "draft", "tp", "memory", "seed", "thinking", "max_len", "tokens", "respect_eos", "batched_tokens", "extra"]
    report = {"settings_diff": {k: [c.get(k), d.get(k)] for k in keys if c.get(k) != d.get(k)}}
    full = list(prompts(f, j))
    fast = list(prompts(g, j))
    idx = defaultdict(deque)
    for i, (h, _) in enumerate(full):
        idx[h].append(i)
    report["inputs"] = {
        "full": len(full),
        "fast": len(fast),
        "same_order": full == fast,
        "common": sum((Counter(full) & Counter(fast)).values()),
    }

    def phase(name):
        return {r["index"]: r for r in rows(f / f"{name}_{j}.jsonl") if r.get("repeat", 0) == 0}

    target = phase("target")
    modes = [phase(x) for x in ("dspark", "hybrid", "paired")]
    bad = [{i for i, r in m.items() if not r["exact"]} for m in modes]
    common = set.intersection(*bad)
    report["mismatch_all_three"] = len(common)
    report["same_first_diff_and_token_all_three"] = sum(
        len({(m[i]["first_diff"], m[i]["actual"][0] if m[i]["actual"] else None) for m in modes}) == 1 for i in common
    )
    report["first_diff_hist"] = {}
    for name, m, b in zip(("dspark", "hybrid", "paired"), modes, bad):
        bins = Counter()
        for i in b:
            pos = m[i]["first_diff"]
            label = "0" if not pos else "1-7" if pos < 8 else "8-31" if pos < 32 else "32-127" if pos < 128 else "128+"
            bins[label] += 1
        report["first_diff_hist"][name] = dict(bins)
    groups = {
        k: []
        for k in (
            "full_scored",
            "fast_same_prompts",
            "fast_other_common",
            "fast_matches_target",
            "full_matched_subset",
            "fast_matched_subset",
        )
    }
    groups["full_scored"] = [r["pair"] for r in modes[2].values() if r.get("pair", {}).get("anchors")]
    checks = Counter()
    for k, (h, _) in enumerate(fast):
        if not idx[h]:
            continue
        i = idx[h].popleft()
        path = cache / f"sample_{j}_{k}.json"
        if not path.exists():
            checks["missing_cache"] += 1
            continue
        rec = read(path)
        p = rec["pair"]
        base = modes[2][i].get("pair")
        groups["fast_same_prompts" if base else "fast_other_common"].append(p)
        if any(c.get(x) != d.get(x) for x in ("model", "tokens", "respect_eos")):
            checks["reference_config_diff"] += 1
            continue
        checks["checked"] += 1
        if target[i]["output"] == rec["output"]:
            groups["fast_matches_target"].append(p)
            if base:
                groups["full_matched_subset"].append(base)
                groups["fast_matched_subset"].append(p)
                checks["identical_hist"] += int(base["hist"] == p["hist"])
        else:
            checks["fast_mismatch"] += 1
    report["reference_checks"] = dict(checks)
    report.update({k: score(v) for k, v in groups.items()})
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
