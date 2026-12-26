"""Offline check of saved before/native vs target; run with the original, unchanged prompt files."""

import argparse
import json
import re
from pathlib import Path


def repeat(ids):
    hits = []
    for k in range(1, 17):
        same = "".join("1" if x == y else "0" for x, y in zip(ids, ids[k:]))
        for m in re.finditer("1+", same):
            n = len(m[0]) + k
            if n >= max(64, 4 * k):
                hits.append((n, -k, m.start()))
    if hits:
        n, k, i = max(hits)
        return i, n, -k


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("compare", type=Path)
    ap.add_argument("--show", action="store_true", help="Decode short excerpts locally")
    a = ap.parse_args()
    cfg = read(a.bench / "config.json")
    settings = a.compare / "settings.json"
    if settings.exists():
        st = read(settings)
        if Path(st["source"]).resolve() != a.bench.resolve() or st["config"] != cfg:
            ap.error("Source or config mismatch")
    model = Path(cfg["model"])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True, local_files_only=True)
    eos = set()
    for name in ("config.json", "generation_config.json"):
        if (model / name).exists():
            value = read(model / name).get("eos_token_id")
            print(name, value)
            eos.update(x for x in (value if isinstance(value, list) else [value]) if isinstance(x, int))
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    marker = tok.encode("<_end>", add_special_tokens=False)
    print("tokenizer EOS", tok.eos_token_id, "<_end>", marker, "respect_eos", cfg.get("respect_eos"))
    groups = {
        m: {r["index"]: r["output"] for r in read(a.compare / (m + ".json"))}
        for m in ("before", "native", "aligned")
        if (a.compare / (m + ".json")).exists()
    }
    with (a.bench / "target_0.jsonl").open() as f:
        target = {r["index"]: r["output"] for r in map(json.loads, f) if r["index"] in groups["before"]}
    with (a.bench / "input_0.jsonl").open() as f:
        for i, line in enumerate(f):
            if i not in groups["before"]:
                continue
            prompt = json.loads(line)["ids"]
            print("index", i, "prompt_len", len(prompt))
            if a.show:
                print("prompt_tail", repr(tok.decode(prompt[-60:])))
            ref = target[i]
            for m, g in {"target": target, **groups}.items():
                ids = g[i]
                rep = repeat(ids)
                end = next((j for j, t in enumerate(ids) if t in eos), None)
                tag = next((j for j in range(len(ids)) if marker and ids[j : j + len(marker)] == marker), None)
                diff = next(
                    (j for j, (x, y) in enumerate(zip(ids, ref)) if x != y),
                    min(len(ids), len(ref)) if ids != ref else None,
                )
                print(m, "first_diff", diff, "eos_candidate", end, "end_marker", tag, "repeat(start,len,period)", rep)
                if a.show and rep:
                    print(repr(tok.decode(ids[max(0, rep[0] - 20) : rep[0] + 36])))
            if i == max(groups["before"]):
                break


if __name__ == "__main__":
    main()
