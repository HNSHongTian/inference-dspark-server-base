"""Serial /v1/completions with exact prompt IDs and native vLLM Prometheus deltas."""

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


def parse(text):
    counts = Counter()
    for line in text.splitlines():
        match = re.fullmatch(
            r"vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|accepted_tokens_per_pos)_total(\{.*\})?\s+(\S+)(?:\s+\d+)?",
            line,
        )
        if match:
            key, labels, value = match.groups()
            if key == "accepted_tokens_per_pos":
                key = "pos" + re.search(r'position="(\d+)"', labels)[1]
            counts[key] += int(float(value))
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["native", "dspark", "hybrid", "tree"])
    p.add_argument("file", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8006")
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--max-len", type=int, default=131072)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--respect-eos", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = "xing4-" + a.mode

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            a.url.rstrip("/") + path, data, {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=1800) as resp:
                return resp.read().decode()
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode()[:1200]) from e

    def snap():
        c = parse(request("/metrics"))
        if not {"drafts", "draft_tokens", "accepted_tokens"} <= c.keys():
            raise RuntimeError("No speculative metrics. Check /metrics and log stats.")
        return c

    def generate(ids):
        r = json.loads(
            request(
                "/v1/completions",
                {
                    "model": model,
                    "prompt": ids,
                    "temperature": 0,
                    "max_tokens": a.tokens,
                    "ignore_eos": not a.respect_eos,
                    "stream": False,
                },
            )
        )
        u = r["usage"]
        if u["prompt_tokens"] != len(ids) or (
            not a.respect_eos and u["completion_tokens"] != a.tokens
        ):
            raise RuntimeError(
                f"Unexpected usage: {u}, finish={r['choices'][0].get('finish_reason')}"
            )
        return u["completion_tokens"], hashlib.sha256(
            r["choices"][0]["text"].encode()
        ).hexdigest()

    models = {m["id"]: m for m in json.loads(request("/v1/models"))["data"]}
    if model not in models:
        p.error(f"Expected {model}, found {list(models)}")
    cap = min(a.max_len, models[model].get("max_model_len") or a.max_len)
    samples = []
    skipped = []
    fingerprint = hashlib.sha256()
    with a.file.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row.get("ids", row.get("input_ids"))
            if (
                not isinstance(ids, list)
                or not ids
                or not all(type(x) == int and x >= 0 for x in ids)
            ):
                p.error(f"Row {i} requires ids or input_ids")
            if len(ids) + a.tokens + 7 > cap:
                skipped.append(i)
                continue
            samples.append((i, ids))
            fingerprint.update(json.dumps(ids).encode() + b"\n")
            if len(samples) == a.limit:
                break
    if not samples:
        p.error("No eligible inputs")
    a.out.mkdir(parents=True, exist_ok=False)
    print("Eligible", len(samples), "skipped", len(skipped), "warming up", flush=True)
    generate(samples[0][1])
    time.sleep(1)
    before = snap()
    total = 0
    start = time.monotonic()
    with (a.out / "requests.jsonl").open("w") as f:
        for j, (i, ids) in enumerate(samples, 1):
            t = time.monotonic()
            tokens, digest = generate(ids)
            elapsed = time.monotonic() - t
            total += tokens
            print(
                json.dumps(
                    {
                        "row": i,
                        "prompt": len(ids),
                        "generated": tokens,
                        "seconds": elapsed,
                        "text_sha256": digest,
                    }
                ),
                file=f,
                flush=True,
            )
            print(
                f"{model} {j}/{len(samples)} {100 * j / len(samples):.1f}% row={i} {elapsed:.2f}s",
                flush=True,
            )
    duration = time.monotonic() - start
    time.sleep(1)
    after = snap()
    d = after.copy()
    d.subtract(before)
    n = d["drafts"]
    pos = [d[f"pos{i}"] for i in range(7)]
    result = {
        "mode": a.mode,
        "prompts": len(samples),
        "skipped_rows": skipped,
        "input_sha256": fingerprint.hexdigest(),
        "max_len": cap,
        "max_tokens": a.tokens,
        "respect_eos": a.respect_eos,
        "before": before,
        "after": after,
        "delta": d,
        "tok_s": total / duration,
        "ms_per_request": 1000 * duration / len(samples),
    }
    good = (
        n > 0
        and d["draft_tokens"] > 0
        and min(d.values()) >= 0
        and d["accepted_tokens"] <= d["draft_tokens"]
    )
    if good:
        result.update(
            AL=1 + d["accepted_tokens"] / n,
            accept_rate=d["accepted_tokens"] / d["draft_tokens"],
        )
        if all(f"pos{i}" in after for i in range(7)):
            result.update(pos=[x / n for x in pos])
            good = (
                sum(pos) == d["accepted_tokens"]
                and n >= pos[0]
                and pos == sorted(pos, reverse=True)
            )
    result["counters_consistent"] = good
    report = json.dumps(result, indent=2)
    (a.out / "summary.json").write_text(report + "\n")
    print(report)
    if not good:
        raise SystemExit("Check metrics before comparing results")


if __name__ == "__main__":
    main()
