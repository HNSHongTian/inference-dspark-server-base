import json
import sys
from types import SimpleNamespace as NS

import bench_long_al as b
import pytest


def test_lengths_and_counts(tmp_path, monkeypatch):
    source = tmp_path / "d.jsonl"
    source.write_text(
        "".join(json.dumps({"prompt_token_ids": [1] * n}) + "\n" for n in [1023, 1024, 2047, 2048, 3060, 3072])
    )
    cfg = {
        "data": [str(source)],
        "edges": [1, 2, 3],
        "limit": 2,
        "max_len": 3072,
        "tokens": 8,
        "format": "auto",
        "thinking": "true",
        "seed": 42,
        "random": False,
        "extra": {},
        "draft": "d",
        "model": "m",
        "tp": 2,
        "batched_tokens": 512,
        "memory": 0.85,
        "respect_eos": False,
        "modes": ["target", "dspark", "hybrid"],
    }
    b.prepare(tmp_path, cfg, NS(decode=str))
    assert [r["length"] for r in b.rows(tmp_path / "inputs.jsonl")] == [1024, 2047, 2048]
    assert b.read(tmp_path / "manifest.json")["skipped_in_scan"] == {"outside": 2, "overlength": 1}

    class Engine:
        def __init__(self, **kw):
            self.h = "mtp1_dspark6" in kw["additional_config"]
            self.n = 0

        def collective_rpc(self, name):
            return [[r, "AlignedGreedy", self.n, 0] for r in range(2)]

        def get_metrics(self):
            n = self.n + 10
            a = n if self.h else 0
            return [NS(name=k, value=v, values=v) for k, v in zip(b.NAMES, [n, 7 * n, a, [a] + [0] * 6])]

        def generate(self, items, *args, **kw):
            self.n += 1
            return [NS(prompt_token_ids=items[0]["prompt_token_ids"], outputs=[NS(token_ids=[2] * 8)])]

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=Engine, SamplingParams=NS))
    b.dump(tmp_path / "config.json", cfg)
    for mode in cfg["modes"]:
        (tmp_path / mode).mkdir()
        b.run(tmp_path, cfg, mode)
    b.summarize(tmp_path, cfg)
    s = b.read(tmp_path / "summary.json")
    assert s[0]["hybrid_rounds"] == 2 and s[0]["delta_AL"] == 1 and s[1]["status"] == "OK"
    p = tmp_path / "target/0.json"
    b.dump(p, {**b.read(p), "output": [3]})
    with pytest.raises(SystemExit):
        b.summarize(tmp_path, cfg)


def test_invalid():
    with pytest.raises(RuntimeError):
        b.stats([1, 7, 0, 1, 0, 0, 0, 0, 0, 0])
    assert b.stats([3, 21, 8, 2, 1, 1, 1, 1, 1, 1])["AL"] == 1 + 8 / 3
