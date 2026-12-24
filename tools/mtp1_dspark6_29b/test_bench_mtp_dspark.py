import json
import sys
from types import SimpleNamespace as NS

import bench_mtp_dspark as b
import pytest


def test_all_phases(tmp_path, monkeypatch):
    class Engine:
        def __init__(self, **kwargs):
            self.trace = kwargs["additional_config"].get("mtp1_dspark6", {}).get("trace")
            self.calls = 0
            self.sync = kwargs.get("async_scheduling") is False

        def collective_rpc(self, name, args=()):
            if name == "bench_trace_begin":
                assert self.trace is None
                assert self.sync
                self.trace = str(tmp_path / args[0])
                return [1, 0]
            if name == "bench_trace_end":
                text = b.Path(self.trace).read_text()
                self.trace = None
                return [(1, args[0], ""), (0, args[0], text)]
            return [[i, "AlignedGreedy", self.calls, 0] for i in (1, 0)]

        def generate(self, inputs, params, use_tqdm):
            self.calls += 1
            if self.trace:
                event = {
                    "anchor_pos": 2,
                    "anchor": 0,
                    "mtp_anchor": 0,
                    "mtp_anchor_pos": 2,
                    "slots_ok": True,
                    "dspark7": [9] * 7,
                    "hybrid7": list(range(1, 8)),
                    "sample_positions": list(range(3, 10)),
                    "mtp1": 1,
                    "markov_inputs": list(range(1, 7)),
                }
                b.Path(self.trace).write_text(json.dumps(event) + "\n")
            return [NS(prompt_token_ids=i["prompt_token_ids"], outputs=[NS(token_ids=list(range(8)))]) for i in inputs]

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=Engine, SamplingParams=NS))
    cfg = {
        "model": "m",
        "draft": "d",
        "extra": {},
        "tp": 2,
        "batch": 2,
        "max_len": 64,
        "batched_tokens": 64,
        "memory": 0.8,
        "seed": 42,
        "tokens": 8,
        "repeat": 2,
        "respect_eos": False,
        "speed_only": False,
    }
    b.dump(tmp_path / "config.json", cfg)
    b.dump(tmp_path / "manifest.json", [{"name": "demo", "selected": 21, "skipped_long": 0}])
    (tmp_path / "input_0.jsonl").write_text('{"ids":[1,2]}\n' * 21)
    for mode in b.MODES:
        b.run_phase(tmp_path, mode)
    b.summarize(tmp_path, cfg)
    s = b.read(tmp_path / "summary.json")[0]
    assert s["status"] == "OK" and s["rescued"] == 21 and s["delta_AL"] == 7 and s["pos0_gain_pp"] == 100
    assert s["anchors"] == 21 and s["gain_ci_low_pct"] is not None
    path = tmp_path / "hybrid_0.jsonl"
    path.write_text(path.read_text().replace('"exact": true', '"exact": false', 1))
    with pytest.raises(SystemExit):
        b.summarize(tmp_path, cfg)
    assert b.read(tmp_path / "summary.json")[0]["status"] == "CHECK"


def test_format():
    tok = NS(
        encode=lambda x, **kw: [3],
        apply_chat_template=lambda msgs, **kw: {"input_ids": [len(msgs), len(msgs[-1]["content"])]},
    )
    assert b.encode(tok, {"turns": ["a", "b"]}, "auto", "true")[0] == [1, 1]
    assert b.encode(tok, {"prompt": "abc"}, "auto", "true")[0] == [3]
    assert b.encode(tok, {"prompt": "abc"}, "chat:prompt", "true")[0] == [1, 3]
    with pytest.raises(ValueError):
        b.encode(tok, {"messages": [{"role": "assistant", "content": "x"}]}, "auto", "true")


def test_guard():
    with pytest.raises(RuntimeError):
        b.check_rpc([[0, "AlignedGreedy", 3, 0]], [[0, "AlignedGreedy", 5, 1]], 1)
    with pytest.raises(ValueError):
        b.paired([1], list(range(8)), [])


def test_per_request_trace(tmp_path):
    worker = b.BenchWorker()
    spec = NS(trace=None)
    worker.model_runner = NS(speculator=spec)
    worker.rank = 0
    worker.bench_trace_begin("old")
    old = b.Path(spec.trace)
    old.write_text('{"anchor_pos":202}')
    assert worker.bench_trace_end("old")[2] == '{"anchor_pos":202}'
    worker.bench_trace_begin("next")
    new = b.Path(spec.trace)
    assert new != old and not old.exists() and not new.read_text()
    new.write_text('{"anchor_pos":76}')
    assert worker.bench_trace_end("next") == (0, "next", '{"anchor_pos":76}')
    assert spec.trace is None and not new.exists()
    with pytest.raises(ValueError, match="expected 76"):
        b.paired([1] * 76, list(range(128)), [dict(anchor_pos=202, dspark7=[0] * 7, hybrid7=[0] * 7)])
