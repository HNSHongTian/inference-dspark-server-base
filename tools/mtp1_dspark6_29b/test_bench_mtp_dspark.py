import json
import sys
from types import SimpleNamespace as NS

import bench_mtp_dspark as b
import pytest


def test_all_phases(tmp_path, monkeypatch):
    class Engine:
        def __init__(self, **kwargs):
            self.trace = kwargs["additional_config"].get("mtp1_dspark6", {}).get("trace")
            assert kwargs["max_num_scheduled_tokens"] == 52
            self.llm_engine = NS(vllm_config=NS(scheduler_config=NS(max_num_scheduled_tokens=52)))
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
        b.paired([1] * 76, list(range(128)), [{"anchor_pos": 202, "dspark7": [0] * 7, "hybrid7": [0] * 7}])


def test_progress(capsys):
    import io

    buf = io.StringIO()
    d = {"name": "math500", "selected": 5}
    assert b.phase_plan({"repeat": 2, "speed_only": True}) == {"target": 1, "dspark": 2, "hybrid": 2}
    b.show_progress("hybrid", d, 1, 2, 3, 0, 10, 15, 25, buf)
    assert "3/5 60.0% | phase 80.0% | overall 92.0%" in buf.getvalue()
    assert capsys.readouterr().out == buf.getvalue()
    b.show_progress("paired", d, 0, 1, 5, 0, 5, 25, 30, buf)
    assert "5/5 100.0% | phase 100.0% | overall 100.0%" in buf.getvalue()


def test_alignment_guards(tmp_path):
    cfg = {"batch": 1, "batched_tokens": 4096, "repeat": 1, "speed_only": False}
    with pytest.raises(ValueError, match="Old"):
        b.validate_resume(tmp_path, cfg)
    cfg["aligned_schedule"] = b.schedule_plan(cfg)
    assert cfg["aligned_schedule"]["max_num_scheduled_tokens"] == 4090
    b.validate_resume(tmp_path, cfg)
    b.dump(tmp_path / "target.done.json", {"ok": True})
    with pytest.raises(ValueError, match="Incompatible"):
        b.validate_resume(tmp_path, cfg)
    with pytest.raises(ValueError, match="Increase"):
        b.schedule_plan(dict(cfg, batched_tokens=6))


def test_replay_and_report(tmp_path):
    import verify_aligned_bench as verify

    assert verify.choose(145, 20, None) == list(range(18)) + [20, 27]
    assert verify.choose(145, 0, None) == list(range(145))
    src = tmp_path / "old"
    src.mkdir()
    draft = tmp_path / "draft"
    draft.mkdir()
    b.dump(draft / "config.json", {"block_size": 7, "sample_from_anchor": True})
    b.dump(
        src / "config.json",
        {
            "batch": 1,
            "draft": str(draft),
            "datasets": [{}],
            "max_len": 100,
            "tokens": 8,
            "batched_tokens": 4096,
        },
    )
    b.dump(src / "manifest.json", [{"name": "demo", "selected": 3, "skipped_long": 0}])

    def save(path, records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    save(src / "input_0.jsonl", [{"ids": [i]} for i in range(3)])
    save(src / "target_0.jsonl", [{"index": i, "output": [1]} for i in range(3)])
    out = verify.prepare(src, tmp_path / "new", 0, 2, [2, 0])
    assert not (out / "target_0.jsonl").exists()
    assert [r["ids"] for r in b.rows(out / "input_0.jsonl")] == [[2], [0]]
    save(
        out / "target_0.jsonl",
        [{"index": 0, "output": [2]}, {"index": 1, "output": [1]}],
    )
    for mode in b.MODES[1:]:
        save(
            src / f"{mode}_0.jsonl",
            [{"index": i, "exact": i != 2, "first_diff": 0} for i in range(3)],
        )
        save(
            out / f"{mode}_0.jsonl",
            [
                {"index": 0, "exact": True},
                {"index": 1, "exact": False, "first_diff": 8},
            ],
        )
    report = verify.collect(out, b.read(out / "config.json"))
    assert report["target_first_changed"] == [2]
    stats = report["modes"]["paired"]
    assert stats["resolved"] == [2] and stats["new_mismatches"] == [0]
    assert stats["after_hist"] == {"8-31": 1}


def test_source_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DSPARK_REPO_ROOT", str(tmp_path))
    for name in ("vllm/vllm", "vllm-ascend/vllm_ascend"):
        package = tmp_path / name
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
    v2 = package / "worker/v2"
    (v2 / "spec_decode").mkdir(parents=True)
    (v2 / "model_runner.py").write_text("from vllm_ascend.worker.v2.spec_decode.dspark_aligned import install_aligned_greedy")
    with pytest.raises(ValueError, match="missing file"):
        b.source_paths()
    (v2 / "spec_decode/dspark_aligned.py").touch()
    assert b.source_paths() == [str((tmp_path / n).resolve()) for n in ("vllm", "vllm-ascend")]
