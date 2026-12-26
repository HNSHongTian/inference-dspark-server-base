import json
import sys
from types import SimpleNamespace as NS

import full_bench as b
import pytest


@pytest.mark.parametrize("reference", ["saved", "none", "fresh"])
@pytest.mark.parametrize("tree", [False, True])
def test_all_phases(tmp_path, monkeypatch, reference, tree):
    modes = []
    class Engine:
        def __init__(self, **kwargs):
            modes.append(kwargs.get("enable_tree_mtp_dspark", False))
            if tree and kwargs["speculative_config"]:
                assert "mtp1_dspark6" in kwargs["additional_config"]
            self.trace = (
                kwargs["additional_config"].get("mtp1_dspark6", {}).get("trace")
            )
            assert kwargs["max_num_scheduled_tokens"] == 58
            self.llm_engine = NS(
                vllm_config=NS(scheduler_config=NS(max_num_scheduled_tokens=58))
            )
            self.calls = 0
            self.sync = kwargs.get("async_scheduling") is False

        def get_metrics(self):
            prefix = "vllm:spec_decode_num_"
            n = self.calls
            return [
                NS(name=prefix + "drafts", value=n),
                NS(name=prefix + "draft_tokens", value=7 * n),
                NS(name=prefix + "accepted_tokens", value=2 * n),
                NS(
                    name=prefix + "accepted_tokens_per_pos",
                    values=[n, n, 0, 0, 0, 0, 0],
                ),
            ]

        def collective_rpc(self, name, args=()):
            if name == "bench_tree_calls":
                assert modes[-1]
                return [(i, self.calls) for i in (1, 0)]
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
            return [
                NS(
                    prompt_token_ids=i["prompt_token_ids"],
                    outputs=[NS(token_ids=list(range(8)))],
                )
                for i in inputs
            ]

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=Engine, SamplingParams=NS))
    cfg = {
        "model": "m",
        "draft": "d",
        "extra": {},
        "tp": 2,
        "batch": 1,
        "reference_mode": reference,
        "max_len": 64,
        "batched_tokens": 64,
        "memory": 0.8,
        "seed": 42,
        "tokens": 8,
        "repeat": 2,
        "respect_eos": False,
        "speed_only": tree,
        "enable_tree_mtp_dspark": tree,
    }
    b.dump(tmp_path / "config.json", cfg)
    b.dump(
        tmp_path / "manifest.json",
        [{"name": "demo", "selected": 21, "skipped_long": 0}],
    )
    (tmp_path / "input_0.jsonl").write_text('{"ids":[1,2]}\n' * 21)
    if reference == "saved":
        (tmp_path / "target_0.jsonl").write_text(
            "".join(
                json.dumps({"index": i, "output": [9] * 8}) + "\n" for i in range(21)
            )
        )
    for mode in b.phase_plan(cfg):
        b.run_phase(tmp_path, mode)
    b.summarize(tmp_path, cfg)
    s = b.read(tmp_path / "summary.json")[0]
    if tree:
        assert modes == [False] * (1 + int(reference == "fresh")) + [True]
        assert s["hybrid_drafts"] == s["tree_drafts"] == 42
        assert s["tree_AL"] == s["hybrid_AL"] == 3
        assert s["hybrid_vs_tree_mismatch"] == 0
        assert "dspark_AL" not in s and "paired_mismatch" not in s
        return
    assert s["dspark_drafts"] == 42 and s["hybrid_drafts"] == 42
    assert s["dspark_AL"] == s["hybrid_AL"] == 3
    assert s["paired_scored_prompts"] == 21 and s["paired_delta_AL"] == 7
    assert s["hybrid_ms_per_request"] > 0 and s["dspark_p95_ms"] > 0
    assert (
        s["status"]
        == {"fresh": "OK", "saved": "CHECK", "none": "UNVERIFIED"}[reference]
    )
    assert s["paired_mismatch"] == {"fresh": 0, "saved": 21, "none": None}[reference]


def test_invalid_counts():
    counters = {"drafts": 1, "draft_tokens": 7, "accepted_tokens": 4}
    with pytest.raises(ValueError):
        b.metric_delta(counters, counters)
    with pytest.raises(RuntimeError):
        b.snapshot_metrics(NS(get_metrics=list))


def test_copy(tmp_path):
    src = tmp_path / "old"
    src.mkdir()
    draft = tmp_path / "model"
    draft.mkdir()
    b.dump(draft / "config.json", {"block_size": 7, "sample_from_anchor": True})
    cfg = {
        "batch": 1,
        "repeat": 1,
        "batched_tokens": 4096,
        "tokens": 512,
        "draft": str(draft),
    }
    cfg["aligned_schedule"] = {**b.schedule_plan(cfg), "version": 1}
    b.dump(src / "config.json", cfg)
    b.dump(src / "target.done.json", {"ok": True, "schedule": cfg["aligned_schedule"]})
    b.dump(src / "manifest.json", [{"name": "test", "selected": 1}])
    (src / "input_0.jsonl").write_text('{"ids":[1]}\n')
    (src / "target_0.jsonl").write_text('{"index":0,"output":[1]}\n')
    dst = tmp_path / "new"
    cfg = b.prepare_full(src, dst, NS(reference="saved", runtime_only=True))
    b.validate_resume(dst, cfg)
    assert list(b.phase_plan(cfg)) == ["dspark", "hybrid"]
    assert (dst / "target_0.jsonl").read_bytes() == (
        src / "target_0.jsonl"
    ).read_bytes()
