"""Exercise the eight-stage report and its failure paths with synthetic runtime records."""

import json
from types import SimpleNamespace

import pytest
from e2e import Run


class Replay(Run):
    def command(self, name, *cmd):
        return "override deepseek_mtp DeepSeekMTPModel 1"

    def generate(self, mode):
        record = {"prompt_ids": [99], "generated": list(range(17))}
        if mode == "mtp":
            from probe import MTPWidthProbe

            hf = SimpleNamespace(model_type="deepseek_mtp", architectures=["DeepSeekMTPModel"], n_predict=1, hc_mult=4)
            spec = type("AscendMTPSpeculator", (), {})()
            spec.draft_model_config = SimpleNamespace(hf_config=hf)
            record["mtp_workers"] = []
            for rank in range(2):
                width = 14336 if rank == 1 and self.args.bad == "width" else 3584
                spec.hidden_states = SimpleNamespace(shape=(10, width))
                worker = SimpleNamespace(rank=rank, model_runner=SimpleNamespace(speculator=spec))
                record["mtp_workers"].append(MTPWidthProbe.xing4_mtp_metadata(worker))
            if self.args.bad == "missing":
                record["mtp_workers"].pop()
        if mode in ("dspark", "hybrid"):
            from probe import MTPWidthProbe

            cls = "AscendDSparkSpeculator" if mode == "dspark" else "AscendMTP1DSpark6"
            spec = type(cls, (), {})()
            spec.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace())
            spec.sample_from_anchor = True
            spec.num_query_per_req = spec.num_speculative_steps = 7
            spec.parallel_drafting_token_id = 139
            spec._phase0_snapshot = dict(
                anchor_ok=True,
                masks_ok=True,
                query_positions=list(range(1, 8)),
                sample_indices=list(range(7)),
                sample_positions=list(range(2, 9)),
            )
            if mode == "hybrid":
                spec.mtp = SimpleNamespace(draft_attn_layer_names={"model.layers.40.attn"})
                spec.draft_attn_layer_names = {"model.layers.41.attn"}
                spec._forward_snapshot = dict(target_width=3584, aux_count=3, candidates=[1, 7])
                spec._validated_cache_groups = {"model.layers.40.attn": 0, "model.layers.41.attn": 1}
            record["draft_workers"] = [
                MTPWidthProbe.xing4_draft_metadata(
                    SimpleNamespace(rank=i, model_runner=SimpleNamespace(speculator=spec))
                )
                for i in range(2)
            ]
            other = record["draft_workers"][1]
            if mode == "dspark" and self.args.bad == "offset":
                other["phase0"] = dict(spec._phase0_snapshot, sample_positions=list(range(1, 8)))
            elif mode == "dspark" and self.args.bad == "phase0":
                other["phase0"] = None
            elif mode == "hybrid" and self.args.bad == "layout":
                other["phase0"] = dict(spec._phase0_snapshot, sample_indices=list(range(1, 8)))
            elif mode == "hybrid" and self.args.bad in ("mtp", "forward", "groups"):
                other[self.args.bad] = []
        if mode == "dspark" and self.args.bad == "dspark_diff":
            record["generated"][-1] = 99
        if mode == "hybrid":
            record["rows"] = []
            for i in (0, 8):
                row = {
                    "anchor_pos": i + 1,
                    "anchor": i,
                    "mtp_anchor": i,
                    "mtp_anchor_pos": i + 1,
                    "mtp1": i + 1,
                    "dspark7": [90] * 7,
                    "hybrid7": list(range(i + 1, i + 8)),
                    "markov_inputs": list(range(i + 1, i + 7)),
                    "slots_ok": True,
                    "sample_positions": list(range(i + 2, i + 9)),
                }
                record["rows"].append(row)
            if self.args.bad == "output":
                record["generated"][-1] = 99
            elif self.args.bad:
                record["rows"][1][self.args.bad] = False
        (self.out / f"{mode}.json").write_text(json.dumps(record))
        return ""


@pytest.mark.parametrize(
    "bad,failed",
    [
        (None, 0),
        ("width", 2),
        ("missing", 2),
        ("phase0", 3),
        ("offset", 3),
        ("mtp", 4),
        ("layout", 5),
        ("forward", 5),
        ("groups", 6),
        ("slots_ok", 6),
        ("markov_inputs", 7),
        ("anchor_pos", 7),
        ("output", 8),
    ],
)
def test_eight_steps(tmp_path, bad, failed):
    config = {
        "architectures": ["Xing4_0ForCausalLM"],
        "num_nextn_predict_layers": 1,
        "num_hidden_layers": 40,
        "hidden_size": 3584,
        "hc_mult": 4,
        "block_size": 7,
        "mask_token_id": 139,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    run = Replay(SimpleNamespace(out=tmp_path / "results", model=tmp_path, draft=tmp_path, bad=bad, tokens=17, tp=2))
    assert run.run() == int(bool(failed))
    assert len(list(run.out.glob("step*.log"))) == 8
    status = list(json.loads((run.out / "summary.json").read_text()).values())
    if failed:
        assert status == ["PASS"] * (failed - 1) + ["FAIL"] + ["SKIP"] * (8 - failed)
    else:
        assert status == ["PASS"] * 8
        assert json.loads((run.out / "paired_metrics.json").read_text())["delta_AL"] == 7


def test_worker_error_survives_long_shutdown():
    from e2e import diagnostic_excerpt

    log = "Engine ready\n" * 100 + "Worker TP2 RuntimeError: NPU out of memory\n" + "cleanup\n" * 500
    log += "RuntimeError: Engine core initialization failed"
    result = diagnostic_excerpt(log)
    assert "101: Worker TP2 RuntimeError: NPU out of memory" in result
    assert "602: RuntimeError: Engine core initialization failed" in result
    assert "日志为空" in diagnostic_excerpt("")


@pytest.mark.parametrize(
    "bad,continued,tail",
    [
        ("dspark_diff", False, "SKIP"),
        ("dspark_diff", True, "PASS"),
        ("offset", True, "SKIP"),
    ],
)
def test_diagnostic_continuation(tmp_path, bad, continued, tail):
    cfg = dict(
        architectures=["Xing4_0ForCausalLM"],
        num_nextn_predict_layers=1,
        num_hidden_layers=40,
        hidden_size=3584,
        hc_mult=4,
        block_size=7,
        mask_token_id=139,
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    run = Replay(
        SimpleNamespace(
            out=tmp_path / "results",
            model=tmp_path,
            draft=tmp_path,
            bad=bad,
            tokens=17,
            tp=2,
            continue_after_dspark_diff=continued,
        )
    )
    assert run.run() == 1
    assert list(run.status.values()) == ["PASS", "PASS", "FAIL"] + [tail] * 5
