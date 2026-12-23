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
        return """
MTP runtime model_type=deepseek_mtp architecture=DeepSeekMTPModel n_predict=1 hc_mult=4 input_width=3584
dspark_bonus_anchor=False runtime_sample_from_anchor=True num_query_per_req=7 num_speculative_steps=7 mask_id=139
anchor_ok=True masks_ok=True query_positions=[1,2,3,4,5,6,7] sample_indices=[0,1,2,3,4,5,6] sample_positions=[2,3,4,5,6,7,8]
Hybrid registration {"mtp":["model.layers.40.attn"],"dspark":["model.layers.41.attn"]}
MTP1+DSpark6 active. target width=3584 aux_count=3 candidates=(1, 7)
Hybrid KV independent_slots=True groups={"model.layers.40.attn":0,"model.layers.41.attn":1}
"""


@pytest.mark.parametrize(
    "bad,failed", [(None, 0), ("slots_ok", 6), ("markov_inputs", 7), ("anchor_pos", 7), ("output", 8)]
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
    run = Replay(SimpleNamespace(out=tmp_path / "results", model=tmp_path, draft=tmp_path, bad=bad, tokens=17))
    assert run.run() == int(bool(failed))
    assert len(list(run.out.glob("step*.log"))) == 8
    status = list(json.loads((run.out / "summary.json").read_text()).values())
    if failed:
        assert status == ["PASS"] * (failed - 1) + ["FAIL"] + ["SKIP"] * (8 - failed)
    else:
        assert status == ["PASS"] * 8
        assert json.loads((run.out / "paired_metrics.json").read_text())["delta_AL"] == 7
