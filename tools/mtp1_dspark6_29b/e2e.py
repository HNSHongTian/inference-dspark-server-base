"""Xing4-29B Ascend V2 eager integration checks. Run from an installed matching checkout."""

import argparse
import json
import os
import re
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

from probe import score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Run:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.env = dict(
            os.environ,
            VLLM_USE_V2_MODEL_RUNNER="1",
            VLLM_LOGGING_LEVEL="INFO",
            VLLM_LOGGING_COLOR="0",
            PYTHONUNBUFFERED="1",
        )
        self.env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(ROOT / "vllm"), str(ROOT / "vllm-ascend"), os.getenv("PYTHONPATH")])
        )
        self.status = {}

    def log(self, msg):
        print(msg, flush=True)
        with self.logfile.open("a") as stream:
            print(msg, file=stream)

    def command(self, name, *cmd):
        file = self.out / f"{name}.log"
        self.log(f"Running {name}, worker log: {file}")
        with file.open("x") as stream:
            result = subprocess.run(
                [sys.executable, *cmd], check=False, env=self.env, stdout=stream, stderr=subprocess.STDOUT
            )
        text = file.read_text(errors="replace")
        require(result.returncode == 0, f"{name} exited {result.returncode}, see {file}\n{text[-2000:]}")
        return text

    def generate(self, mode):
        a = self.args
        return self.command(
            mode,
            str(HERE / "probe.py"),
            mode,
            "--model",
            a.model,
            "--draft",
            a.draft,
            "--tp",
            str(a.tp),
            "--tokens",
            str(a.tokens),
            "--prompt",
            a.prompt,
            "--out",
            str(self.out),
            "--extra",
            a.extra,
            "--memory",
            str(a.memory),
            "--defer-comparison",
        )

    def record(self, mode):
        return json.loads((self.out / f"{mode}.json").read_text())

    def compare(self, mode):
        base, actual = self.record("target"), self.record(mode)
        require(base["prompt_ids"] == actual["prompt_ids"], f"{mode} prompt differs")
        a, b = base["generated"], actual["generated"]
        require(len(a) == len(b) == self.args.tokens, "Incomplete generation")
        for i, (x, y) in enumerate(zip(a, b)):
            require(x == y, f"{mode} greedy output differs from target at output index {i}")
        self.log(f"{mode}: all {len(a)} greedy output tokens match target")

    def step1_mtp_config(self):
        self.command("source", str(HERE / "install.py"))
        raw = json.loads((Path(self.args.model) / "config.json").read_text())
        require(
            "Xing4_0ForCausalLM" in raw["architectures"] and raw["num_nextn_predict_layers"] == 1,
            "Expected Xing4 with one native MTP layer",
        )
        self.depth = raw["num_hidden_layers"]
        self.width = raw["hidden_size"]
        self.hc = raw["hc_mult"]
        # Exercise the registered patch, not a hand-coded configuration rewrite.
        text = self.command(
            "override",
            "-c",
            """
import json, sys
from transformers import DeepseekV3Config
from vllm.config import SpeculativeConfig
from vllm_ascend.patch.platform import patch_speculative_config as patch
raw = json.load(open(sys.argv[1]))
cfg = DeepseekV3Config.from_dict(raw)
cfg.model_type = raw["model_type"]
if SpeculativeConfig.hf_config_override is not patch.hf_config_override:
    raise RuntimeError("Ascend override is not registered")
d = SpeculativeConfig.hf_config_override(cfg)
print("override", d.model_type, d.architectures[0], d.n_predict)
""",
            str(Path(self.args.model) / "config.json"),
        )
        require("override deepseek_mtp DeepSeekMTPModel 1" in text, "Incorrect MTP override")
        self.log("Xing4 -> deepseek_mtp / DeepSeekMTPModel / n_predict=1")

    def step2_mhc_width(self):
        self.generate("target")
        text = self.generate("mtp")
        marker = (
            "MTP runtime model_type=deepseek_mtp architecture=DeepSeekMTPModel "
            f"n_predict=1 hc_mult={self.hc} input_width={self.width}"
        )
        require(marker in text and self.hc == 4 and self.width == 3584, "Wrong mHC input width or missing V2 log")
        self.log(marker)
        self.compare("mtp")

    def step3_anchor(self):
        draft = json.loads((Path(self.args.draft) / "config.json").read_text())
        require(
            draft["block_size"] == 7 and draft.get("sample_from_anchor", True) is True,
            "Expected an anchor-first B7 checkpoint",
        )
        self.mask = draft["mask_token_id"]
        text = self.generate("dspark")
        marker = (
            "dspark_bonus_anchor=False runtime_sample_from_anchor=True num_query_per_req=7 "
            f"num_speculative_steps=7 mask_id={self.mask}"
        )
        require(marker in text, "Wrong runtime anchor layout")
        match = re.search(
            r"anchor_ok=True masks_ok=True query_positions=(\[[^\]]+\]) "
            r"sample_indices=(\[[^\]]+\]) sample_positions=(\[[^\]]+\])",
            text,
        )
        require(match, "Missing valid Phase 0 query trace")
        q, idx, pos = map(json.loads, match.groups())
        start = len(self.record("target")["prompt_ids"])
        require(
            q == list(range(start, start + 7)) and idx == list(range(7)) and pos == [n + 1 for n in q],
            "Anchor or sample offset mismatch",
        )
        self.log(match.group())
        self.compare("dspark")

    def step4_attention(self):
        self.hybrid_log = self.generate("hybrid")
        match = re.search(r"Hybrid registration (\{[^\n]*?\})", self.hybrid_log)
        require(match, "No hybrid registration log")
        names = json.loads(match[1])
        mtp, ds = set(names["mtp"]), set(names["dspark"])
        require(len(mtp) == 1 and ds and not mtp & ds, "Attention layer name collision")

        def indices(group):
            return sorted(int(re.search(r"layers\.(\d+)\.", name)[1]) for name in group)

        require(
            indices(mtp) == [self.depth] and indices(ds) == list(range(self.depth + 1, self.depth + 1 + len(ds))),
            "Incorrect MTP/DSpark layer indices",
        )
        self.layers = mtp | ds
        self.log(match.group())

    def step5_hybrid(self):
        match = re.search(
            r"MTP1\+DSpark6 active\. target width=(\d+) aux_count=(\d+) candidates=\(1, 7\)", self.hybrid_log
        )
        require(match and int(match[1]) == self.width and int(match[2]) > 0, "Hybrid forward not observed")
        self.rows = self.record("hybrid").get("rows", [])
        require(len(self.rows) >= 2, "Need at least two draft rounds")
        self.log(f"{match.group()}, rounds={len(self.rows)}")

    def step6_kv(self):
        match = re.search(r"Hybrid KV independent_slots=True groups=(\{[^\n]*?\})", self.hybrid_log)
        require(match and set(json.loads(match[1])) == self.layers, "Incomplete dual KV binding")
        self.log(match.group())
        require(all(row["slots_ok"] for row in self.rows), "Invalid slot mapping or MTP slots overwritten")
        self.log("Checked live MTP and DSpark slots on each draft round")

    def step7_markov(self):
        for row in self.rows:
            chain = row["hybrid7"]
            require(
                len(chain) == 7 and chain[0] == row["mtp1"] and row["markov_inputs"] == chain[:6],
                f"Wrong Markov input at {row['anchor_pos']}",
            )
            require(
                row["mtp_anchor"] == row["anchor"] and row["mtp_anchor_pos"] == row["anchor_pos"],
                "Drafters used different anchors",
            )
            require(
                row["sample_positions"] == list(range(row["anchor_pos"] + 1, row["anchor_pos"] + 8)),
                "Incorrect draft positions",
            )
        self.log(f"{len(self.rows)} rounds: first=MTP, six Markov inputs match preceding tokens")

    def step8_fixed_anchor(self):
        self.compare("hybrid")
        ref = self.record("target")
        metrics = score(ref["prompt_ids"], ref["generated"], self.rows)
        (self.out / "paired_metrics.json").write_text(json.dumps(metrics, indent=2))
        self.log(json.dumps(metrics, indent=2))

    def run(self):
        steps = [
            self.step1_mtp_config,
            self.step2_mhc_width,
            self.step3_anchor,
            self.step4_attention,
            self.step5_hybrid,
            self.step6_kv,
            self.step7_markov,
            self.step8_fixed_anchor,
        ]
        (self.out / "args.json").write_text(json.dumps(vars(self.args), default=str, indent=2))
        failed = False
        for fn in steps:
            name = fn.__name__
            self.logfile = self.out / f"{name}.log"
            self.log(f"===== {name} =====")
            if failed:
                self.status[name] = "SKIP"
            else:
                try:
                    fn()
                    self.status[name] = "PASS"
                except Exception:  # noqa: BLE001 - persist the failure and mark downstream checks skipped
                    self.log(traceback.format_exc())
                    self.status[name] = "FAIL"
                    failed = True
            self.log(f"[{self.status[name]}] {name}")
            (self.out / "summary.json").write_text(json.dumps(self.status, indent=2))
        return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--tp", type=int, default=16)
    parser.add_argument("--memory", type=float, default=0.85)
    parser.add_argument("--extra", default="{}")
    parser.add_argument("--prompt", default="Solve 3x + 7 = 52 step by step and check your answer.")
    parser.add_argument("--out", type=Path, default=Path(datetime.now().strftime("hybrid_%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    if args.tokens < 16 or not 0 < args.memory < 1 or args.tp < 1:
        parser.error("Expected tokens >= 16, positive TP and 0 < memory < 1")
    sys.exit(Run(args).run())
