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


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class OutputMismatch(RuntimeError):
    """Greedy token mismatch after prompt, shape and layout checks passed."""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def diagnostic_excerpt(text):
    """Keep early worker failures even if shutdown generates many secondary errors."""
    lines = re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines()
    if not lines:
        return "日志为空，请检查进程退出码和系统日志。"
    pattern = re.compile(
        r"\b(?:[\w.]*Error|[\w.]*Exception|SystemExit|KeyboardInterrupt):|"
        r"\b(?:EI\d{4}|ERR\d{5}|E[0-9A-Z][0-9]{4})\b|out of memory|"
        r"segmentation fault|fatal python error|undefined symbol|killed by signal|SIG(?:KILL|ABRT|SEGV|BUS)",
        re.I,
    )
    wrapper = re.compile(
        r"Engine core initialization failed|ERR99999|worker initialization failed|"
        r"Worker failed to start|BrokenPipeError|EOFError|ConnectionResetError",
        re.I,
    )
    hits = []
    for i, line in enumerate(lines):
        if pattern.search(line) and not wrapper.search(line) and not line.lstrip().startswith(("raise ", "except ")):
            if not hits or i > hits[-1] + 12:
                hits.append(i)
                if len(hits) == 3:
                    break
    if not hits:
        hits = [next((i for i, line in enumerate(lines) if "Traceback (" in line or "ERROR" in line), len(lines) - 1)]
    keep = set(range(max(0, len(lines) - 10), len(lines)))
    for i in hits:
        keep.update(range(max(0, i - 32), min(len(lines), i + 12)))
    result = ["候选异常上下文及日志末尾（原始行号）"]
    last = -1
    for i in sorted(keep):
        if i > last + 1:
            result.append("...")
        result.append(f"{i + 1}: {lines[i]}")
        last = i
    return "\n".join(result)


class Run:
    def __init__(self, args):
        self.args = args
        self.k = getattr(args, "spec_tokens", 7)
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
            filter(None, [str(ROOT / "vllm"), str(ROOT / "vllm-ascend"), str(HERE), os.getenv("PYTHONPATH")])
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
        if result.returncode:
            excerpt = diagnostic_excerpt(text)
            file.with_suffix(".diagnostic.txt").write_text(excerpt, encoding="utf-8")
            raise RuntimeError(f"{name} exited {result.returncode}, see {file}\n{excerpt}")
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
            "--spec-tokens",
            str(self.k),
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
            if x != y:
                raise OutputMismatch(f"{mode} output index {i}: target={x}, actual={y}")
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
        self.generate("mtp")
        workers = self.record("mtp").get("mtp_workers", [])
        require(self.hc == 4 and self.width == 3584, f"Unexpected target hc_mult={self.hc} width={self.width}")
        ranks = [w["rank"] for w in workers]
        require(sorted(ranks) == list(range(self.args.tp)), f"Expected {self.args.tp} MTP workers, got {ranks}")
        expected = {
            "speculator": "AscendMTPSpeculator",
            "model_type": "deepseek_mtp",
            "architecture": "DeepSeekMTPModel",
            "n_predict": 1,
            "hc_mult": self.hc,
            "input_width": self.width,
        }
        for worker in workers:
            for key, value in expected.items():
                require(worker.get(key) == value, f"MTP expected {key}={value}, observed {worker}")
        self.log(f"MTP verified on {len(workers)} workers: {expected}")
        self.compare("mtp")

    def step3_anchor(self):
        draft = json.loads((Path(self.args.draft) / "config.json").read_text())
        self.mask = draft["mask_token_id"]
        workers = self.draft_workers("dspark", "AscendDSparkSpeculator")
        start = len(self.record("target")["prompt_ids"])
        # Use the effective native layout, including checkpoint adapter defaults.
        from_anchor = workers[0]["sample_from_anchor"]
        if draft.get("sample_from_anchor") is not None:
            require(from_anchor == draft["sample_from_anchor"], "Native layout differs from checkpoint")
        if draft.get("dspark_bonus_anchor") is not None:
            require(from_anchor != draft["dspark_bonus_anchor"], "Native bonus flag differs from checkpoint")
        offset = int(not from_anchor)
        q = self.k + offset
        expected = {
            "bonus_anchor": not from_anchor,
            "sample_from_anchor": from_anchor,
            "queries": q,
            "steps": self.k,
            "mask_id": self.mask,
        }
        phase0 = {
            "anchor_ok": True,
            "masks_ok": True,
            "query_positions": list(range(start, start + q)),
            "sample_indices": list(range(offset, q)),
            "sample_positions": list(range(start + 1, start + 1 + self.k)),
        }
        for worker in workers:
            for key, value in expected.items():
                require(worker.get(key) == value, f"Expected {key}={value}, observed {worker}")
            require(worker.get("phase0"), f"Missing first real query snapshot: {worker}")
            require(worker["phase0"] == phase0, f"Expected {phase0}, observed {worker}")
        self.native_layout = dict(expected, phase0=phase0)
        self.log(f"Anchor verified on {len(workers)} workers: {workers[0]}")
        self.compare("dspark")

    def draft_workers(self, mode, cls):
        self.generate(mode)
        workers = self.record(mode).get("draft_workers", [])
        ranks = sorted(w["rank"] for w in workers)
        require(ranks == list(range(self.args.tp)), f"Expected {self.args.tp} {mode} workers, got {ranks}")
        for worker in workers:
            require(worker["speculator"] == cls, f"Expected {cls}, observed {worker}")
        return workers

    def step4_attention(self):
        self.hybrid_workers = self.draft_workers("hybrid", "AscendMTP1DSpark6")

        def indices(group):
            return sorted(int(re.search(r"layers\.(\d+)\.", name)[1]) for name in group)

        first = self.hybrid_workers[0]
        mtp, ds = set(first["mtp"]), set(first["dspark"])
        require(len(mtp) == 1 and ds and not mtp & ds, "Attention layer name collision")
        require(
            indices(mtp) == [self.depth] and indices(ds) == list(range(self.depth + 1, self.depth + 1 + len(ds))),
            "Incorrect MTP/DSpark layer indices",
        )
        for w in self.hybrid_workers:
            require(set(w["mtp"]) == mtp and set(w["dspark"]) == ds, f"Layer mismatch: {w}")
        self.layers = mtp | ds
        self.log(f"Hybrid registration MTP={sorted(mtp)} DSpark={sorted(ds)}")

    def step5_hybrid(self):
        for w in self.hybrid_workers:
            for key, value in self.native_layout.items():
                require(w.get(key) == value, f"Hybrid rank {w['rank']} differs from native DSpark at {key}: {w}")
            fwd = w.get("forward")
            require(
                fwd and fwd["target_width"] == self.width and fwd["aux_count"] > 0 and fwd["candidates"] == [1, self.k],
                f"Missing or invalid hybrid forward: {w}",
            )
        self.rows = self.record("hybrid").get("rows", [])
        require(len(self.rows) >= 2, "Need at least two draft rounds")
        self.log(f"Hybrid forward {self.hybrid_workers[0]['forward']}, rounds={len(self.rows)}")

    def step6_kv(self):
        for w in self.hybrid_workers:
            require(set(w.get("groups") or {}) == self.layers, f"Incomplete dual KV binding: {w}")
        self.log(f"Validated independent slots and KV groups: {self.hybrid_workers[0]['groups']}")
        require(all(row["slots_ok"] for row in self.rows), "Invalid slot mapping or MTP slots overwritten")
        self.log("Checked live MTP and DSpark slots on each draft round")

    def step7_markov(self):
        for row in self.rows:
            chain = row[f"hybrid{self.k}"]
            require(
                len(chain) == self.k and chain[0] == row["mtp1"] and row["markov_inputs"] == chain[:-1],
                f"Wrong Markov input at {row['anchor_pos']}",
            )
            require(
                row["mtp_anchor"] == row["anchor"] and row["mtp_anchor_pos"] == row["anchor_pos"],
                "Drafters used different anchors",
            )
            require(
                row["sample_positions"] == list(range(row["anchor_pos"] + 1, row["anchor_pos"] + 1 + self.k)),
                "Incorrect draft positions",
            )
        self.log(f"{len(self.rows)} rounds: first=MTP, {self.k - 1} Markov inputs match preceding tokens")

    def step8_fixed_anchor(self):
        ref = self.record("target")
        generated = ref["generated"]
        partial = False
        try:
            self.compare("hybrid")
        except OutputMismatch as exc:
            cut = int(re.search(r"output index (\d+)", str(exc)).group(1))
            generated = generated[:cut]
            partial = True
            self.log(f"Hybrid diverges at token {cut}; scoring the aligned prefix only")
        from probe import score

        metrics = score(ref["prompt_ids"], generated, self.rows, self.k, partial=partial)
        if partial:
            metrics["aligned_tokens"] = len(generated)
        (self.out / "paired_metrics.json").write_text(json.dumps(metrics, indent=2))
        self.log(json.dumps(metrics, indent=2))
        if partial:
            raise OutputMismatch(f"Hybrid output differs at index {len(generated)}. Prefix metrics only.")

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
                except OutputMismatch as exc:
                    self.status[name] = "FAIL"
                    self.log(str(exc))
                    failed = not (name == "step3_anchor" and getattr(self.args, "continue_after_dspark_diff", False))
                    if not failed:
                        self.log("Continuing hybrid diagnostics. DSpark equality failed and exit status stays nonzero.")
                except Exception:  # noqa: BLE001 - persist the failure and mark downstream checks skipped
                    self.log(traceback.format_exc())
                    self.status[name] = "FAIL"
                    failed = True
            self.log(f"[{self.status[name]}] {name}")
            (self.out / "summary.json").write_text(json.dumps(self.status, indent=2))
        return int("FAIL" in self.status.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--continue-after-dspark-diff",
        action="store_true",
        help="Run hybrid diagnostics after a Step 3 token mismatch. Still exits nonzero.",
    )
    parser.add_argument("--diagnose-log", type=Path, help="分析已有日志，不加载模型")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--tp", type=int, default=16)
    parser.add_argument("--memory", type=float, default=0.85)
    parser.add_argument("--extra", default="{}")
    parser.add_argument("--spec-tokens", type=int, default=7)
    parser.add_argument("--prompt", default="Solve 3x + 7 = 52 step by step and check your answer.")
    parser.add_argument("--out", type=Path, default=Path(datetime.now().strftime("hybrid_%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    if args.diagnose_log:
        print(diagnostic_excerpt(args.diagnose_log.read_text(errors="replace")))
        sys.exit(0)
    if not args.model or not args.draft:
        parser.error("--model and --draft are required for inference")
    if args.spec_tokens < 1 or args.tokens <= args.spec_tokens:
        parser.error("Require 1 <= spec-tokens < tokens")
    if args.tokens < 16 or not 0 < args.memory < 1 or args.tp < 1:
        parser.error("Expected tokens >= 16, positive TP and 0 < memory < 1")
    sys.exit(Run(args).run())
