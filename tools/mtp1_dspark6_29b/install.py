"""Check the in-tree hybrid implementation without modifying installed packages."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASCEND = ROOT / "vllm-ascend/vllm_ascend/worker/v2/spec_decode"
SOURCE = ASCEND / "mtp1_dspark6.py"


def check_api(vllm, ascend):
    gpu = vllm / "v1/worker/gpu/spec_decode"
    for path, markers in [
        (
            gpu / "dspark/speculator.py",
            [
                "self._sample_sequential(num_reqs, head_hidden)",
                "self.model.markov_bias",
                "self.model.map_draft_to_target",
                "self.sample_indices",
            ],
        ),
        (
            gpu / "autoregressive/speculator.py",
            ["self.num_speculative_steps == 1", "prepare_prefill_inputs("],
        ),
        (ascend / "mtp/speculator.py", ["class AscendMTPSpeculator"]),
        (ascend / "dspark/speculator.py", ["class AscendDSparkSpeculator"]),
        (ascend / "autoregressive/speculator.py", ["class AscendAutoRegressiveSpeculator"]),
    ]:
        text = path.read_text()
        for marker in markers:
            if marker not in text:
                raise SystemExit(f"V2 API mismatch in {path}: missing {marker}")
    expected = params(SOURCE, "AscendMTP1DSpark6")
    for kind, cls in [
        ("dspark", "AscendDSparkSpeculator"),
        ("autoregressive", "AscendAutoRegressiveSpeculator"),
    ]:
        file = ascend / kind / "speculator.py"
        if params(file, cls) != expected:
            raise SystemExit(f"Incompatible propose() signature: {file}")
    cfg = (vllm / "config/speculative.py").read_text().lower()
    if "xing4" not in cfg:
        print(
            "NOTE: no Xing4 literal in SpeculativeConfig. An external plugin may be needed. "
            "Verify standalone MTP1 before hybrid."
        )


def params(path, cls):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "propose":
                    return [a.arg for a in fn.args.args]
    raise SystemExit(f"Missing {cls}.propose in {path}")


if __name__ == "__main__":
    check_api(ROOT / "vllm/vllm", ASCEND)
    if "return AscendMTP1DSpark6(" not in (ASCEND / "__init__.py").read_text():
        raise SystemExit("Missing hybrid factory registration")
    print("Hybrid V2 source checks passed")
