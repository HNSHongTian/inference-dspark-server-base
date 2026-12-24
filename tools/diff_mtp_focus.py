"""Export only the diffs relevant to the Xing4 MTP1 + DSpark6 port."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

v = "vllm/vllm/"
a = "vllm-ascend/vllm_ascend/"
groups = {
    "直接改动（运行时）": [
        v + "model_executor/models/qwen3_dspark.py",
        v + "v1/worker/gpu/spec_decode/speculator.py",
        a + "patch/platform/patch_speculative_config.py",
        a + "worker/v2/model_runner.py",
        a + "worker/v2/spec_decode/__init__.py",
        a + "worker/v2/spec_decode/dspark/speculator.py",
        a + "worker/v2/spec_decode/mtp/speculator.py",
        a + "worker/v2/spec_decode/mtp1_dspark6.py",
    ],
    "直接改动（测试）": [
        "vllm-ascend/tests/ut/patch/platform/" + f
        for f in ("test_patch_speculative_config_dspark.py", "test_xing4_mtp.py")
    ],
    "兼容性检查": [
        v + "model_executor/models/xing4_0.py",
        v + "v1/worker/gpu/model_runner.py",
        v + "v1/worker/gpu/spec_decode/dspark/speculator.py",
    ]
    + [
        a + f
        for f in (
            "patch/platform/__init__.py",
            "patch/worker/__init__.py",
            "patch/worker/patch_xing4_0.py",
            "worker/v2/attn_utils.py",
            "worker/v2/input_batch.py",
            "worker/v2/model_states/default.py",
            "worker/v2/states.py",
            "ascend_config.py",
            "attention/mla_v1.py",
            "attention/attention_v1.py",
            "attention/attention_mask.py",
            "attention/utils.py",
            "platform.py",
        )
    ],
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", type=Path)
parser.add_argument("target", type=Path)
parser.add_argument("-o", type=Path, default=Path("mtp_focus.md"))
args = parser.parse_args()
for root in (args.base, args.target):
    for folder in (v, a):
        if not (root / folder).is_dir():
            parser.error(f"Missing directory: {root / folder}")
report = ["# Xing4 MTP1 + DSpark6\n", f"基准 `{args.base}` → 对比 `{args.target}`\n"]
with TemporaryDirectory() as tmp:
    for title, paths in groups.items():
        report.append(f"\n## {title}（{len(paths)}）\n")
        for name in paths:
            old, new = args.base / name, args.target / name
            if not old.exists() and not new.exists():
                report.append(f"- 两边均缺失 `{name}`\n")
                continue
            sides = []
            for label, p in [("base", old), ("target", new)]:
                if p.is_file():
                    data = p.read_bytes().replace(b"\r\n", b"\n")
                    (Path(tmp) / label).write_bytes(data)
                    sides.append(label)
                elif p.exists():
                    raise ValueError(str(p))
                else:
                    sides.append("/dev/null")
            r = subprocess.run(
                [
                    "git",
                    "diff",
                    "--no-index",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "-U4",
                    "--",
                    *sides,
                ],
                cwd=tmp,
                stdout=subprocess.PIPE,
            )
            if r.returncode not in (0, 1):
                raise SystemExit(r.returncode)
            if not r.returncode:
                report.append(f"- 相同（忽略 CRLF） `{name}`\n")
                continue
            state = (
                "新增" if not old.exists() else "删除" if not new.exists() else "修改"
            )
            report.append(
                f"\n### {state} `{name}`\n\n````diff\n"
                + r.stdout.decode(errors="replace")
                + "````\n"
            )
with args.o.open("x", encoding="utf-8") as out:
    out.write("".join(report))
print(args.o)
