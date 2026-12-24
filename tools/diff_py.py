#!/usr/bin/env python3
"""比较两个目录中的全部 .py 文件，生成路径清单和统一差异。仅依赖 Python 3 标准库。"""

import argparse
import difflib
import json
import os
import stat
import sys
import tempfile
import tokenize
from collections import Counter
from io import BytesIO
from pathlib import Path


def scan(root, only_vllm):
    files = {}

    def visit(folder):
        for path in folder.iterdir():
            if path.name == ".git":
                continue
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                visit(path)
            elif path.name.endswith(".py"):
                if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
                    raise ValueError(f"不支持的特殊文件 {path}")
                files[path.relative_to(root).as_posix()] = path

    for folder in ["vllm", "vllm-ascend"] if only_vllm else ["."]:
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f"目录不存在 {directory}")
        visit(directory)
    return files


def read(path, ignore_eol):
    if path is None:
        return "不存在", b""
    if path.is_symlink():
        return "符号链接", os.fsencode(os.readlink(path))
    raw = path.read_bytes()
    return "文件", raw.replace(b"\r\n", b"\n") if ignore_eol else raw


def decode(raw):
    try:
        encoding, _ = tokenize.detect_encoding(BytesIO(raw).readline)
        # Preserve a leading UTF-8 BOM in the comparison.
        return raw.decode("utf-8" if encoding == "utf-8-sig" else encoding)
    except (SyntaxError, LookupError, UnicodeError, ValueError):
        return raw.decode("utf-8", errors="backslashreplace")


def lines(text):
    parts = text.split("\n")
    return [s + "\n" for s in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def write_detail(out, name, status, old, new, context):
    out.write(f"\n{'=' * 72}\n{status}\t{name}\n")
    if old[0] != new[0]:
        out.write(f"类型：{old[0]} -> {new[0]}\n")
    before, after = decode(old[1]), decode(new[1])
    if before == after:
        if old[1] != new[1]:
            out.write("解码后相同，以下按原始字节转义比较。\n")
            before, after = (
                x[1].decode("ascii", errors="backslashreplace") for x in (old, new)
            )
        else:
            out.write("内容为空或仅类型变化。\n")
            return
    left = "/dev/null" if old[0] == "不存在" else "a/" + name
    right = "/dev/null" if new[0] == "不存在" else "b/" + name
    for line in difflib.unified_diff(
        lines(before), lines(after), left, right, n=context
    ):
        # Make a carriage return visible in a terminal or editor.
        out.write(line.replace("\r", r"\r"))
        if not line.endswith("\n"):
            out.write("\n\\ No newline at end of file\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="基准目录")
    parser.add_argument("target", type=Path, help="待比较目录")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="报告目录，默认当前目录",
    )
    parser.add_argument(
        "--ignore-eol", action="store_true", help="忽略 CRLF 和 LF 的差异"
    )
    parser.add_argument(
        "--vllm-only",
        action="store_true",
        help="只扫描两个目录下的 vllm 和 vllm-ascend",
    )
    parser.add_argument(
        "-U", "--context", type=int, default=3, help="上下文行数，默认 3"
    )
    args = parser.parse_args()
    if args.context < 0:
        parser.error("上下文行数不能小于 0")
    base, target = args.base.resolve(), args.target.resolve()
    a, b = scan(base, args.vllm_only), scan(target, args.vllm_only)
    names = sorted(a.keys() | b.keys())
    dest = args.output_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    outputs = ["diff-path.txt", "diff-details.txt"]
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        tmp = Path(temp)
        with (
            (tmp / outputs[0]).open("w", encoding="utf-8") as paths,
            (tmp / outputs[1]).open("w", encoding="utf-8") as details,
        ):
            details.write(
                f"基准 (-)：{base}\n对比 (+)：{target}\n忽略 CRLF/LF：{args.ignore_eol}\n"
            )
            for i, name in enumerate(names, 1):
                if i % 500 == 0 or i == len(names):
                    print(
                        f"\r扫描 {i}/{len(names)}", end="", file=sys.stderr, flush=True
                    )
                old, new = (
                    read(a.get(name), args.ignore_eol),
                    read(b.get(name), args.ignore_eol),
                )
                if old == new:
                    continue
                status = (
                    "新增" if name not in a else "删除" if name not in b else "修改"
                )
                counts[status] += 1
                if any(ch in name for ch in "\r\n\t") or not name.isprintable():
                    name = json.dumps(name, ensure_ascii=True)
                paths.write(f"{status}\t{name}\n")
                write_detail(details, name, status, old, new, args.context)
            summary = f"基准 {len(a)}，对比 {len(b)}，新增 {counts['新增']}，修改 {counts['修改']}，删除 {counts['删除']}，共 {sum(counts.values())} 个差异文件"
            details.write(f"\n{summary}\n")
        for filename in outputs:
            os.replace(tmp / filename, dest / filename)
    print(file=sys.stderr)
    print(summary)
    for filename in outputs:
        print(dest / filename)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"比较失败：{error}")
