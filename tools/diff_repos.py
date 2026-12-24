#!/usr/bin/env python3
"""Read-only vLLM worktree comparison. Python 3.9+, standard library only."""

import argparse
import base64
import difflib
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

ROOTS = ("vllm", "vllm-ascend")
CHUNK = 1024 * 1024


def selected(name, args):
    parts = name.split("/")
    return (args.include_git or ".git" not in parts) and not (
        args.skip_cache and ("__pycache__" in parts or name.endswith((".pyc", ".pyo")))
    )


def scan(root, args):
    entries = {}

    def walk(path, name):
        if not selected(name, args):
            return
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            for child in path.iterdir():
                walk(child, name + "/" + child.name)
        elif stat.S_ISLNK(mode):
            entries[name] = "link"
        elif stat.S_ISREG(mode):
            entries[name] = "file"
        else:
            raise ValueError(f"特殊文件无法安全读取，请检查 {path}")

    for folder in ROOTS:
        path = root / folder
        if not path.is_dir():
            raise ValueError(f"未找到仓库目录 {path}，请指定两个仓库的共同父目录")
        walk(path.resolve(), folder)
    return entries


def opened(root, name, kind):
    if not kind:
        return io.BytesIO()
    path = root / name
    if kind == "link":
        return io.BytesIO(os.fsencode(os.readlink(path)))
    return path.open("rb")


def revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def fingerprint(stream):
    h = hashlib.sha256()
    size = 0
    binary = False
    while buf := stream.read(CHUNK):
        binary |= b"\0" in buf
        h.update(buf)
        size += len(buf)
    return size, h.hexdigest(), binary


def code(value):
    s = json.dumps(str(value), ensure_ascii=False)[1:-1].replace("`", "\\u0060")
    return "`" + s + "`"


def eol_info(text):
    crlf = text.count("\r\n")
    return (
        f"LF={text.count(chr(10)) - crlf}, CRLF={crlf}, CR={text.count(chr(13)) - crlf}"
    )


def normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def text_delta(name, old, new, a, b, args):
    x, y = normalize(a), normalize(b)
    if args.ignore_eol and old == new and x == y:
        return None
    result = []
    if not args.ignore_eol and (a != x or b != y):
        result.append(f"换行统计（基准 → 容器） {eol_info(a)} → {eol_info(b)}\n\n")
    if x == y:
        if a != b:
            # Capture exact changed line endings even when their totals agree.
            def endings(t):
                return re.findall(r"\r\n|\r|\n", t)

            ranges = []
            for i, (left, right) in enumerate(zip(endings(a), endings(b)), 1):
                if left == right:
                    continue
                label = repr(left) + " → " + repr(right)
                if ranges and ranges[-1][1] == i - 1 and ranges[-1][2] == label:
                    ranges[-1][1] = i
                else:
                    ranges.append([i, i, label])
            result.append("仅换行符变化。\n\n")
            for start, end, label in ranges:
                result.append(f"- L{start}–L{end}  {code(label)}\n")
        else:
            result.append("空文件或仅文件类型发生变化。\n")
        return "".join(result)
    left = "a/" + name if old else "/dev/null"
    right = "b/" + name if new else "/dev/null"
    lines = difflib.unified_diff(
        x.splitlines(True), y.splitlines(True), left, right, n=args.context
    )
    patch = "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in lines
    )
    fence = "`" * (1 + max([2] + [len(m[0]) for m in re.finditer(r"`{3,}", patch)]))
    result.append(f"{fence}diff\n{patch}{fence}\n")
    return "".join(result)


def binary_delta(out, readers, stats, args):
    out.write("二进制或非 UTF-8 文件。\n\n")
    for label, info in zip(("基准", "容器"), stats):
        if info:
            out.write(f"- {label}  {info[0]:,} 字节，SHA-256 {code(info[1])}\n")
    if all(stats):
        with readers[0]() as a, readers[1]() as b:
            offset = 0
            while True:
                x, y = a.read(CHUNK), b.read(CHUNK)
                if x != y or not x:
                    break
                offset += len(x)
            if x != y:
                i = next(
                    (j for j, pair in enumerate(zip(x, y)) if pair[0] != pair[1]),
                    min(len(x), len(y)),
                )
                out.write(
                    f"- 首个不同字节偏移 {offset + i}，后续最多 16 字节（十六进制） "
                    f"{code(x[i : i + 16].hex() or 'EOF')} → {code(y[i : i + 16].hex() or 'EOF')}\n"
                )
    if args.full_binary:
        for label, reader, info in zip(("基准", "容器"), readers, stats):
            if info:
                out.write(f"\n{label}完整内容（Base64）\n\n```text\n")
                with reader() as stream:
                    while buf := stream.read(57 * 1024):
                        out.write(base64.encodebytes(buf).decode("ascii"))
                out.write("```\n")


def compare(args):
    root = args.root.resolve()
    dest = args.output.absolute()
    if dest.is_symlink():
        raise ValueError("输出路径不能为符号链接")
    with ExitStack() as stack:
        base = args.baseline.resolve()
        original = scan(base, args)
        descr = f"{base} ({revision(base)})"
        for tree in (root, base):
            for folder in ROOTS:
                if (tree / folder).resolve() in dest.resolve().parents:
                    raise ValueError("请将 diff.md 输出到两个被比较的目录之外")
        current = scan(root, args)
        paths = sorted(set(original) | set(current))
        counts = {r: Counter() for r in ROOTS}
        summary = []
        dest.parent.mkdir(parents=True, exist_ok=True)
        body = stack.enter_context(
            tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=dest.parent)
        )
        for index, name in enumerate(paths, 1):
            if index % 500 == 0 or index == len(paths):
                print(
                    f"\rComparing {index}/{len(paths)}",
                    file=sys.stderr,
                    end="",
                    flush=True,
                )
            old, new = original.get(name), current.get(name)
            c = counts[name.split("/")[0]]
            readers = [lambda: opened(base, name, old), lambda: opened(root, name, new)]
            stats = []
            for reader, kind in zip(readers, (old, new)):
                with reader() as f:
                    stats.append(fingerprint(f) if kind else None)
            if old == new and stats[0] == stats[1]:
                c["相同"] += 1
                continue
            state = (
                "新增"
                if not old
                else "删除"
                if not new
                else "类型变化"
                if old != new
                else "修改"
            )
            delta = None
            if not any(info and info[2] for info in stats):
                try:
                    with readers[0]() as a, readers[1]() as b:
                        delta = text_delta(
                            name, old, new, a.read().decode(), b.read().decode(), args
                        )
                    if delta is None:
                        c["忽略换行"] += 1
                        continue
                except UnicodeDecodeError:
                    pass
            c[state] += 1
            num = len(summary) + 1
            summary.append(f"- [{num}. {state}](#file-{num}) {code(name)}\n")
            body.write(
                f'\n<a id="file-{num}"></a>\n\n### {num}. {state} {code(name)}\n\n'
            )
            if "link" in (old, new):
                body.write(
                    f"类型 {old or '无'} → {new or '无'}，符号链接按目标路径比较。\n\n"
                )
            if delta is None:
                binary_delta(body, readers, stats, args)
            else:
                body.write(delta)
        print(file=sys.stderr)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=dest.parent, delete=False
        ) as report:
            tmp = Path(report.name)
            stack.callback(tmp.unlink, missing_ok=True)
            report.write(
                f"# vLLM 与 vLLM-Ascend 文件差异\n\n基准 {code(descr)}\n\n容器 {code(root)}\n\n"
            )
            report.write(
                "方向为基准 → 容器。减号表示基准内容，加号表示容器内容。按相对路径和文件内容比较，不比较权限、时间戳和空目录。\n\n"
            )
            report.write(
                f"包含 Git 元数据 {args.include_git}，跳过 Python 缓存 {args.skip_cache}，忽略换行格式 {args.ignore_eol}。\n\n"
            )
            report.write(
                "| 仓库 | 基准文件 | 容器文件 | 新增 | 删除 | 修改 | 类型变化 | 相同 | 忽略换行 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            )
            for folder, c in counts.items():
                sizes = [
                    sum(n.startswith(folder + "/") for n in files)
                    for files in (original, current)
                ]
                nums = sizes + [
                    c[k]
                    for k in ("新增", "删除", "修改", "类型变化", "相同", "忽略换行")
                ]
                report.write(f"| {folder} | " + " | ".join(map(str, nums)) + " |\n")
            report.write(f"\n## 差异文件清单（{len(summary)}）\n\n")
            report.writelines(summary or ["无差异。\n"])
            body.seek(0)
            while buf := body.read(CHUNK):
                report.write(buf)
        os.replace(tmp, dest)
        print(f"{len(summary)} differences -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="基准目录，包含 vllm 和 vllm-ascend"
    )
    parser.add_argument("root", type=Path, help="待对比目录，包含 vllm 和 vllm-ascend")
    parser.add_argument("--output", "-o", type=Path, default=Path("diff.md"))
    parser.add_argument("--context", type=int, default=3)
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--ignore-eol", action="store_true")
    parser.add_argument(
        "--include-git",
        action="store_true",
        help="Include .git metadata (can be large)",
    )
    parser.add_argument(
        "--full-binary",
        action="store_true",
        help="Include complete binary files as Base64",
    )
    args = parser.parse_args()
    if args.context < 0:
        parser.error("context must be >= 0")
    try:
        compare(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
