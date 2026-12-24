#!/usr/bin/env python3
"""比较两个工作区中的 vllm 和 vllm-ascend，分别输出差异文件清单。"""

import argparse
import json
import os
import stat
from collections import Counter
from itertools import zip_longest
from pathlib import Path

REPOS = ("vllm", "vllm-ascend")


def scan(folder, args):
    files = {}

    def visit(directory):
        for p in directory.iterdir():
            if p.name == ".git" and not args.include_git:
                continue
            if args.skip_cache and (
                p.name == "__pycache__" or p.suffix in (".pyc", ".pyo")
            ):
                continue
            mode = p.lstat().st_mode
            if stat.S_ISDIR(mode):
                visit(p)
            elif stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                files[p.relative_to(folder).as_posix()] = (p, stat.S_ISLNK(mode))
            else:
                raise ValueError(f"不支持的特殊文件 {p}")

    visit(folder)
    return files


def differs(left, right, ignore_eol):
    a, link_a = left
    b, link_b = right
    if link_a != link_b:
        return True
    if link_a:
        return os.readlink(a) != os.readlink(b)
    if not ignore_eol and a.stat().st_size != b.stat().st_size:
        return True
    with a.open("rb") as x, b.open("rb") as y:
        if ignore_eol:
            # 只对无 NUL 的文本按行忽略 CRLF / LF 差异。
            if b"\0" not in x.peek(8192) and b"\0" not in y.peek(8192):
                return any(
                    i is None
                    or j is None
                    or i.replace(b"\r\n", b"\n") != j.replace(b"\r\n", b"\n")
                    for i, j in zip_longest(x, y)
                )
        while True:
            chunk = x.read(1024 * 1024)
            if chunk != y.read(1024 * 1024):
                return True
            if not chunk:
                return False


def compare(repo, args):
    old = scan(args.base / repo, args)
    new = scan(args.target / repo, args)
    rows = []
    for name in sorted(old.keys() | new.keys()):
        if name not in old:
            status = "新增"
        elif name not in new:
            status = "删除"
        elif differs(old[name], new[name], args.ignore_eol):
            status = "修改"
        else:
            continue
        path = repo + "/" + name
        if any(c in path for c in "\n\r\t"):
            path = json.dumps(path, ensure_ascii=False)
        rows.append((status, path))
    counts = Counter(s for s, _ in rows)
    summary = (
        f"{repo}  基准 {len(old)}  对比 {len(new)}  修改 {counts['修改']}  "
        f"新增 {counts['新增']}  删除 {counts['删除']}  共 {len(rows)}"
    )
    lines = [
        f"# {summary}",
        f"# 基准 {args.base}",
        f"# 对比 {args.target}",
        "# 类型\t文件路径",
    ]
    lines.extend(f"{status}\t{path}" for status, path in rows)
    return summary, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base", type=Path, nargs="?", default=Path("/tmp/inference-dspark_repo")
    )
    parser.add_argument("target", type=Path, nargs="?", default=Path("/vllm-workspace"))
    parser.add_argument("-o", "--output-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--skip-cache", action="store_true", help="排除 __pycache__、.pyc、.pyo"
    )
    parser.add_argument("--include-git", action="store_true", help="包含 .git 元数据")
    parser.add_argument(
        "--ignore-eol", action="store_true", help="忽略文本 CRLF 与 LF 的差异"
    )
    args = parser.parse_args()
    args.base, args.target = args.base.resolve(), args.target.resolve()
    out = args.output_dir.resolve()
    for root in (args.base, args.target):
        for repo in REPOS:
            folder = (root / repo).resolve()
            if not folder.is_dir():
                parser.error(f"找不到目录 {folder}")
            if folder == out or folder in out.parents:
                parser.error("输出目录应位于被比较的两个子目录之外")
    results = {repo: compare(repo, args) for repo in REPOS}
    out.mkdir(parents=True, exist_ok=True)
    for repo, (summary, report) in results.items():
        dest = out / f"{repo}_diff.txt"
        if dest.is_symlink():
            parser.error(f"拒绝覆盖符号链接 {dest}")
        dest.write_text(report, encoding="utf-8", errors="backslashreplace")
        print(summary, "->", dest)


if __name__ == "__main__":
    main()
