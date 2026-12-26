"""Single-node native B7 diagnostic. Each repeat starts fresh engine processes."""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from bench_native_dspark import NativeWorker, dump, read, rows, snapshot, stats


class EPWorker(NativeWorker):
    def layout_info(self):
        from vllm.distributed.parallel_state import get_dp_group, get_tp_group

        pc = self.model_runner.vllm_config.parallel_config
        info = self.native_info()
        info.update(
            dp=get_dp_group().world_size,
            dp_rank=get_dp_group().rank_in_group,
            tp=get_tp_group().world_size,
            tp_rank=get_tp_group().rank_in_group,
            ep_enabled=pc.enable_expert_parallel,
        )
        for layer in self.model_runner.get_model().modules():
            cfg = getattr(layer, "moe_config", None)
            if hasattr(cfg, "use_ep") and hasattr(cfg, "ep_size"):
                info.update(use_ep=bool(cfg.use_ep), ep=int(cfg.ep_size))
                break
        return info


def validate(workers, cfg, rank):
    tp, dp = cfg["tp"], cfg["dp"]
    if sorted(w["tp_rank"] for w in workers) != list(range(tp)):
        raise RuntimeError("Incomplete TP ranks")
    for w in workers:
        if (w["tp"], w["dp"], w["dp_rank"], w["ep_enabled"]) != (tp, dp, rank, cfg["ep"]) or (
            w["speculator"] != "AscendDSparkSpeculator"
            or w["verifier"] != "RejectionSampler"
            or w["queries"] != 7
            or not w["anchor"]
            or not Path(w["file"]).resolve().is_relative_to(Path.cwd() / "vllm-ascend")
        ):
            raise RuntimeError(f"Unexpected worker {w}")
        if cfg["ep"] and (not w.get("use_ep") or w.get("ep") != tp * dp):
            raise RuntimeError(f"Cannot verify MoE EP layout: {w}")
        if not cfg["ep"] and w.get("use_ep"):
            raise RuntimeError(f"Unexpected active EP: {w}")


def plan(n, dp, rank, mirror):
    if mirror:
        return [(i, rank != 0) for i in range(n)]
    return [(i % n, i >= n) for i in range(rank, ((n + dp - 1) // dp) * dp, dp)]


def worker(folder, rank):
    import vllm
    from vllm import LLM, SamplingParams

    if not Path(vllm.__file__).resolve().is_relative_to(Path.cwd() / "vllm"):
        raise RuntimeError(f"Unexpected vLLM source {vllm.__file__}")
    cfg = read(folder / "config.json")
    engine = LLM(
        model=cfg["model"],
        trust_remote_code=True,
        tensor_parallel_size=cfg["tp"],
        enable_expert_parallel=cfg["ep"],
        max_num_seqs=1,
        max_model_len=cfg["max_len"],
        max_num_batched_tokens=cfg["batched_tokens"],
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        async_scheduling=False,
        gpu_memory_utilization=cfg["memory"],
        seed=cfg["seed"],
        disable_log_stats=False,
        additional_config=cfg["extra"],
        speculative_config={
            "method": "dspark",
            "model": cfg["draft"],
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
            "rejection_sample_method": "standard",
        },
        worker_extension_cls="bench_ep.EPWorker",
    )
    workers = engine.collective_rpc("layout_info")
    dump(folder / f"workers_{rank}.json", workers)
    validate(workers, cfg, rank)
    params = SamplingParams(temperature=0, max_tokens=cfg["tokens"], ignore_eos=not cfg["respect_eos"])
    jobs = plan(cfg["n"], cfg["dp"], rank, cfg["mirror"])
    for step, (i, copy) in enumerate(jobs):
        ids = read(folder.parent / f"input_{i}.json")["ids"]
        before = snapshot(engine)
        response = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        counts = [b - a for a, b in zip(before, snapshot(engine))]
        tokens = list(response.outputs[0].token_ids)
        if (
            not tokens
            or list(response.prompt_token_ids) != ids
            or (not cfg["respect_eos"] and len(tokens) != cfg["tokens"])
        ):
            raise RuntimeError(f"Generation length/input mismatch at {i}")
        if any(counts) or len(tokens) > 1:
            stats(counts)
        dump(folder / f"r{rank}_s{step}.json", {"index": i, "copy": copy, "counts": counts, "output": tokens, "rank": rank})
    dump(folder / f"done_{rank}.json", True)
    while not (folder / "release").exists():
        time.sleep(0.25)


def compare(ref, items):
    result = []
    for x in items:
        y = ref[x["index"]]
        a, b = x["output"], y["output"]
        diff = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)) if a != b else None)
        if diff is not None or x["counts"] != y["counts"]:
            result.append(
                {"index": x["index"], "rank": x["rank"], "first_diff": diff, "counts_changed": x["counts"] != y["counts"]}
            )
    return result


def summarize(folder, cfg, ref):
    data = [read(p) for p in folder.glob("r*_s*.json")]
    main = sorted((r for r in data if not r["copy"]), key=lambda r: r["index"])
    if [r["index"] for r in main] != list(range(cfg["n"])):
        raise RuntimeError("Missing or duplicated input")
    expected = len(plan(cfg["n"], cfg["dp"], 0, cfg["mirror"])) * cfg["dp"]
    if len(data) != expected:
        raise RuntimeError("Missing DP results")
    total = list(map(sum, zip(*(x["counts"] for x in main))))
    report = dict(prompts=len(main), copies=expected - len(main), **stats(total))
    report["copy_diff"] = compare(main, [r for r in data if r["copy"]])
    if ref is not None:
        report["vs_first"] = compare(ref, main)
    dump(folder / "summary.json", report)
    return main, report


def launch(folder, cfg, timeout):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        os.environ,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_DP_MASTER_IP="127.0.0.1",
        VLLM_DP_MASTER_PORT=str(port),
        VLLM_DP_SIZE=str(cfg["dp"]),
        PYTHONUNBUFFERED="1",
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    root = Path.cwd()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "vllm"), str(root / "vllm-ascend"), str(Path(__file__).resolve().parent), env.get("PYTHONPATH", "")]
    )
    processes = []
    started = time.monotonic()
    expected = len(plan(cfg["n"], cfg["dp"], 0, cfg["mirror"])) * cfg["dp"]
    last = -1
    try:
        for rank in range(cfg["dp"]):
            with (folder / f"rank_{rank}.log").open("w") as log:
                e = dict(env, VLLM_DP_RANK=str(rank), VLLM_DP_RANK_LOCAL=str(rank))
                processes.append(
                    subprocess.Popen(
                        [sys.executable, str(Path(__file__).resolve()), "--worker", str(folder), str(rank)],
                        env=e,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
        while True:
            done = len(list(folder.glob("r*_s*.json")))
            if done != last:
                print(folder.name, f"{done}/{expected} ({100 * done / expected:.1f}%) including copies", flush=True)
                last = done
            if len(list(folder.glob("done_*.json"))) == cfg["dp"]:
                (folder / "release").touch()
            for i, p in enumerate(processes):
                if p.poll() not in (None, 0):
                    raise RuntimeError(f"Worker failed, see {folder}/rank_{i}.log")
            if all(p.returncode == 0 for p in processes):
                break
            if time.monotonic() - started > timeout:
                raise TimeoutError(f"Run exceeded {timeout}s. See {folder}")
            time.sleep(1)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for p in processes:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, sig)
                    except ProcessLookupError:
                        pass
            if any(p.poll() is None for p in processes):
                time.sleep(2)
        for p in processes:
            p.wait()


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), int(sys.argv[3]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--dp", type=int, default=16)
    p.add_argument("--no-ep", action="store_true")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--mirror", action="store_true", help="Run the same prompts on all DP replicas, score rank 0 once")
    p.add_argument("--timeout", type=int, default=7200)
    opt, rest = p.parse_known_args()
    if min(opt.dp, opt.tp, opt.repeat, opt.timeout) < 1 or (opt.no_ep and opt.dp != 1):
        p.error("Use positive values and DP=1 for the non-EP control")
    size = opt.dp * opt.tp
    if not opt.no_ep and size < 2:
        p.error("EP requires at least two devices")
    devices = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if devices and len(devices.split(",")) != size:
        p.error("Visible device count must equal TP x DP")
    helper = Path(__file__).with_name("bench_native_dspark.py")
    args = argparse.ArgumentParser(add_help=False)
    args.add_argument("--out", type=Path, required=True)
    root = args.parse_known_args(rest)[0].out.resolve()
    subprocess.run([sys.executable, str(helper), *rest, "--tp", str(opt.tp), "--prepare-only"], check=True)
    cfg = read(root / "config.json")
    n = read(root / "manifest.json")["selected"]
    if not n:
        raise SystemExit("No eligible inputs")
    experts = read(Path(cfg["model"]) / "config.json").get("n_routed_experts")
    if not opt.no_ep and experts and experts % size:
        p.error("Expert count must be divisible by EP size")
    cfg.update(n=n, ep=not opt.no_ep, dp=opt.dp, mirror=opt.mirror)
    dump(root / "layout.json", cfg)
    for i, r in enumerate(rows(root / "input_0.jsonl")):
        dump(root / f"input_{i}.json", r)
    if "--prepare-only" in rest:
        return
    ref = None
    summaries = []
    for j in range(opt.repeat):
        folder = root / f"trial_{j + 1}"
        folder.mkdir()
        dump(folder / "config.json", cfg)
        launch(folder, cfg, opt.timeout)
        data, report = summarize(folder, cfg, ref)
        if ref is None:
            ref = data
        summaries.append(report)
        dump(root / "summary.json", summaries)
        print(
            folder,
            "AL",
            report["AL"],
            "copy differences",
            len(report["copy_diff"]),
            "differences vs first",
            len(report.get("vs_first", [])),
            flush=True,
        )


if __name__ == "__main__":
    main()
