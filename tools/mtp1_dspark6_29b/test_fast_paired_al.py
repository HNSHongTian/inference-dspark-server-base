import json
import sys

import fast_paired_al as bench
import pytest


def test_fast(tmp_path, monkeypatch):
    root = tmp_path
    bench.dump(root / "config.json", {"tokens": 8})
    bench.dump(root / "manifest.json", [{"name": "long", "selected": 2}])
    (root / "input_0.jsonl").write_text('{"ids":[1,2]}\n' * 2)
    generated = list(range(8))
    target = root / "target_0.jsonl"
    target.write_text(json.dumps({"index": 0, "output": generated}) + "\n")
    trace = {
        "anchor_pos": 2,
        "anchor": 0,
        "mtp_anchor": 0,
        "mtp_anchor_pos": 2,
        "slots_ok": True,
        "dspark7": [9] * 7,
        "hybrid7": list(range(1, 8)),
        "sample_positions": list(range(3, 10)),
        "mtp1": 1,
        "markov_inputs": list(range(1, 7)),
    }
    calls = []

    def fake(engine, cfg, key, ids):
        calls.append(key)
        return generated, bench.paired(ids, generated, [trace])

    monkeypatch.setattr(bench, "sample", fake)
    monkeypatch.setattr(bench, "engine_for", lambda cfg: object())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["fast", str(root), "--limit", "1"])
    bench.main()
    monkeypatch.setattr(sys, "argv", ["fast", str(root)])
    bench.main()
    path = root / "fast_al_t8_n0/summary.json"
    r = bench.read(path)[0]
    assert r["status"] == "UNVERIFIED" and r["delta_AL"] == 7 and r["anchors"] == 2
    target.write_text(target.read_text() + json.dumps({"index": 1, "output": [99] * 8}) + "\n")
    with pytest.raises(SystemExit):
        bench.main()
    r = bench.read(path)[0]
    assert r["mismatch"] == 1 and r["scored"] == 1
    assert calls == ["0_0", "0_1"]


def test_direct_length_and_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace

    bench.dump(tmp_path / "config.json", {"block_size": 7, "sample_from_anchor": True})
    src = tmp_path / "prompts.jsonl"
    src.write_text('{"prompt":"abcdef"}\n{"prompt":"abcde"}\n{"prompt":"a"}\n')
    tok = SimpleNamespace(encode=lambda s, add_special_tokens: [1] * len(s))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tok)),
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    calls = []

    def fake(engine, cfg, key, ids):
        calls.append(len(ids))
        return list(range(8)), {
            "anchors": 1,
            "same_first": 1,
            "rescued": 0,
            "regressed": 0,
            "both_right": 1,
            "both_wrong": 0,
            "hist": [[1] * 7] * 2,
        }

    monkeypatch.setattr(bench, "sample", fake)
    monkeypatch.setattr(bench, "engine_for", lambda cfg: object())
    argv = [
        "fast",
        "--model",
        str(tmp_path),
        "--draft",
        str(tmp_path),
        "--data",
        str(src),
        "--tokens",
        "8",
        "--limit",
        "1",
        "--out",
    ]
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", argv + [str(out), "--max-len", "20"])
    bench.main()
    bench.main()
    assert calls == [5]
    assert bench.read(out / "manifest.json")[0]["skipped_long"] == 1
    src.write_text('{"prompt":"abcdef"}\n')
    other = tmp_path / "other"
    monkeypatch.setattr(sys, "argv", argv + [str(other), "--max-len", "20"])
    monkeypatch.setattr(bench, "engine_for", lambda cfg: pytest.fail("unexpected engine"))
    bench.main()
    assert bench.read(other / "fast_al_t8_n1/summary.json")[0]["status"] == "SKIPPED"
