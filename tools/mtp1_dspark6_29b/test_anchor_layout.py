"""CPU execution of the Ascend scalar index logic. No vendor runtime required."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ASCEND = Path(__file__).resolve().parents[2] / "vllm-ascend/vllm_ascend"


def source_function(relative, name, env):
    path = ASCEND / relative
    node = next(n for n in ast.parse(path.read_text()).body if getattr(n, "name", "") == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    return env[name]


class Scalar(int):
    def to(self, dtype):
        return self


class Ptr:
    def __init__(self, data, offset=0):
        self.data, self.offset = data, offset

    def __add__(self, offset):
        return Ptr(self.data, self.offset + offset)

    def __sub__(self, offset):
        return self + (-offset)


def load(p):
    assert 0 <= p.offset < len(p.data)
    return Scalar(p.data[p.offset])


def store(p, v):
    assert 0 <= p.offset < len(p.data)
    p.data[p.offset] = int(v)


@pytest.mark.parametrize("anchor", [True, False])
@pytest.mark.parametrize("rejected", [None, *range(8)])
def test_ascend_layout(anchor, rejected):
    update = source_function(
        "patch/platform/patch_speculative_config.py",
        "_update_dspark",
        {"_orig_update_dspark": lambda cfg, dst: dst.update(dspark_bonus_anchor=True)},
    )
    hf = {}
    update(dict(aux_hidden_state_layer_ids=[1, 10, 19, 28, 37], mask_token_id=139, sample_from_anchor=anchor), hf)
    assert hf["sample_from_anchor"] is anchor and hf["dspark_bonus_anchor"] is not anchor
    tl = SimpleNamespace(
        load=load, store=store, minimum=min, constexpr=int, int32=int, int64=int, num_programs=lambda axis: 2
    )
    kernel = source_function(
        "worker/v2/spec_decode/dflash/speculator.py", "_prepare_dflash_inputs_kernel_ascend", {"tl": tl}
    )
    q = 7 if anchor else 8
    outs = [Ptr([-99] * n) for n in (2 * q, 2 * q, 4, 3, 3 * q, 16, 16, 21, 21, 21)]
    n = 0 if rejected is None else 8 - rejected
    inputs = [
        Ptr(x)
        for x in (
            list(range(12, 20)) + list(range(30, 38)),
            [0, 8, 16],
            [1, 0],
            [501, 502],
            [601, 602],
            [n, n],
            [rejected or 0] * 2,
            list(range(16)),
        )
    ]
    for r in range(2):
        tl.program_id = lambda axis, rank=r: rank if axis == 0 else 0
        kernel(*outs, *inputs, 8, 139, 8, q, 7, 3, 3 * q, 64, anchor, -1, 128)
        start = [20, 38][r] - (rejected or 0)
        qr = slice(q * r, q * (r + 1))
        sr = slice(7 * r, 7 * (r + 1))
        assert outs[0].data[qr] == [(502 if n else 602) - r] + [139] * (q - 1)
        assert outs[1].data[qr] == list(range(start, start + q))
        assert outs[3].data[r] == start + q
        assert outs[4].data[qr] == list(range(64 * r + start, 64 * r + start + q))
        assert outs[7].data[sr] == list(range(q * r + int(not anchor), q * (r + 1)))
        assert outs[8].data[sr] == list(range(start + 1, start + 8))
        assert outs[9].data[sr] == [1 - r] * 7
    assert outs[2].data == [0, q, 2 * q, 2 * q]
    assert outs[9].data[14:] == [-1] * 7


@pytest.mark.parametrize(
    "kind,arch",
    [
        ("xing4_0", "Xing4_0ForCausalLM"),
        ("custom", "Xing4_0ForCausalLM"),
        ("deepseek_v4", "DeepseekV4ForCausalLM"),
    ],
)
def test_repeat_mtp_config(kind, arch):
    class Config(SimpleNamespace):
        def update(self, values):
            vars(self).update(values)

    override = source_function(
        "patch/platform/patch_speculative_config.py", "hf_config_override", {"PretrainedConfig": Config}
    )
    cfg = Config(model_type=kind, architectures=[arch], num_nextn_predict_layers=1, hc_mult=4)
    for _ in range(2):
        cfg = override(cfg)
        assert cfg.model_type == "deepseek_mtp"
        if kind == "deepseek_v4":
            assert cfg.architectures == ["DeepSeekV4MTPModel"]
        else:
            assert cfg.architectures == ["DeepSeekMTPModel"] and cfg.n_predict == 1


@pytest.mark.parametrize(
    "flags,expected",
    [
        ({"dspark_bonus_anchor": False}, True),
        ({"dspark_bonus_anchor": True}, False),
        ({"sample_from_anchor": True, "dspark_bonus_anchor": True}, None),
        ({"sample_from_anchor": False, "dspark_bonus_anchor": False}, None),
        ({"sample_from_anchor": "false"}, None),
        ({}, False),
    ],
)
def test_legacy_layout_flags(flags, expected):
    update = source_function(
        "patch/platform/patch_speculative_config.py",
        "_update_dspark",
        {"_orig_update_dspark": lambda cfg, dst: dst.update(dspark_bonus_anchor=True)},
    )
    cfg = dict(aux_hidden_state_layer_ids=[19, 28, 37], mask_token_id=139, **flags)
    if expected is None:
        with pytest.raises(ValueError):
            update(cfg, {})
    else:
        result = {}
        update(cfg, result)
        assert result["sample_from_anchor"] is expected
        assert result["dspark_bonus_anchor"] is not expected
