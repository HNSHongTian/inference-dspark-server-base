# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig
from vllm.v1.worker.gpu.spec_decode.speculator import _draft_input_hidden_size

from vllm_ascend.patch.platform.patch_speculative_config import hf_config_override


def input_width(target, draft, method="mtp"):
    model = SimpleNamespace(hf_config=draft, get_hidden_size=lambda: draft.hidden_size)
    return _draft_input_hidden_size(
        SimpleNamespace(
            model_config=SimpleNamespace(hf_config=target),
            speculative_config=SimpleNamespace(method=method, draft_model_config=model),
        )
    )


@pytest.mark.parametrize("model_type", ["xing4_0", "deepseek_v3"])
def test_xing4_mtp(model_type):
    target = PretrainedConfig(
        architectures=["Xing4_0ForCausalLM"],
        num_nextn_predict_layers=1,
        hidden_size=3584,
        hc_mult=4,
    )
    target.model_type = model_type
    draft = hf_config_override(deepcopy(target))
    assert draft.model_type == "deepseek_mtp"
    assert draft.architectures == ["DeepSeekMTPModel"]
    assert draft.n_predict == 1
    assert input_width(target, draft) == 3584
    assert target.hc_mult == draft.hc_mult == 4
    assert input_width(target, draft, "dspark") == 14336


def test_v4_mtp_retains_uncontracted_width():
    target = PretrainedConfig(architectures=["DeepseekV4ForCausalLM"], hidden_size=3584, hc_mult=4)
    target.model_type = "deepseek_v4"
    draft = hf_config_override(deepcopy(target))
    assert draft.architectures == ["DeepSeekV4MTPModel"]
    assert input_width(target, draft) == 14336
