"""The benchmark must refuse checkpoints that load "successfully" and then generate garbage.

Measured on the GB10 (transformers 5.5.4, sm_121): only plain BF16 and compressed-tensors
`nvfp4-pack-quantized` produce coherent output through the HF path. int4 pack-quantized, block-FP8
and NVIDIA ModelOpt all report a successful load and emit garbage, so the guard refuses them BEFORE
loading. It keys on the (method, format) pair because `compressed-tensors` covers both a working
and a broken format.
"""
import json

import pytest

from helpers.model_info import checkpoint_quant_fingerprint, precision_compatible


def ckpt(tmp_path, qcfg, nested=False):
    d = tmp_path / "ckpt"
    d.mkdir()
    cfg = {"text_config": {"quantization_config": qcfg}} if nested else {"quantization_config": qcfg}
    if qcfg is None:
        cfg = {"architectures": ["LlamaForCausalLM"]}
    (d / "config.json").write_text(json.dumps(cfg))
    return str(d)


@pytest.mark.parametrize("qcfg", [
    {"quant_method": "compressed-tensors", "format": "pack-quantized"},   # int4: garbage
    {"quant_method": "fp8"},                                              # block-FP8: garbage
    {"quant_method": "modelopt"},                                         # ModelOpt: garbage
    {"quant_method": "modelopt_mixed"},
])
def test_refuses_formats_that_load_then_generate_garbage(tmp_path, qcfg):
    ok, why = precision_compatible(ckpt(tmp_path, qcfg), "BF16")
    assert not ok and "garbage" in why


def test_nvfp4_compressed_tensors_runs_only_at_fp4(tmp_path):
    path = ckpt(tmp_path, {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"})
    assert precision_compatible(path, "NVFP4") == (True, "")
    ok, why = precision_compatible(path, "BF16")
    assert not ok and "NVFP4" in why


def test_plain_checkpoint_allows_on_the_fly_quantization(tmp_path):
    path = ckpt(tmp_path, None)
    for p in ("BF16", "FP32", "INT8", "FP4"):
        assert precision_compatible(path, p)[0], p


def test_quant_config_nested_under_text_config_is_found(tmp_path):
    # multimodal checkpoints put it under text_config; missing it would fail OPEN
    path = ckpt(tmp_path, {"quant_method": "modelopt"}, nested=True)
    assert checkpoint_quant_fingerprint(path) == ("modelopt", None)
    assert not precision_compatible(path, "BF16")[0]


def test_unreadable_config_does_not_crash(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "config.json").write_text("{not json")
    assert checkpoint_quant_fingerprint(str(d)) == (None, None)
