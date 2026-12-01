# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Export of a model quantized by a custom quantization backend that an external package registers.

A toy backend fake-quantizes the MLP weights, and its package registers the format of those weights
and an export handler that packs them. The exporters that ``hf_ptq.py`` and ``llm_qat/export.py``
call then export the model with no change to them, the built-in packing refuses the backend's
weights, and the other exporters ignore the format.
"""

import json
from fnmatch import fnmatch
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytest.importorskip("transformers")
from _test_utils.torch.transformers_models import get_tiny_gpt_oss, get_tiny_llama, get_tiny_mixtral
from safetensors.torch import load_file

import modelopt.torch.quantization as mtq
from modelopt.torch.export import (
    capture_quantized_weight_export_state,
    export_hf_checkpoint,
    export_hf_vllm_fq_checkpoint,
    unified_export_hf,
)
from modelopt.torch.export.layerwise_export import LAYERWISE_EXPORTER_ATTR
from modelopt.torch.export.quant_format import (
    QUANTIZATION_FP8,
    QUANTIZATION_FP8_PB_WO,
    QUANTIZATION_INT4_AWQ,
    QUANTIZATION_INT8_WO,
    QUANTIZATION_MXFP8,
    QUANTIZATION_NONE,
    QUANTIZATION_NVFP4,
    QUANTIZATION_Q8_0,
    QUANTIZATION_W4A16_NVFP4,
)
from modelopt.torch.export.quant_utils import get_quant_config, get_quantization_format
from modelopt.torch.export.registry import ExportFormat, ExportFormatRegistry, ExportModuleRegistry
from modelopt.torch.export.unified_export_hf import _export_transformers_checkpoint
from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import (
    TensorQuantizer,
    register_quant_backend,
    unregister_quant_backend,
)
from modelopt.torch.quantization.qtensor import NVFP4QTensor

BACKEND = "toy_backend"
MLP_LINEARS = [
    f"model.layers.{i}.mlp.{proj}"
    for i in range(2)
    for proj in ("gate_proj", "up_proj", "down_proj")
]
TOY_CFG = {"num_bits": BACKEND, "backend": BACKEND, "axis": None}
NVFP4_BLOCK_SIZE = 16
NVFP4_FORMAT = ExportFormat(
    quantization_format=QUANTIZATION_W4A16_NVFP4, block_size=NVFP4_BLOCK_SIZE
)
# Formats for the toy backend's weights, with their block size and the quant_algo and group_size
# that their layers then take.
FORMATS = {
    QUANTIZATION_W4A16_NVFP4: (NVFP4_BLOCK_SIZE, "W4A16_NVFP4", NVFP4_BLOCK_SIZE),
    QUANTIZATION_INT4_AWQ: (128, "W4A16_AWQ", 128),
    QUANTIZATION_INT8_WO: (0, "W8A16", None),
    QUANTIZATION_FP8: (0, "FP8", None),
    QUANTIZATION_FP8_PB_WO: (128, "FP8_PB_WO", 128),
}


def _quantizer_cfg(config: dict, quantizer_name: str) -> dict:
    """Return the attributes of a quantizer of a built-in quantization config."""
    return next(
        entry["cfg"] for entry in config["quant_cfg"] if entry["quantizer_name"] == quantizer_name
    )


FP8_CFG = _quantizer_cfg(mtq.FP8_DEFAULT_CFG, "*weight_quantizer")


def _toy_fake_quant(inputs: torch.Tensor, quantizer) -> torch.Tensor:
    """The toy backend's fake quantization: round to a multiple of 1/64."""
    return torch.round(inputs * 64) / 64


def _quantize(
    model: nn.Module,
    quantizer_name: str = "*mlp*weight_quantizer",
    extra_cfg: tuple = (),
    algorithm: str | dict | None = None,
    cfg: dict | None = None,
) -> nn.Module:
    """Quantize the weights that ``quantizer_name`` matches, with the toy backend by default."""
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": quantizer_name, "cfg": cfg or TOY_CFG},
        *extra_cfg,
    ]

    def forward_loop(model):
        model(torch.randint(model.config.vocab_size, (2, 8)))

    return mtq.quantize(
        model, {"quant_cfg": quant_cfg, "algorithm": algorithm}, forward_loop if algorithm else None
    )


def _has_toy_weights(module: nn.Module) -> bool:
    quantizer = getattr(module, "weight_quantizer", None)
    return quantizer is not None and quantizer.is_enabled and quantizer.backend == BACKEND


def _has_fused_experts(module: nn.Module) -> bool:
    return hasattr(module, "gate_up_proj_weight_quantizers")


def _excluded(name: str, quantization: dict) -> bool:
    return any(fnmatch(name, pattern) for pattern in quantization["exclude_modules"])


def _register_format(quantization_format: str, block_size: int) -> None:
    """Register the format of the toy backend's weights."""
    ExportFormatRegistry.register(
        BACKEND, ExportFormat(quantization_format=quantization_format, block_size=block_size)
    )


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    """Drop the handlers and the format that a test registers."""
    monkeypatch.setattr(ExportModuleRegistry, "_entries", list(ExportModuleRegistry._entries))
    yield
    ExportFormatRegistry.unregister(BACKEND)


@pytest.fixture
def toy_backend():
    register_quant_backend(BACKEND, _toy_fake_quant)
    yield
    unregister_quant_backend(BACKEND)


def _register_toy_packer(
    quantization_format: str, block_size: int, predicate=_has_toy_weights
) -> dict:
    """Pack the toy backend's linears as NVFP4 tensors; returns the tensors by module name."""
    packed = {}
    _register_format(quantization_format, block_size)

    @ExportModuleRegistry.register(predicate=predicate, prepend=True)
    def _export_toy_linear(name, module, ctx):
        out_features, in_features = module.weight.shape
        tensors = {
            "weight": torch.randint(256, (out_features, in_features // 2), dtype=torch.uint8),
            "weight_scale": torch.rand(out_features, in_features // NVFP4_BLOCK_SIZE).to(
                torch.float8_e4m3fn
            ),
            "weight_scale_2": torch.tensor(0.5),
        }
        module.weight = nn.Parameter(tensors["weight"], requires_grad=False)
        module.register_buffer("weight_scale", tensors["weight_scale"])
        module.register_buffer("weight_scale_2", tensors["weight_scale_2"])
        packed[name] = tensors

    return packed


@pytest.mark.parametrize("quantization_format", sorted(FORMATS))
def test_exports_in_the_registered_format_with_its_handler(
    toy_backend, quantization_format, tmp_path
):
    block_size, quant_algo, group_size = FORMATS[quantization_format]
    packed = _register_toy_packer(quantization_format, block_size)
    # As examples/llm_qat/export.py calls it; export_hf_checkpoint is in the tests below.
    with ExportFormatRegistry.use_formats():
        state_dict, hf_quant_config = _export_transformers_checkpoint(_quantize(get_tiny_llama()))

    assert sorted(packed) == sorted(MLP_LINEARS)
    for name, tensors in packed.items():
        for key, tensor in tensors.items():
            exported = state_dict[f"{name}.{key}"]
            assert exported.dtype == tensor.dtype and torch.equal(exported.float(), tensor.float())
    quantization = hf_quant_config["quantization"]
    assert quantization["quant_algo"] == quant_algo
    assert quantization.get("group_size") == group_size
    assert not [name for name in MLP_LINEARS if _excluded(name, quantization)]
    # The rest of the model is exported unquantized, as usual.
    assert _excluded("model.layers.0.self_attn.q_proj", quantization)
    assert state_dict["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16


def _nvfp4_fake_quant(inputs: torch.Tensor, quantizer) -> torch.Tensor:
    """Weight-only NVFP4 fake quantization, in blocks of NVFP4_BLOCK_SIZE weights."""
    qtensor, scale, scale_2 = NVFP4QTensor.quantize(inputs, NVFP4_BLOCK_SIZE)
    return qtensor.dequantize(scale=scale, double_scale=scale_2, block_sizes={-1: NVFP4_BLOCK_SIZE})


def test_the_exported_weights_decode_to_the_backend_weights_by_the_config(tmp_path):
    register_quant_backend(BACKEND, _nvfp4_fake_quant)
    try:
        model = _quantize(get_tiny_llama())
        expected = {
            name: (module.weight.detach().clone(), module.weight_quantizer(module.weight).detach())
            for name, module in model.named_modules()
            if _has_toy_weights(module)
        }
        ExportFormatRegistry.register(BACKEND, NVFP4_FORMAT)

        @ExportModuleRegistry.register(predicate=_has_toy_weights, prepend=True)
        def _export_nvfp4_linear(name, module, ctx):
            qtensor, scale, scale_2 = NVFP4QTensor.quantize(
                module.weight.detach(), NVFP4_BLOCK_SIZE
            )
            module.weight = nn.Parameter(qtensor._quantized_data, requires_grad=False)
            module.register_buffer("weight_scale", scale)
            module.register_buffer("weight_scale_2", scale_2)

        export_hf_checkpoint(model, export_dir=tmp_path)
    finally:
        unregister_quant_backend(BACKEND)

    state_dict = load_file(tmp_path / "model.safetensors")
    quantization = json.loads((tmp_path / "hf_quant_config.json").read_text())["quantization"]
    assert quantization["quant_algo"] == "W4A16_NVFP4"
    assert sorted(expected) == sorted(MLP_LINEARS)
    for name, (weight, fake_quantized) in expected.items():
        assert not torch.equal(fake_quantized, weight)
        decoded = NVFP4QTensor(weight.shape, weight.dtype, state_dict[f"{name}.weight"]).dequantize(
            scale=state_dict[f"{name}.weight_scale"],
            double_scale=state_dict[f"{name}.weight_scale_2"],
            block_sizes={-1: quantization["group_size"]},
        )
        assert torch.equal(decoded, fake_quantized)


@pytest.mark.parametrize(
    ("quantization_format", "quant_algo"),
    [(QUANTIZATION_NVFP4, "NVFP4"), (QUANTIZATION_W4A16_NVFP4, "W4A16_NVFP4")],
)
def test_the_registered_format_holds_whatever_the_input_quantizer(
    toy_backend, quantization_format, quant_algo
):
    nvfp4_input = _quantizer_cfg(mtq.NVFP4_DEFAULT_CFG, "*input_quantizer")
    model = _quantize(
        get_tiny_llama(),
        extra_cfg=({"quantizer_name": "*mlp*input_quantizer", "cfg": nvfp4_input},),
        algorithm="max",
    )
    _register_format(quantization_format, NVFP4_BLOCK_SIZE)

    with ExportFormatRegistry.use_formats():
        quantization = get_quant_config(model)["quantization"]
    assert quantization["quant_algo"] == quant_algo
    assert not [name for name in MLP_LINEARS if _excluded(name, quantization)]


@pytest.mark.parametrize("quantization_format", [QUANTIZATION_W4A16_NVFP4, QUANTIZATION_FP8_PB_WO])
def test_fused_experts_take_the_registered_format(toy_backend, quantization_format):
    model = _quantize(get_tiny_mixtral(), "*experts*weight_quantizer*")
    experts = [name for name, module in model.named_modules() if name.endswith(".mlp.experts")]
    assert experts
    assert all(_has_fused_experts(model.get_submodule(name)) for name in experts)
    block_size, quant_algo, group_size = FORMATS[quantization_format]
    _register_format(quantization_format, block_size)

    with ExportFormatRegistry.use_formats():
        quantization = get_quant_config(model)["quantization"]
    assert quantization["quant_algo"] == quant_algo
    assert quantization["group_size"] == group_size
    assert not [name for name in experts if _excluded(name, quantization)]


def test_a_disabled_weight_takes_no_format(toy_backend):
    model = _quantize(get_tiny_llama())
    for layer in model.model.layers:
        layer.mlp.down_proj.weight_quantizer.disable()
    _register_format(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)

    with ExportFormatRegistry.use_formats():
        down_proj = model.model.layers[0].mlp.down_proj
        assert ExportFormatRegistry.format_of(down_proj.weight_quantizer) is None
        quantization = get_quant_config(model)["quantization"]
    assert quantization["quant_algo"] == "W4A16_NVFP4"
    assert {name for name in MLP_LINEARS if _excluded(name, quantization)} == {
        f"model.layers.{i}.mlp.down_proj" for i in range(2)
    }


def test_a_format_function_decides_for_each_quantizer_of_its_backend(toy_backend):
    # The down projections take other arguments of the backend, whose weights have no format;
    # the q projections are FP8, as format detection gives without a format.
    down_proj_cfg = {**TOY_CFG, "backend_extra_args": {"packable": False}}
    model = _quantize(
        get_tiny_llama(),
        extra_cfg=(
            {"quantizer_name": "*down_proj*weight_quantizer", "cfg": down_proj_cfg},
            {"quantizer_name": "*q_proj*weight_quantizer", "cfg": FP8_CFG},
        ),
    )
    _register_format(QUANTIZATION_INT8_WO, 0)
    with pytest.warns(UserWarning, match=f"Overwriting the export format of backend '{BACKEND}'"):
        ExportFormatRegistry.register(
            BACKEND,
            lambda quantizer: (
                NVFP4_FORMAT if (quantizer.backend_extra_args or {}).get("packable", True) else None
            ),
        )
    layer = model.model.layers[0]

    with ExportFormatRegistry.use_formats():
        assert get_quantization_format(layer.mlp.up_proj) == QUANTIZATION_W4A16_NVFP4
        assert get_quantization_format(layer.self_attn.q_proj) == QUANTIZATION_FP8
        # Without the hint for the exporters that do not use the formats.
        with pytest.raises(NotImplementedError, match=rf"num_bits: {BACKEND}$"):
            get_quantization_format(layer.mlp.down_proj)


def test_a_format_function_must_return_an_export_format(toy_backend):
    model = _quantize(get_tiny_llama())
    ExportFormatRegistry.register(BACKEND, lambda quantizer: QUANTIZATION_W4A16_NVFP4)

    with (
        ExportFormatRegistry.use_formats(),
        pytest.raises(TypeError, match=f"backend '{BACKEND}' returned 'w4a16_nvfp4'"),
    ):
        get_quantization_format(model.model.layers[0].mlp.down_proj)


def _with_conv() -> nn.Module:
    """A tiny Llama with a convolution, a module type that no export handler matches."""
    model = get_tiny_llama()
    model.model.layers[0].mlp.conv = nn.Conv1d(8, 8, 1)
    return model


def _gpt_oss() -> nn.Module:
    return get_tiny_gpt_oss(num_hidden_layers=1)


@pytest.mark.parametrize(
    ("get_model", "quantizer_name"),
    [
        (get_tiny_llama, "*mlp*weight_quantizer"),
        (get_tiny_llama, "*embed_tokens*weight_quantizer"),
        (get_tiny_mixtral, "*experts*weight_quantizer*"),
        # Two weights, each with its own quantizer; down_proj's stays disabled.
        (_gpt_oss, "*experts.gate_up_proj_weight_quantizer"),
        (_with_conv, "*mlp.conv*weight_quantizer"),
    ],
    ids=["linears", "embedding", "fused_experts", "two_weight_experts", "no_handler"],
)
def test_a_weight_with_a_format_needs_a_handler_from_outside_modelopt(
    toy_backend, get_model, quantizer_name, tmp_path
):
    model = _quantize(get_model(), quantizer_name)
    # A format, but no handler that packs the weights: ModelOpt's own handlers match them, or none.
    _register_format(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)

    with pytest.raises(NotImplementedError, match="built-in export cannot pack"):
        export_hf_checkpoint(model, export_dir=tmp_path)


def test_the_export_refuses_before_it_packs_anything(toy_backend, tmp_path):
    model = _quantize(_with_conv())
    packed = _register_toy_packer(
        QUANTIZATION_W4A16_NVFP4,
        NVFP4_BLOCK_SIZE,
        predicate=lambda module: isinstance(module, nn.Linear) and _has_toy_weights(module),
    )

    with pytest.raises(NotImplementedError, match=r"cannot pack model\.layers\.0\.mlp\.conv"):
        export_hf_checkpoint(model, export_dir=tmp_path)
    # Not even the linears before it.
    assert not packed


def test_the_export_checks_the_handler_that_runs(toy_backend, tmp_path):
    model = _quantize(get_tiny_llama())
    _register_format(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)
    checked = set()

    # Matches a module only the first time, as export preprocessing (an AWQ fold) can change the
    # quantizers that a predicate checks between the check before packing and the dispatch.
    def _matches_once(module: nn.Module) -> bool:
        first = _has_toy_weights(module) and id(module) not in checked
        checked.add(id(module))
        return first

    ExportModuleRegistry.register(predicate=_matches_once, prepend=True)(
        lambda name, module, ctx: None
    )

    with pytest.raises(NotImplementedError, match="built-in export cannot pack"):
        export_hf_checkpoint(model, export_dir=tmp_path)


class _OwnQuantLinear(nn.Linear):
    """A linear with a weight quantizer of its own, not one of ModelOpt's quantized modules."""


def test_a_weight_with_a_format_outside_modelopt_modules_needs_a_handler(toy_backend, tmp_path):
    model = _quantize(get_tiny_llama(), "*q_proj*weight_quantizer", cfg=FP8_CFG, algorithm="max")
    mlp = model.model.layers[0].mlp
    linear = _OwnQuantLinear(mlp.down_proj.in_features, mlp.down_proj.out_features, bias=False)
    linear.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**TOY_CFG))
    mlp.down_proj = linear.to(mlp.up_proj.weight.dtype)
    _register_format(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)

    # get_quant_config describes its weight, so the export must not leave it unpacked.
    with pytest.raises(NotImplementedError, match=r"cannot pack model\.layers\.0\.mlp\.down_proj"):
        export_hf_checkpoint(model, export_dir=tmp_path)


@pytest.mark.parametrize(
    "layout", ["two_formats", "built_in_sibling", "disabled_sibling", "first_expert_disabled"]
)
def test_a_module_whose_weights_do_not_all_take_one_format_is_refused(toy_backend, layout):
    if layout == "first_expert_disabled":
        # Fused experts, whose config entry is read from the first expert.
        model = _quantize(get_tiny_mixtral(), "*experts*weight_quantizer*")
        experts = model.model.layers[0].mlp.experts
        experts.gate_up_proj_weight_quantizers[0].disable()
        _register_format(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)
    else:
        # GPT-OSS experts, whose two weights share one config entry: gate_up_proj takes NVFP4, and
        # down_proj another format, a built-in one, or none.
        down_proj_cfg = {
            "two_formats": {**TOY_CFG, "backend_extra_args": {"format": "int8"}},
            "built_in_sibling": FP8_CFG,
        }.get(layout)
        model = _quantize(
            _gpt_oss(),
            "*experts.gate_up_proj_weight_quantizer",
            extra_cfg=(
                ({"quantizer_name": "*experts.down_proj_weight_quantizer", "cfg": down_proj_cfg},)
                if down_proj_cfg
                else ()
            ),
            cfg={**TOY_CFG, "backend_extra_args": {"format": "nvfp4"}},
        )
        experts = model.model.layers[0].mlp.experts
        int8 = ExportFormat(quantization_format=QUANTIZATION_INT8_WO)
        ExportFormatRegistry.register(
            BACKEND,
            lambda quantizer: (
                NVFP4_FORMAT if quantizer.backend_extra_args["format"] == "nvfp4" else int8
            ),
        )
    ExportModuleRegistry.register(predicate=lambda module: module is experts, prepend=True)(
        lambda name, module, ctx: None
    )

    with (
        ExportFormatRegistry.use_formats(),
        pytest.raises(NotImplementedError, match="must be enabled with one format"),
    ):
        _export_transformers_checkpoint(model)


def test_a_sharded_model_with_a_format_is_refused(toy_backend, monkeypatch):
    model = _quantize(get_tiny_llama())
    packed = _register_toy_packer(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)
    # As for an FSDP2-sharded model, without launching one.
    monkeypatch.setattr(unified_export_hf, "is_fsdp2_model", lambda model: True)

    with (
        ExportFormatRegistry.use_formats(),
        pytest.raises(NotImplementedError, match="model that is not sharded"),
    ):
        _export_transformers_checkpoint(model)
    assert not packed


def test_the_in_memory_export_uses_the_formats_while_it_runs(toy_backend, tmp_path):
    model = _quantize(get_tiny_llama())
    quantizer = model.model.layers[0].mlp.down_proj.weight_quantizer
    ExportFormatRegistry.register(BACKEND, NVFP4_FORMAT)
    seen = []

    @ExportModuleRegistry.register(predicate=_has_toy_weights, prepend=True)
    def _export_toy_linear(name, module, ctx):
        seen.append(ExportFormatRegistry.format_of(module.weight_quantizer))
        raise RuntimeError("stop the export")

    assert ExportFormatRegistry.format_of(quantizer) is None
    with pytest.raises(RuntimeError, match="stop the export"):
        export_hf_checkpoint(model, export_dir=tmp_path)
    # The export uses it; then it is out of use again.
    assert seen == [NVFP4_FORMAT]
    assert ExportFormatRegistry.format_of(quantizer) is None


def test_finishing_a_layerwise_export_uses_no_format(tmp_path):
    model = get_tiny_llama()
    # A quantizer of a backend with a format, which tells whether the export uses the formats.
    probe = SimpleNamespace(is_enabled=True, backend=BACKEND)
    _register_format(QUANTIZATION_FP8, 0)
    seen = []

    # Matches the unquantized lm_head, which finalize hands to its handler with the tail.
    @ExportModuleRegistry.register(predicate=lambda module: module is model.lm_head, prepend=True)
    def _export_lm_head(name, module, ctx):
        seen.append(ExportFormatRegistry.format_of(probe))

    layerwise = {"method": "max", "layerwise": {"enable": True, "export_dir": str(tmp_path)}}
    _quantize(model, cfg=FP8_CFG, algorithm=layerwise)
    assert hasattr(model, LAYERWISE_EXPORTER_ATTR)
    export_hf_checkpoint(model, export_dir=tmp_path)
    # Calibration packed the layers without the formats, and so does finalize, which
    # export_hf_checkpoint calls.
    assert seen == [None]


@pytest.mark.parametrize(
    ("backend", "export_format", "error", "message"),
    [
        ("", NVFP4_FORMAT, ValueError, "backend must be a non-empty string"),
        (BACKEND, QUANTIZATION_W4A16_NVFP4, TypeError, "must be an ExportFormat or a function"),
    ],
)
def test_a_backend_takes_an_export_format(backend, export_format, error, message):
    with pytest.raises(error, match=message):
        ExportFormatRegistry.register(backend, export_format)
    assert backend not in ExportFormatRegistry


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"quantization_format": QUANTIZATION_NONE}, "quantization_format must name a format"),
        ({"quantization_format": ""}, "quantization_format must name a format"),
        (
            {"quantization_format": QUANTIZATION_W4A16_NVFP4, "block_size": -1},
            "block_size must be an int >= 0",
        ),
        (
            {"quantization_format": QUANTIZATION_W4A16_NVFP4, "block_size": True},
            "block_size must be an int >= 0",
        ),
        (
            {"quantization_format": QUANTIZATION_W4A16_NVFP4, "block_size": 16.0},
            "block_size must be an int >= 0",
        ),
        (
            {"quantization_format": "w4a16_nvpf4", "block_size": NVFP4_BLOCK_SIZE},
            "not a format that export writes a config for",
        ),
        ({"quantization_format": QUANTIZATION_W4A16_NVFP4}, "block_size must be > 0"),
        ({"quantization_format": QUANTIZATION_FP8, "block_size": 128}, "block_size must be 0"),
        ({"quantization_format": QUANTIZATION_Q8_0, "block_size": 16}, "requires block size 32"),
        ({"quantization_format": QUANTIZATION_MXFP8, "block_size": 16}, "requires block size 32"),
    ],
)
def test_an_export_format_refuses_invalid_fields(fields, error):
    with pytest.raises(ValueError, match=error):
        ExportFormat(**fields)


def _offload(model: nn.Module, monkeypatch) -> None:
    """Offload a layer, so that export_hf_checkpoint streams the export."""
    # accelerate is optional: imported here, so that only this case, which skips without it,
    # needs it.
    pytest.importorskip("accelerate")
    from accelerate import cpu_offload

    cpu_offload(model.model.layers[0], execution_device="cpu")


def _shard(model: nn.Module, monkeypatch) -> None:
    """As for an FSDP2-sharded model, without launching one."""
    monkeypatch.setattr(unified_export_hf, "_hf_shard_flags", lambda model: (True, False))


def _calibrate_layerwise(model: nn.Module, monkeypatch) -> None:
    """As after layerwise calibration, which leaves its exporter on the model."""
    setattr(model, LAYERWISE_EXPORTER_ATTR, object())


@pytest.mark.parametrize(
    ("export", "prepare"),
    [("offloaded", _offload), ("sharded", _shard), ("layerwise", _calibrate_layerwise)],
)
def test_export_hf_checkpoint_refuses_registered_formats_where_it_does_not_write_them(
    toy_backend, export, prepare, monkeypatch, tmp_path
):
    model = _quantize(get_tiny_llama())
    packed = _register_toy_packer(QUANTIZATION_W4A16_NVFP4, NVFP4_BLOCK_SIZE)
    prepare(model, monkeypatch)

    # Inside use_formats() too: only the export of a model held in memory writes them.
    with (
        ExportFormatRegistry.use_formats(),
        pytest.raises(NotImplementedError, match=rf"not in a {export} export"),
    ):
        export_hf_checkpoint(model, export_dir=tmp_path)
    assert not packed


def _megatron_packing(model: nn.Module, tmp_path) -> None:
    """Pack a layer as the Megatron export does, with the parts of the exporter that it calls."""
    exporter = SimpleNamespace(
        _get_quantization_format=get_quantization_format,
        _record_excluded_module=lambda prefix: None,
        _get_weight_bias=lambda module, dtype, name_to_value, keep_weight_device: {
            "weight": module.weight.detach()
        },
    )
    GPTModelExporter._get_quantized_state(
        exporter, model.model.layers[1].mlp.down_proj, torch.bfloat16
    )


# Exports that do not use the formats.
OTHER_EXPORTERS = {
    # As the speculative-decoding draft exports call it.
    "_export_transformers_checkpoint": lambda model, export_dir: _export_transformers_checkpoint(
        model
    ),
    "export_hf_vllm_fq_checkpoint": lambda model, export_dir: export_hf_vllm_fq_checkpoint(
        model, export_dir=export_dir, inplace_mem_efficient=True
    ),
    "megatron": _megatron_packing,
    "functional": lambda model, tmp_path: capture_quantized_weight_export_state(
        model.model.layers[1].mlp.down_proj
    ),
}


def _not_to_be_called(quantizer):
    raise AssertionError("an exporter that ignores the formats called a format function")


@pytest.mark.parametrize("exporter", sorted(OTHER_EXPORTERS))
def test_the_other_exporters_ignore_the_formats(toy_backend, exporter, tmp_path):
    model = _quantize(get_tiny_llama())
    ExportFormatRegistry.register(BACKEND, _not_to_be_called)

    # As without a format, but naming the exporters that use it.
    with pytest.raises(
        NotImplementedError, match=rf"num_bits: {BACKEND}\. ExportFormatRegistry has a format"
    ):
        OTHER_EXPORTERS[exporter](model, tmp_path)


def test_a_backend_without_a_format_is_unsupported(toy_backend, tmp_path):
    model = _quantize(get_tiny_llama())
    with pytest.raises(
        NotImplementedError, match=rf"^Unsupported quantizer with num_bits: {BACKEND}$"
    ):
        export_hf_checkpoint(model, export_dir=tmp_path)
