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

"""Registries dispatching per-module logic for the unified HF export path.

This mirrors the registration-and-dispatch idiom of
:class:`QuantModuleRegistry <modelopt.torch.quantization.nn.modules.quant_module.QuantModuleRegistry>`,
but not its mechanism: quantization registers replacement classes and converts modules
in place, whereas export registers functions that emit compressed weights and scale
buffers for a module without changing its class.

Preparation and export use separate registries because they have independent matching
precedence. Registering a handler for a new module type replaces what previously required
editing if/elif chains inside ``unified_export_hf.py``.

``ExportFormatRegistry`` dispatches nothing: it maps a custom quantization backend to the format of
its weights, which format detection reads instead of the quantizer's ``num_bits``.
"""

import contextlib
import warnings
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from modelopt.torch.export.hf_export_handlers import _HeldWindow
    from modelopt.torch.quantization.utils.core_utils import ModuleNames

__all__ = [
    "BackendExportFormat",
    "ExportContext",
    "ExportFormat",
    "ExportFormatRegistry",
    "ExportHandler",
    "ExportModuleRegistry",
    "PrepareMoEInputsRegistry",
]


@dataclass
class ExportContext:
    """Shared state for a single export invocation, passed to every handler call.

    Tied-weight dedup is not a handler concern: the driver builds one name-based
    :class:`TiedWeightMap` and feeds it to ``sync_tied_input_amax`` and
    ``postprocess_state_dict`` directly. Both dense and fused-MoE tied weights are packed
    independently and their duplicate keys are dropped by name there, so the context
    carries no tied-weight map (handlers never consulted it).
    """

    model: nn.Module
    dtype: torch.dtype
    is_modelopt_qlora: bool = False
    model_type: str | None = None
    """The model's HF model type (``model.config.model_type``), used to resolve the
    model's spec in ``modelopt.torch.models``. ``None`` means unknown: spec lookups then
    fail loudly instead of guessing."""

    keep_fused_experts: bool = False
    """Marks the distributed no-gather export, whose handlers pack while the model is still sharded:
    an FSDP2-owned weight is packed inside its unit's weight-update window, and fused MoE experts are
    folded in place and kept fused and sharded rather than split into whole per-expert tensors,
    which :func:`~modelopt.torch.export.moe_utils.split_fused_experts_state_dict` does later."""

    module_names: "ModuleNames | None" = None
    """``model``'s name maps, built once per export by the first handler that looks a module up
    (:func:`~modelopt.torch.quantization.utils.module_name_maps`)."""

    hold_fsdp2_windows: bool = False
    """Whether the handlers hold an FSDP2 unit's weight-update window open across its modules: set
    only inside :func:`~modelopt.torch.export.hf_export_handlers.held_fsdp2_weight_windows`, which
    closes the last window. Elsewhere each module is packed in a window of its own."""

    fsdp2_window: "_HeldWindow | None" = None
    """The FSDP2 unit's weight-update window the handlers hold open across its modules."""


ExportHandler = Callable[[str, nn.Module, ExportContext], None]


@dataclass(frozen=True, kw_only=True)
class ExportFormat:
    """The format in which export writes the weights of a custom quantization backend."""

    quantization_format: str
    """A format of :mod:`~modelopt.torch.export.quant_format`, such as ``w4a16_nvfp4``."""

    block_size: int = 0
    """The number of weights per scale block, the ``group_size`` of the quantization config, which
    a blocked format such as ``w4a16_nvfp4`` requires; 0 for a format without blocks."""

    def __post_init__(self) -> None:
        if not isinstance(self.quantization_format, str) or not self.quantization_format:
            raise ValueError(
                f"quantization_format must name a format, got {self.quantization_format!r}"
            )
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, int)
            or self.block_size < 0
        ):
            raise ValueError(f"block_size must be an int >= 0, got {self.block_size!r}")
        # Check the format against the config entry that export writes for it, which also
        # checks the block size of a GGML or MXFP8 format. quant_utils imports this module.
        from .quant_utils import process_layer_quant_config

        config = process_layer_quant_config(
            {
                "layer.quantization": self.quantization_format,
                "layer.awq_block_size": self.block_size,
            }
        )
        # A name that export does not know passes through to the quant_algo unchanged.
        if config["quant_algo"] == self.quantization_format:
            raise ValueError(
                f"{self.quantization_format!r} is not a format that export writes a config for"
            )
        if ("group_size" in config) != (self.block_size > 0):
            raise ValueError(
                f"block_size must be {'> 0' if 'group_size' in config else '0'} for "
                f"{self.quantization_format}, got {self.block_size}"
            )


# The format of a backend's weights, or a function of the weight quantizer that returns it or None.
BackendExportFormat = ExportFormat | Callable[[nn.Module], ExportFormat | None]


class _ExportHandlerRegistryCls:
    """Ordered, first-match-wins registry mapping modules to handler functions.

    An entry can match a module by any combination of:

    - a class key: the registered class appears in ``type(module).__mro__``, so
      dynamically generated quantized classes (e.g. ``QuantLinear``) match through
      their original base class;
    - a class-name string key: the string equals the ``__name__`` of a class in the
      MRO — for classes that cannot be imported statically (trust_remote_code models
      or on-the-fly generated quantized classes);
    - a predicate on the module instance, for structural detection.

    When keys and a predicate are both given, both must match. Entries are tried in
    registration order and the first match wins, so more specific handlers must be
    registered before generic ones. External handlers can use ``prepend=True`` to take
    precedence over built-in entries.
    """

    def __init__(self) -> None:
        self._entries: list[
            tuple[
                tuple[type | str, ...],
                Callable[[nn.Module], bool] | None,
                ExportHandler,
            ]
        ] = []

    def register(
        self,
        *keys: type | str,
        predicate: Callable[[nn.Module], bool] | None = None,
        prepend: bool = False,
    ) -> Callable[[ExportHandler], ExportHandler]:
        """Return a decorator registering a handler function.

        Re-registering the same handler (e.g. on module reload) replaces its existing
        entry in place instead of appending a duplicate.

        Usage::

            @ExportModuleRegistry.register(
                "Llama4TextExperts",
                "GptOssExperts",
            )
            def _export_bmm_experts(name, module, ctx): ...
        """
        assert keys or predicate is not None, "register() requires at least one key or a predicate"

        def decorator(handler: ExportHandler) -> ExportHandler:
            entry = (keys, predicate, handler)
            identity = (handler.__module__, handler.__qualname__)
            for i, (_, _, existing) in enumerate(self._entries):
                if (existing.__module__, existing.__qualname__) == identity:
                    self._entries[i] = entry
                    return handler
            if prepend:
                self._entries.insert(0, entry)
            else:
                self._entries.append(entry)
            return handler

        return decorator

    def match(self, module: nn.Module) -> ExportHandler | None:
        """Return the first registered handler matching ``module``, or ``None``."""
        mro = type(module).__mro__
        mro_names = {cls.__name__ for cls in mro}
        for keys, predicate, handler in self._entries:
            if keys and not any(
                key in mro_names if isinstance(key, str) else key in mro for key in keys
            ):
                continue
            if predicate is not None and not predicate(module):
                continue
            return handler
        return None


# Whether the export running uses the formats in ExportFormatRegistry.
_USING_FORMATS: ContextVar[bool] = ContextVar("using_export_formats", default=False)


class _ExportFormatRegistryCls:
    """The formats in which export writes the weights of custom quantization backends."""

    def __init__(self) -> None:
        self._formats: dict[str, BackendExportFormat] = {}

    def register(self, backend: str, export_format: BackendExportFormat) -> None:
        """Register the format in which export writes the weights that ``backend`` quantizes.

        A custom quantization backend (see
        :func:`~modelopt.torch.quantization.nn.modules.tensor_quantizer.register_quant_backend`)
        quantizes with a ``num_bits`` of its own, such as a string, which tells export nothing of
        how to store the weights, so that it raises ``NotImplementedError: Unsupported
        quantizer``. The exports that use these formats take the format and block size of an
        enabled weight quantizer of ``backend``, and with them its layer's quantization config,
        from ``export_format``: an :class:`ExportFormat`, or a function that takes the weight
        quantizer and returns an :class:`ExportFormat`, or ``None`` to leave that quantizer
        unsupported. Registering ``backend`` again replaces its format, with a warning.

        The format covers the whole layer, its input quantization included: ``w4a16_nvfp4`` for
        NVFP4 weights with unquantized inputs, ``nvfp4`` with NVFP4 inputs, and, as format detection
        gives, ``nvfp4_awq`` for either when the input quantizer holds an AWQ ``pre_quant_scale``:
        export decides from an AWQ format whether to fold that scale and unify it across the layers
        that share an input.

        Only an :data:`ExportModuleRegistry` handler from outside ModelOpt can pack these weights,
        so register one with ``prepend=True`` that matches each module with such weights, by its
        type and quantizers rather than its weights, which export can still change before packing.
        Before it packs anything, the export refuses a module with such weights that no handler or
        one of ModelOpt's own handlers matches, a module whose weight quantizers, each expert's
        included, are not all enabled with the same format, which its one entry of the quantization
        config describes, and a sharded (FSDP2) model. The handler writes the packed weight and
        every scale of the format, the input scale included; export itself writes the input
        quantizer's ``pre_quant_scale``. The handler receives each module after the usual export
        preprocessing, which can change it: it can merge the ``amax`` of layers that share an input,
        such as q/k/v and an MoE expert's gate and up projections, and fold a pre-quant scale (AWQ)
        into the preceding layernorm or linear, which rescales weights and recalibrates their
        ``amax``. When export dispatches the module, it refuses it again if the handler that then
        matches is none or one of ModelOpt's own.

        Only the exports inside :meth:`use_formats` use these formats: ``export_hf_checkpoint`` of a
        model held in memory by one process, and ``examples/llm_qat/export.py``.
        ``export_hf_checkpoint`` refuses these weights in its layerwise, diffusers, sharded and
        offloaded exports, and the other exporters, such as ``export_hf_vllm_fq_checkpoint`` and
        the Megatron export, ignore the formats, so that they raise ``Unsupported quantizer`` for
        these weights; running them inside :meth:`use_formats` is not supported.

        Usage::

            register_quant_backend("my_backend", my_fake_quant)
            ExportFormatRegistry.register(
                "my_backend",
                ExportFormat(quantization_format=QUANTIZATION_W4A16_NVFP4, block_size=16),
            )


            @ExportModuleRegistry.register(predicate=has_my_backend_weights, prepend=True)
            def _export_my_backend(name, module, ctx): ...
        """
        if not isinstance(backend, str) or not backend:
            raise ValueError(f"backend must be a non-empty string, got {backend!r}")
        if not isinstance(export_format, ExportFormat) and not callable(export_format):
            raise TypeError(
                f"export_format must be an ExportFormat or a function, got {export_format!r}"
            )
        if backend in self._formats:
            warnings.warn(f"Overwriting the export format of backend {backend!r}")
        self._formats[backend] = export_format

    def unregister(self, backend: str) -> None:
        """Remove the format of ``backend``, if it has one."""
        self._formats.pop(backend, None)

    def __contains__(self, backend: object) -> bool:
        """Whether ``backend`` has a format."""
        return backend in self._formats

    def __len__(self) -> int:
        """The number of backends with a format."""
        return len(self._formats)

    @contextlib.contextmanager
    def use_formats(self) -> Iterator[None]:
        """Use these formats in the export running inside.

        ``export_hf_checkpoint`` exports a model held in memory by one process inside it, and
        ``examples/llm_qat/export.py`` runs its export inside it. Outside it, :meth:`format_of`
        returns ``None``, so that every other export exports a weight as it would if no format
        were registered.
        """
        token = _USING_FORMATS.set(True)
        try:
            yield
        finally:
            _USING_FORMATS.reset(token)

    @property
    def in_use(self) -> bool:
        """Whether the export running uses these formats (see :meth:`use_formats`)."""
        return _USING_FORMATS.get()

    def format_of(self, quantizer: nn.Module | None) -> ExportFormat | None:
        """Return the format of the weights that ``quantizer`` quantizes, or ``None``.

        ``None`` too for a missing or disabled quantizer, and outside :meth:`use_formats`.
        """
        if not self.in_use or not getattr(quantizer, "is_enabled", False):
            return None
        backend = getattr(quantizer, "backend", None)
        entry = self._formats.get(backend or "")
        if entry is None or isinstance(entry, ExportFormat):
            return entry
        export_format = entry(quantizer)
        if export_format is not None and not isinstance(export_format, ExportFormat):
            raise TypeError(
                f"The export format function of backend {backend!r} returned {export_format!r}, "
                "not an ExportFormat or None"
            )
        return export_format


# Matches an MoE block's ``.experts`` container; the handler receives the enclosing block.
PrepareMoEInputsRegistry = _ExportHandlerRegistryCls()
# Matches and passes the same module to the handler during the whole-model export walk.
ExportModuleRegistry = _ExportHandlerRegistryCls()
# The formats of the weights of custom quantization backends, by backend name.
ExportFormatRegistry = _ExportFormatRegistryCls()
