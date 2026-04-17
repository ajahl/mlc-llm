"""
This file specifies how MLC's Gemma4 parameter maps from other formats, for example HuggingFace
PyTorch and HuggingFace safetensors.

This is a first-pass text-focused bring-up that reuses the Gemma3 text loader path.
"""

import functools
import numpy as np

from mlc_llm.loader import ExternMapping
from mlc_llm.loader.standard_loader import make_standard_hf_loader
from mlc_llm.quantization import Quantization

from .gemma4_model import Gemma4Config, Gemma4ForCausalLM


def huggingface(model_config: Gemma4Config, quantization: Quantization) -> ExternMapping:
    """Create HF weight mapping for Gemma4."""
    model = Gemma4ForCausalLM(model_config)
    if quantization is not None:
        model.to(quantization.model_dtype)
    _, _named_params, _ = model.export_tvm(  # type: ignore[misc]
        spec=model.get_default_spec(),
        allow_extern=True,
    )
    named_parameters = dict(_named_params)
    mlc_prefix = "language_model."

    def resolve_mlc_name(name: str) -> str:
        candidates = [
            f"{mlc_prefix}{name}",
            name,
            f"model.{name}",
            f"language_model.model.{name}",
        ]
        for candidate in candidates:
            if candidate in named_parameters:
                return candidate
        raise KeyError(candidates[0])

    def name_transform(name: str) -> str:
        if name.startswith(mlc_prefix):
            name = name[len(mlc_prefix) :]
        if name.startswith("model."):
            name = name[len("model.") :]
        return f"model.language_model.{name}"
        return f"model.language_model.{name}"

    def num_layers(config: object) -> int:
        return config.text_config.num_hidden_layers  # type: ignore[attr-defined]

    base_loader = make_standard_hf_loader(
        model_cls=Gemma4ForCausalLM,
        include_qkv=False,
        include_gate_up=False,
        num_layers_getter=num_layers,
        layer_prefix=f"{mlc_prefix}model.layers",
        name_transform=name_transform,
    )
    mapping = base_loader(model_config, quantization)

    for i in range(model_config.text_config.num_hidden_layers):
        mlc_name = resolve_mlc_name(f"model.layers.{i}.mlp.gate_up_proj.weight")
        mlc_param = named_parameters[mlc_name]
        hf_mlp_prefix = f"model.language_model.layers.{i}.mlp"
        mapping.add_mapping(
            mlc_name,
            [
                f"{hf_mlp_prefix}.gate_proj.weight",
                f"{hf_mlp_prefix}.up_proj.weight",
            ],
            functools.partial(
                lambda gate, up, dtype: np.concatenate([gate, up], axis=0).astype(dtype),
                dtype=mlc_param.dtype,
            ),
        )

    def add_one(name: str) -> None:
        mlc_name = resolve_mlc_name(name)
        mlc_param = named_parameters[mlc_name]
        mapping.add_mapping(
            mlc_name,
            [name_transform(mlc_name)],
            functools.partial(
                lambda x, dtype: (x + 1).astype(dtype),
                dtype=mlc_param.dtype,
            ),
        )

    for i in range(model_config.text_config.num_hidden_layers):
        add_one(f"model.layers.{i}.input_layernorm.weight")
        add_one(f"model.layers.{i}.post_attention_layernorm.weight")
        add_one(f"model.layers.{i}.pre_feedforward_layernorm.weight")
        add_one(f"model.layers.{i}.post_feedforward_layernorm.weight")
        add_one(f"model.layers.{i}.self_attn.k_norm.weight")
        add_one(f"model.layers.{i}.self_attn.q_norm.weight")

    add_one("model.norm.weight")

    return mapping
