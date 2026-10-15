"""Checkpoint discovery and strict MLX loading."""

import glob
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download

from .config import ModelConfig
from .model import Model

DEFAULT_MODEL = "LunaFox/Breeze-TTS-2-mlx-4bit"
ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "audio_tokenizer/**",
]


def resolve_model_path(
    model: str | Path = DEFAULT_MODEL, revision: str | None = None
) -> Path:
    path = Path(model).expanduser()
    if path.exists():
        return path
    if str(model).startswith(("/", "./", "../", "~")):
        raise FileNotFoundError(f"Local model path not found: {model}")
    return Path(
        snapshot_download(str(model), revision=revision, allow_patterns=ALLOW_PATTERNS)
    )


def _load_weights(model_path: Path) -> dict[str, mx.array]:
    files = sorted(glob.glob(str(model_path / "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")
    weights: dict[str, mx.array] = {}
    for file in files:
        weights.update(mx.load(file))
    return weights


def _apply_quantization(
    model: Model, config: dict, weights: dict[str, mx.array]
) -> None:
    quantization = config.get("quantization") or config.get("quantization_config")
    if not quantization:
        return
    group_size = int(quantization.get("group_size", 64))
    bits = int(quantization.get("bits", 4))

    def predicate(path: str, module: nn.Module):
        if not hasattr(module, "to_quantized") or not hasattr(module, "weight"):
            return False
        if module.weight.shape[-1] % group_size:
            return False
        if path in quantization and isinstance(quantization[path], dict):
            return quantization[path]
        return f"{path}.scales" in weights

    nn.quantize(
        model,
        group_size=group_size,
        bits=bits,
        mode=quantization.get("mode", "affine"),
        class_predicate=predicate,
    )


def quantize_depth_decoder(
    model: "Model", bits: int = 8, group_size: int = 64
) -> int:
    """Quantize the depth decoder's linear layers in place.

    The official "sensitive-bf16" policy keeps the codebook-autoregressive
    depth decoder at full bfloat16 while the backbone is 4-bit. On Apple
    Silicon the depth decoder is the dominant inference cost (about 80% of
    wall time), so re-quantizing it to 8-bit (a safe, near-lossless choice)
    or 4-bit is the main throughput lever. Returns the number of quantized
    layers; 0 means the depth decoder was left untouched.
    """
    depth = getattr(model, "depth_decoder", None)
    if depth is None:
        return 0

    def predicate(path: str, module: nn.Module) -> bool:
        if not hasattr(module, "to_quantized") or not hasattr(module, "weight"):
            return False
        return module.weight.shape[-1] % group_size == 0

    nn.quantize(
        depth,
        group_size=group_size,
        bits=bits,
        mode="affine",
        class_predicate=predicate,
    )
    # A compiled depth frame captures the pre-quantization graph; force a
    # rebuild on the next generate() call.
    model._compiled_depth_frame = None
    return sum(
        1 for _name, module in depth.named_modules() if hasattr(module, "scales")
    )


def load(
    model: str | Path = DEFAULT_MODEL,
    *,
    revision: str | None = None,
    lazy: bool = False,
    depth_bits: int | None = None,
    depth_group: int = 64,
) -> Model:
    model_path = resolve_model_path(model, revision=revision)
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found at {config_path}")
    config_data = json.loads(config_path.read_text())
    instance = Model(ModelConfig.from_dict(config_data))
    weights = Model.sanitize(_load_weights(model_path))
    _apply_quantization(instance, config_data, weights)
    instance.load_weights(list(weights.items()), strict=True)
    if depth_bits is not None:
        if depth_bits not in (4, 8):
            raise ValueError("depth_bits must be 4 or 8")
        quantize_depth_decoder(instance, bits=depth_bits, group_size=depth_group)
    instance = Model.post_load_hook(instance, model_path)
    if not lazy:
        mx.eval(instance.parameters())
    instance.eval()
    return instance
