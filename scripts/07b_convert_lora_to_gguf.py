"""
Convert PEFT LoRA safetensors (Qwen3-4B GRPO) -> llama.cpp native LoRA GGUF adapter.
Pure Python (safetensors + gguf + numpy), zero PyTorch required.

Usage:
  .venv/Scripts/python.exe scripts/07b_convert_lora_to_gguf.py
"""
from __future__ import annotations

import json
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open

from common import OUTPUTS_DIR


def convert_qwen3_lora_to_gguf(
    lora_dir: Path,
    out_gguf: Path,
    n_layers: int = 36,
) -> None:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_alpha = float(cfg.get("lora_alpha", 32.0))
    st_path = lora_dir / "adapter_model.safetensors"

    arch_name = gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.QWEN3]
    name_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, n_layers)

    writer = gguf.GGUFWriter(str(out_gguf), arch=arch_name)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, lora_alpha)

    converted = 0
    with safe_open(str(st_path), framework="numpy") as f:
        for key in sorted(f.keys()):
            # e.g. base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
            if key.endswith(".lora_A.weight"):
                suffix = ".weight.lora_a"
                base_name = key[: -len(".lora_A.weight")]
            elif key.endswith(".lora_B.weight"):
                suffix = ".weight.lora_b"
                base_name = key[: -len(".lora_B.weight")]
            else:
                continue

            if base_name.startswith("base_model.model."):
                base_name = base_name[len("base_model.model.") :]

            mapped = name_map.get_name(base_name)
            if not mapped:
                raise ValueError(f"Could not map LoRA tensor name: {base_name} (from {key})")

            arr = f.get_tensor(key)
            # Store LoRA weights in float16 for fast CPU loading (~66 MB total)
            arr_f16 = arr.astype(np.float16)
            writer.add_tensor(f"{mapped}{suffix}", arr_f16)
            converted += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_gguf.stat().st_size / (1024 ** 2)
    print(f"Converted {converted} LoRA tensors (alpha={lora_alpha}) -> {out_gguf} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    lora_dir = OUTPUTS_DIR / "models" / "grpo_final_lora"
    out_gguf = OUTPUTS_DIR / "models" / "grpo_final_lora.gguf"
    convert_qwen3_lora_to_gguf(lora_dir, out_gguf)
