"""Pure-Python GGUF header & metadata inspector for automatic llama.cpp tuning."""

import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


GGUF_MAGIC = b"GGUF"

# GGUF value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


@dataclass
class GGUFInfo:
    path: str
    file_size_gb: float
    version: int = 0
    tensor_count: int = 0
    architecture: str = "unknown"
    model_name: str = ""
    block_count: int = 0
    context_length: int = 0
    embedding_length: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    is_moe: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"File: {os.path.basename(self.path)} ({self.file_size_gb:.2f} GB)",
            f"GGUF v{self.version} | Tensors: {self.tensor_count}",
            f"Architecture: {self.architecture}",
        ]
        if self.model_name:
            lines.append(f"Name: {self.model_name}")
        if self.block_count:
            lines.append(f"Layers (blocks): {self.block_count}")
        if self.context_length:
            lines.append(f"Max Context: {self.context_length}")
        if self.is_moe:
            lines.append(
                f"MoE: Yes ({self.expert_count} experts, {self.expert_used_count} active)"
            )
        else:
            lines.append("MoE: No (Dense)")
        return "\n".join(lines)

    def recommend_llama_flags(
        self,
        has_draft_model: bool = False,
        requested_ctx: int = 8192,
    ) -> List[str]:
        """Recommend llama-server flags based on GGUF architecture."""
        flags: List[str] = []

        # Context size: clamp to model max if known
        ctx = requested_ctx
        if self.context_length > 0:
            ctx = min(requested_ctx, self.context_length)
        flags.extend(["--ctx-size", str(ctx)])

        # Automatic offloading:
        # For large models (> 8 GB) or MoE models, offload experts/layers smartly
        if self.is_moe:
            # Enable MoE CPU offloading for experts so attention/shared layers stay on GPU
            flags.extend(["--n-cpu-moe", str(max(1, self.block_count // 2))])
            flags.extend(["--n-gpu-layers", "999"])
        elif self.file_size_gb > 12.0:
            # Large dense model: let llama.cpp offload as much as fits, rest to RAM
            flags.extend(["--n-gpu-layers", "999"])
        else:
            flags.extend(["--n-gpu-layers", "999"])

        # Flash attention helps with vision-LLMs and long context
        flags.extend(["--flash-attn"])

        if has_draft_model:
            flags.extend(["--draft-max", "8"])

        return flags


def _read_string(f) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    if length > 1024 * 1024:
        raise ValueError(f"String too long in GGUF: {length}")
    return f.read(length).decode("utf-8", errors="replace")


def _read_value(f, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    elif vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    elif vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    elif vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    elif vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    elif vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    elif vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    elif vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", f.read(1))[0])
    elif vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    elif vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    elif vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    elif vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        # Skip huge arrays (like tokenizer vocab) to keep inspection instant
        if count > 256:
            _skip_array(f, elem_type, count)
            return f"<array[{count}]>"
        return [_read_value(f, elem_type) for _ in range(count)]
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _skip_array(f, elem_type: int, count: int) -> None:
    fixed_sizes = {
        GGUF_TYPE_UINT8: 1,
        GGUF_TYPE_INT8: 1,
        GGUF_TYPE_UINT16: 2,
        GGUF_TYPE_INT16: 2,
        GGUF_TYPE_UINT32: 4,
        GGUF_TYPE_INT32: 4,
        GGUF_TYPE_FLOAT32: 4,
        GGUF_TYPE_BOOL: 1,
        GGUF_TYPE_UINT64: 8,
        GGUF_TYPE_INT64: 8,
        GGUF_TYPE_FLOAT64: 8,
    }
    if elem_type in fixed_sizes:
        f.seek(fixed_sizes[elem_type] * count, os.SEEK_CUR)
    elif elem_type == GGUF_TYPE_STRING:
        for _ in range(count):
            length = struct.unpack("<Q", f.read(8))[0]
            f.seek(length, os.SEEK_CUR)
    else:
        for _ in range(count):
            _read_value(f, elem_type)


def inspect_gguf(path: str) -> GGUFInfo:
    """Inspect a GGUF file and extract architecture & MoE metadata."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"GGUF file not found: {path}")

    size_gb = os.path.getsize(path) / (1024 ** 3)
    info = GGUFInfo(path=path, file_size_gb=size_gb)

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r})")

        info.version = struct.unpack("<I", f.read(4))[0]
        info.tensor_count = struct.unpack("<Q", f.read(8))[0]
        kv_count = struct.unpack("<Q", f.read(8))[0]

        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _read_value(f, vtype)
            info.metadata[key] = val

    arch = str(info.metadata.get("general.architecture", "unknown"))
    info.architecture = arch
    info.model_name = str(info.metadata.get("general.name", ""))
    info.block_count = int(info.metadata.get(f"{arch}.block_count", 0) or 0)
    info.context_length = int(info.metadata.get(f"{arch}.context_length", 0) or 0)
    info.embedding_length = int(info.metadata.get(f"{arch}.embedding_length", 0) or 0)
    info.expert_count = int(info.metadata.get(f"{arch}.expert_count", 0) or 0)
    info.expert_used_count = int(info.metadata.get(f"{arch}.expert_used_count", 0) or 0)
    info.is_moe = info.expert_count > 0

    return info
