"""A minimal, valid GGUF file: enough metadata for `read_gguf` and `plan_launch`."""
import struct


def write_tiny_gguf(path: str, arch: str = 'llama', layers: int = 32, ctx: int = 8192,
                    file_type: int = 15) -> str:
    pairs = [('general.architecture', 'str', arch),
             ('general.name', 'str', 'fixture'),
             (f'{arch}.block_count', 'u32', layers),
             (f'{arch}.context_length', 'u32', ctx),
             ('general.file_type', 'u32', file_type),
             (f'{arch}.embedding_length', 'u32', 4096)]
    with open(path, 'wb') as f:
        f.write(b'GGUF')
        f.write(struct.pack('<I', 3))
        f.write(struct.pack('<Q', 0))                       # tensors
        f.write(struct.pack('<Q', len(pairs)))
        for key, kind, value in pairs:
            f.write(struct.pack('<Q', len(key))); f.write(key.encode())
            if kind == 'str':
                f.write(struct.pack('<I', 8))
                f.write(struct.pack('<Q', len(value))); f.write(value.encode())
            else:
                f.write(struct.pack('<I', 4)); f.write(struct.pack('<I', value))
    return path
