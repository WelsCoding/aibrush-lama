"""Read a GGUF's own metadata and decide how to launch llama.cpp for it.

Everything here is *read from the file* — architecture, layer count, context, experts, KV heads,
quantisation — and the launch flags follow from those numbers, so the app does not need a table of
"good settings per model name". Flags are the ones of llama.cpp at the commit the project pins
(`3cadf64`), e.g. `-m`, `-mm`, `-ngl`, `--n-cpu-moe`, `-fa`, `-ctk/-ctv`, `--spec-draft-model`.

MoE: an MoE model with experts on the CPU (`--n-cpu-moe N`) is the usual way to fit a big model into
a small GPU. We keep expert tensors of the *first* layers on the CPU — the ratio comes from how much
of the model does not fit in VRAM (`budget_gb`).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# The largest context a setting may ask for, and what to assume when the GGUF does not say how much
# the model was trained for and the user asked for its maximum. 4M tokens is more than any model this
# app will meet was trained on — the point is that the setting must never be the thing that stops you.
MAX_CONTEXT = 4 * 1024 * 1024
MODEL_MAX_FALLBACK = 50000

# How many tokens one image may cost. A vision model with dynamic resolution can spend thousands on
# a single picture, and those tokens are processed before the first output token: capping it is the
# difference between a turn that starts in seconds and one that takes minutes.
IMAGE_MAX_TOKENS = 1024

# a rough map: bytes per weight by quant name, so a size can be estimated from the parameter count
BYTES_PER_WEIGHT = {'F32': 4.0, 'F16': 2.0, 'BF16': 2.0, 'Q8_0': 1.06, 'Q6_K': 0.82, 'Q5_K': 0.71,
                    'Q4_K': 0.57, 'Q4_0': 0.56, 'Q3_K': 0.44, 'Q2_K': 0.35, 'IQ4_XS': 0.53, 'IQ3_XXS': 0.36}


@dataclass
class GGUFFacts:
    """What the GGUF file says about itself."""
    path: str
    arch: str = ''
    name: str = ''
    layers: int = 0
    ctx_train: int = 0
    experts: int = 0
    experts_used: int = 0
    kv_heads: int = 0
    heads: int = 0
    embed: int = 0
    file_type: str = ''
    size_gb: float = 0.0
    vision: bool = False
    keys: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {'arch': self.arch, 'name': self.name, 'layers': self.layers, 'ctx_train': self.ctx_train,
                'experts': self.experts, 'experts_used': self.experts_used,
                'kv_heads': self.kv_heads, 'heads': self.heads, 'file_type': self.file_type,
                'size_gb': round(self.size_gb, 2), 'vision': self.vision}


_QUANT_RE = re.compile(r'(IQ\d[A-Z_]*|Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32)', re.I)


def read_gguf(path: str) -> GGUFFacts:
    """Read the metadata of a .gguf. Falls back to the file name if the reader is unavailable."""
    path = str(path)
    facts = GGUFFacts(path=path, size_gb=os.path.getsize(path) / 2 ** 30 if os.path.exists(path) else 0.0)
    try:
        from gguf import GGUFReader                     # pip install gguf
        r = GGUFReader(path)
        f = r.fields

        def val(key, default=None):
            F = f.get(key)
            if F is None:
                return default
            try:
                return F.contents()
            except Exception:
                return default

        facts.keys = {k: True for k in f}
        facts.arch = str(val('general.architecture', '') or '')
        facts.name = str(val('general.name', '') or '')
        a = facts.arch
        facts.layers = int(val(f'{a}.block_count', 0) or 0)
        facts.ctx_train = int(val(f'{a}.context_length', 0) or 0)
        facts.experts = int(val(f'{a}.expert_count', 0) or 0)
        facts.experts_used = int(val(f'{a}.expert_used_count', 0) or 0)
        facts.heads = int(val(f'{a}.attention.head_count', 0) or 0)
        facts.kv_heads = int(val(f'{a}.attention.head_count_kv', 0) or 0)
        facts.embed = int(val(f'{a}.embedding_length', 0) or 0)
        ft = val('general.file_type', None)
        facts.file_type = _file_type_name(ft)
        facts.vision = any(k.startswith(('clip.', 'mmproj.')) for k in f) or 'vision' in (facts.name or '').lower()
    except Exception:
        m = _QUANT_RE.search(os.path.basename(path))
        facts.file_type = m.group(1).upper() if m else ''
        facts.name = Path(path).stem
    if not facts.file_type:
        m = _QUANT_RE.search(os.path.basename(path))
        facts.file_type = m.group(1).upper() if m else 'Q4_K'
    return facts


def _file_type_name(n) -> str:
    """llama.cpp's `general.file_type` enum → the quant name."""
    table = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1',
             10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S', 15: 'Q4_K_M',
             16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS', 20: 'IQ2_XS', 21: 'Q2_K_S',
             22: 'IQ3_XS', 23: 'IQ3_XXS', 24: 'IQ1_S', 25: 'IQ4_NL', 26: 'IQ3_S', 27: 'IQ3_M',
             28: 'IQ2_S', 29: 'IQ2_M', 30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16'}
    if n is None:
        return ''
    try:
        return table.get(int(n), str(n))
    except (TypeError, ValueError):
        return str(n)


def context_for(facts: GGUFFacts, budget_ctx: int = 16384) -> int:
    """A context that leaves room for chat + a picture: up to `budget_ctx`, never above the trained one."""
    train = facts.ctx_train or 8192
    return int(min(budget_ctx, max(2048, train)))


def wanted_context(facts: GGUFFacts, ctx: int | None) -> int:
    """The context to pin, or 0 when llama.cpp should fit it to the GPU itself.

    `ctx` is the Settings value, and it has three meanings:

    * `0` / `None` — let llama.cpp fit the context to the GPU (`--fit-ctx`, floor 8192);
    * `-1` — as much as the model was trained for: `ctx_train` from the GGUF, or
      `MODEL_MAX_FALLBACK` (50 000) when the file does not say — an 8B Qwen3 was trained on 256k and
      there is no reason for this app to be the thing that stops at eight thousand;
    * anything else — that many tokens, pinned.
    """
    if not ctx:
        return 0
    ctx = int(ctx)
    if ctx < 0:
        return int(facts.ctx_train or MODEL_MAX_FALLBACK)
    return min(ctx, MAX_CONTEXT)


def kv_bytes_per_token(facts: GGUFFacts, n_ctx: int, kv_type: str = 'f16') -> float:
    """Size of the KV cache: 2 (K and V) × layers × kv_heads × head_dim × bytes, in GB."""
    if not facts.layers:
        return 0.0
    head_dim = (facts.embed // facts.heads) if (facts.embed and facts.heads) else 128
    n_kv = facts.kv_heads or facts.heads or 8
    b = 2.0 if kv_type == 'f16' else 1.0 if kv_type == 'q8_0' else 0.5
    return 2 * facts.layers * n_kv * head_dim * n_ctx * b / 2 ** 30


# Flags this app adds that the *build* may not know: llama.cpp removes and renames options between
# releases, and an unknown flag makes llama-server exit at once. The binary is asked once with
# `--help` (see `binary_options`) and the answer is cached.
_NEW_OPTIONS = ('--fit-ctx', '--cpu-moe', '--moe-cache-mib', '--image-max-tokens')

_options_cache: dict = {}


def binary_options(binary_dir: str) -> set[str] | None:
    """The command-line options this `llama-server` knows, or None when it cannot be asked.

    Asking beats assuming: `--fit-ctx`, `--cpu-moe` or `--image-max-tokens` do not exist in every
    build, and passing one of them to a build that does not know it is an immediate exit — which
    reads to the user as "the server will not start".
    """
    import subprocess
    path = os.path.join(binary_dir or '', 'llama-server')
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    if key in _options_cache:
        return _options_cache[key]
    try:
        done = subprocess.run([path, '--help'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=5)
        out = done.stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if not (out or '').strip():
        return None
    options = set()
    for line in out.splitlines():
        head = line.strip()
        if not head.startswith('-'):
            continue
        for m in re.finditer(r'(?<![\w-])(--[a-z0-9][a-z0-9-]*)', head.split('  ')[0]):
            options.add(m.group(1))
    _options_cache[key] = options or None
    return _options_cache[key]


def _supports(caps: set[str] | None, *names: str) -> bool:
    """Is one of these option names known? Unknown build → only the long-standing ones."""
    if caps is not None:
        return any(n in caps for n in names)
    return not any(n in _NEW_OPTIONS for n in names)


def plan_launch(facts: GGUFFacts, binary_dir: str, mmproj: str | None = None, budget_vram_gb: float = 0.0,
                budget_ram_gb: float = 0.0, host: str = '127.0.0.1', port: int = 8912,
                parallel: int = 1, api_key: str = '', draft_model: str | None = None,
                ctx: int | None = None, extra: list[str] | None = None,
                caps: set[str] | None = None) -> dict:
    """Build the llama-server command line for these facts.

    The GPU split is left to llama.cpp unless the user gave a budget: recent builds fit a model that
    is *larger than the VRAM* themselves (the `--fit` machinery, on by default) — but only if the
    user did not pin the layer count. `-ngl all` on a 35B/122B model is an out-of-memory abort, which
    is why a model that runs fine under other llama.cpp front-ends would not load here at all.

    An explicit `-c` also disables that fitting (llama.cpp will not shrink a cache the user asked
    for), so the context is only pinned when the user set one; otherwise the build is asked to keep
    a floor of it with `--fit-ctx`.
    """
    facts = facts
    caps = binary_options(binary_dir) if caps is None else caps
    pinned = wanted_context(facts, ctx)
    want_ctx = pinned or context_for(facts)
    common = [os.path.join(binary_dir, 'llama-server') if binary_dir else 'llama-server']
    args = ['-m', facts.path, '--host', host, '--port', str(int(port)),
            '--jinja']                        # the model's own chat template, tool calls included
    if _supports(caps, '--no-webui'):
        args += ['--no-webui']                # the app is the UI; no second one on localhost
    if _supports(caps, '--cors-origins'):
        args += ['--cors-origins', 'localhost']   # only pages from this machine may talk to it
    args += ['-np', str(max(1, int(parallel))), '--cont-batching']
    notes = [f'{facts.arch or "unknown"} · {facts.layers} layers · {facts.file_type or "?"} · '
             f'{facts.size_gb or 0:.1f} GB']

    # --- context: pinned only when the user asked for one, else fitted with a floor
    if pinned and ctx and int(ctx) < 0:
        args += ['-c', str(pinned)]
        if facts.ctx_train:
            notes.append(f'context {pinned} — the model\'s own maximum, read from the GGUF '
                         f'(-1 in Settings; the KV cache is sized for it)')
        else:
            notes.append(f'context {pinned} — the GGUF does not say how much this model was trained '
                         f'for, so -1 assumes {MODEL_MAX_FALLBACK}; set a number in Settings to pin '
                         f'another')
    elif pinned:
        args += ['-c', str(pinned)]
        notes.append(f'context {pinned} (set in Settings; the KV cache is sized for it)')
    elif _supports(caps, '--fit-ctx'):
        floor = max(8192, 2 * IMAGE_MAX_TOKENS)
        args += ['--fit-ctx', str(floor)]
        notes.append(f'context fitted to the GPU by llama.cpp, at least {floor} tokens (--fit-ctx)')
    else:
        notes.append('context taken from the model and fitted to the GPU by llama.cpp')

    if mmproj:
        args += ['-mm', str(mmproj)]
        # a dynamic-resolution vision model can spend thousands of tokens on one image
        if _supports(caps, '--image-max-tokens'):
            args += ['--image-max-tokens', str(IMAGE_MAX_TOKENS)]
            notes.append(f'every image is capped at {IMAGE_MAX_TOKENS} tokens')
            ub = min(4096, max(512, 2 * IMAGE_MAX_TOKENS))
            if _supports(caps, '--ubatch-size', '-ub'):
                args += ['-ub', str(ub)]
    if api_key:
        args += ['--api-key', api_key]

    # --- flash attention, and a quantised KV cache when it would not fit
    if _supports(caps, '--flash-attn', '-fa'):
        args += ['-fa', 'on']
    kv_bytes = kv_bytes_per_token(facts, want_ctx)
    vram = max(0.0, float(budget_vram_gb))
    size = facts.size_gb or 0.0
    kv_used = kv_bytes
    if kv_bytes > (vram * 0.25 if vram else 2.0) and _supports(caps, '--cache-type-k', '-ctk'):
        args += ['-ctk', 'q8_0', '-ctv', 'q8_0']
        kv_used = kv_bytes / 2                       # q8_0 is half of f16, per element
        notes.append(f'KV cache ≈ {kv_bytes:.2f} GB at f16 for {want_ctx} tokens — quantised to q8_0, '
                     f'≈ {kv_used:.2f} GB')
    else:
        notes.append(f'KV cache ≈ {kv_bytes:.2f} GB for {want_ctx} tokens')
    if pinned and vram and kv_used > 0.6 * vram:
        # a pinned context is a promise about memory too: llama.cpp will not shrink a cache the user
        # asked for, it fails to load instead
        notes.append(f'that KV cache is {kv_used:.1f} GB of a {vram:g} GB VRAM budget — a smaller '
                     f'context is what brings it back (Settings → Context)')

    # --- the GPU split
    if vram and size:
        fits = vram > size + kv_bytes + 0.8
        if fits:
            if _supports(caps, '--n-gpu-layers', '-ngl'):
                args += ['-ngl', 'all']
            notes.append('the model fits the VRAM budget: every layer on the GPU')
        elif facts.experts:
            share = max(0.0, min(0.95, (vram - kv_bytes - 0.6) / max(size, 1e-6)))
            cpu_layers = max(1, int(round(facts.layers * (1.0 - share))))
            if _supports(caps, '--n-cpu-moe', '-ncmoe'):
                args += ['--n-cpu-moe', str(cpu_layers)]
                notes.append(f'MoE: the experts of the first {cpu_layers} of {facts.layers} layers stay '
                             f'in RAM ({facts.experts} experts, {facts.experts_used or "?"} per token); '
                             f'llama.cpp fits the rest')
            if _supports(caps, '--moe-cache-mib'):
                args += ['--moe-cache-mib', '512']
                notes.append('512 MiB of VRAM is kept as a cache for the experts that stay in RAM')
        else:
            # dense model, too big for the budget: let llama.cpp offload as much as fits instead of
            # pinning `-ngl all` and aborting with an out-of-memory error
            notes.append(f'{size:.1f} GB does no fit the {vram:g} GB budget — llama.cpp offloads as many '
                         f'layers as fit and keeps the rest in system RAM (do not pin -ngl)')
    elif facts.experts:
        notes.append(f'MoE model ({facts.experts} experts): llama.cpp fits it to the VRAM by itself — '
                     f'set a VRAM budget in Settings to keep part of the experts in RAM')
    else:
        notes.append('offload: left to llama.cpp, which puts on the GPU what fits and keeps the rest '
                     'in RAM')
    if budget_ram_gb:
        notes.append(f'RAM budget {budget_ram_gb:g} GB')
    if draft_model:
        args += ['--spec-draft-model', str(draft_model)]
        if _supports(caps, '--spec-draft-ngl'):
            args += ['--spec-draft-ngl', 'all']
        notes.append('speculative decoding with ' + os.path.basename(str(draft_model)))
        notes.append('draft model + prompt caching are known to stall generation after a few tokens in '
                     'some builds — Settings → The painter → "Reuse the prompt cache" can be turned off')
    if extra:
        args += [str(a) for a in extra]
    return {'argv': common + args, 'cwd': binary_dir or '.', 'ctx': want_ctx, 'notes': notes,
            'env': {'LLAMA_ARG_CORS_ORIGINS': 'localhost'},
            'facts': facts.as_dict()}


def plan_cli(facts: GGUFFacts, binary_dir: str, mmproj: str | None = None, ctx: int | None = None) -> dict:
    """The one-shot fallback (`llama-mtmd-cli`), for a machine without a working server build."""
    argv = [os.path.join(binary_dir, 'llama-mtmd-cli') if binary_dir else 'llama-mtmd-cli', '-m', facts.path]
    if mmproj:
        argv += ['--mmproj', str(mmproj)]
    argv += ['-c', str(int(wanted_context(facts, ctx) or context_for(facts))), '-ngl', 'all',
             '--jinja', '-fa', 'on']
    return {'argv': argv, 'cwd': binary_dir or '.'}


def find_binaries(binary_dir: str) -> dict:
    """Which of the binaries the app can use are actually in that directory."""
    out = {}
    for name in ('llama-server', 'llama-mtmd-cli', 'llama-cli', 'llama-gguf', 'llama-bench'):
        out[name] = os.path.isfile(os.path.join(binary_dir or '', name)) if binary_dir else False
    return out


def llama_version(binary_dir: str) -> str:
    """The build stamp llama.cpp writes into the binary, if any."""
    path = os.path.join(binary_dir or '', 'llama-server')
    try:
        blob = Path(path).read_bytes()
    except OSError:
        return ''
    m = re.search(rb'(b\d{4,6})', blob[-4_000_000:] if len(blob) > 4_000_000 else blob)
    return m.group(1).decode() if m else ''
