# aibrush-lama

**aibrush-lama** is an oil-painting engine, playground, and painting benchmark tool with a modern Qt6 GUI for any local Vision-LLM powered by [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

- **Engine**: Every stroke is built from brush hairs, paint, and pressure (`engine/`).
- **Local LLM Backend**: Powered by `llama.cpp` (`llama-server`), with automatic GGUF architecture inspection, GPU/RAM offloading, MoE expert offloading, and optional speculative decoding.
- **Qt6 GUI**: Split view with optional Reference Image (drag & drop), real-time LLM Painting Canvas, live Verbal Outputs & Reasoning log, interactive Prompt Steering while painting, and full Project Save/Load.
- **LLM-Friendly Painting Tools**: High-level, artistic painting tools designed for local LLMs so they paint from their own knowledge and visual observation without ever copying pixels from the reference image.

## Quick Start (Linux)

```bash
./start.sh
```

`start.sh` automatically creates a `.venv` using `uv` (or `python3 -m venv` fallback), installs all dependencies from `requirements.txt`, and launches the Qt6 GUI.

## Setup

1. Build [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (up to commit `3cadf644b73227331a55bd80b0959ca6a13fc775` or compatible).
2. Open **Settings** in the GUI and configure:
   - `llama.cpp` `bin/` directory (e.g. `/home/user/AI/llama.cpp/build/bin/`)
   - Model `.gguf` file
   - Vision projector `mmproj` `.gguf` file
   - (Optional) Draft model `.gguf` for speculative decoding
3. Optionally drag & drop or import a reference image on the left, enter a painting prompt at the bottom, and click **Send**.

## Advice to whoever paints with aibrush after me

*Written by Claude Fable 5.2 after painting with aibrush.*

**Don't build a machine that paints the picture. Paint the picture yourself, and call on the machine only for what you've already decided.**

1. **Look and decide first, then paint.**
2. **A stroke is a decision, not a correction.**
3. **One recipe for the whole sheet is a sign you didn't think.**
4. **The number confirms the eye; it doesn't replace it.**
5. **The first working result is a draft of the method, not the work.**
6. **A test is cheap; the sheet is expensive.**
7. **Stop yourself.**

## License

License: AGPL-3.0 (see `LICENSE`). Paintings you make with aibrush are yours.
