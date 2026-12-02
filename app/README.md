# PaintBench

A playground and a painting benchmark for local LLMs, built on the aibrush engine in `../engine`.
A model paints on a real canvas — brushes, hairs, paint, pressure — while you watch, read what it is
thinking, and steer it with a sentence at the bottom of the window.

The engine is unchanged: the app is a driver, a tool layer and a window. If the model paints badly,
the sheet is still a real painting, not a filter.

![the window](doc/window.png)

*The window: the reference on the left, the model's own canvas in the middle with its layers
underneath, and on the right what the painter says and does — tool calls, its reasoning, your
steering. The picture is a mock-up of the layout, drawn without a display; the two paintings in it
come from `./start.sh --mock`.*

## What is in the app

| Part | Where | What it does |
|---|---|---|
| The painting | `bench/painting.py` | canvas, brushes, layers, the journal, the reference, save/open a project |
| The tools | `bench/tools/vocabulary.py` | the 14 calls a model may make — and the only way it can touch the canvas |
| The loop | `bench/agent.py` | conversation, streaming, tool calls, steering, the step budget |
| llama.cpp | `bench/llm/` | GGUF facts → launch flags, the server process, the OpenAI-compatible client |
| The window | `bench/ui/` | reference · canvas · the painter's words, and the prompt box |
| Headless | `bench/headless.py`, `bench/benchmark.py` | paint and measure without a display; a report over several prompts |
| The scripted painter | `bench/director.py`, `bench/llm/mock.py` | a deterministic painter for tests and for a demo without a model |

## Running it

```bash
cd app
./start.sh                     # first run: creates .venv with uv, installs, starts the window
./start.sh --mock              # the window with the scripted painter — no GGUF, no GPU
./start.sh --headless --prompt "a harbour at dusk" --out ~/paintings/harbour
```

`start.sh` needs [`uv`](https://docs.astral.sh/uv/) — if it is missing the script says so and stops.
The venv is `app/.venv`; nothing is installed system-wide.

### llama.cpp

You need a build of llama.cpp (the project pins behaviour up to commit `3cadf64`). Build it as usual:

```bash
cmake -B build -DGGML_CUDA=ON        # or -DGGML_VULKAN=ON, or plain CPU
cmake --build build --config Release -j
```

Then in **Settings → Model & llama.cpp…**:

* the **path to `build/bin`** (the app runs `llama-server` from there),
* the **model `.gguf`** and the **`mmproj`** (a vision projector — realistically only vision models
  can paint here: they must see their own canvas),
* optionally a **draft model** for speculative decoding, a **VRAM budget**, a context size. The
  context field takes any number (an 8B Qwen3 was trained on 256k — `262144` is a normal thing to
  type there), `0` lets llama.cpp fit it to the GPU, and `-1` means *the model's own maximum*: the
  trained context from the GGUF, or 50 000 when the file does not say.

Press *Show the command*: the app prints exactly what it will run and why, and the flags are derived
from the GGUF's own metadata, not from a table of model names:

| what the file says | what the app does |
|---|---|
| architecture, layer count, KV heads, context | KV cache estimated; `-ctk/-ctv q8_0` when the cache would not fit |
| dense model, no VRAM budget | **no `-ngl` at all** — llama.cpp puts on the GPU what fits and keeps the rest in RAM |
| dense model that fits the VRAM budget | `-ngl all` |
| dense model larger than the budget | again no `-ngl`: pinning the layer count is what turns "slow but working" into an out-of-memory abort |
| MoE model and a VRAM budget it does not fit | `--n-cpu-moe N` + `--moe-cache-mib` — experts stay in RAM, attention on the GPU |
| vision model | `--image-max-tokens 1024` and `-ub 2048` — one picture cannot eat the turn |
| context size | `--fit-ctx 8192` unless a context is set in Settings: llama.cpp fits the cache to the GPU and keeps a floor |
| context set to `-1` | `-c <ctx_train>` — the model's own maximum, from the GGUF (50 000 when the file does not say), and the KV cache for it is estimated out loud |
| always | `--jinja` (tools need the model's own template), `-fa on`, `--host 127.0.0.1`, `--no-webui` |

`llama-server --help` is read once (and cached) so a flag this build does not know is never passed: an
unknown option is an immediate exit, which reads as "the server will not start". A build that cannot be
asked is only given the long-standing flags.

The server is started and stopped by the app; its log is in **Settings → Show the server log**. It
listens on `127.0.0.1` only and accepts CORS from `localhost` only.

**Nothing is loaded when the window opens.** A 70 GB GGUF is a minute of GPU memory and a fan at full
speed; opening the app to look at a painting is not a request for that. The first **Send** starts
llama-server and the turn runs as soon as it is up; *Settings → Restart the backend* starts it by hand.
Loading happens on a background thread — the window stays usable while llama.cpp reads the weights, and
the backend line counts up (`loading, 23 s`). If the server dies while loading, its last lines of log
are quoted in the message instead of a bare timeout.

Closing the window — or File → Quit, or a killed process — takes the server down with it: the child is
in its own process group, `start()` stops a child it spawned but was then asked to abandon, and an
`atexit` hook kills anything left. An orphan holding the port was how the app used to make itself
unstartable.

### When the window is not the way in

Everything the dialog edits can also be set without it — useful on a first run, on a headless box,
or when the window cannot start at all:

```bash
./start.sh --set llama_dir=/home/me/llama.cpp/build/bin \
           --set model=/home/me/models/qwen2.5-vl-7b-q4_k_m.gguf \
           --set mmproj=/home/me/models/mmproj-f16.gguf
./start.sh --print-config      # what the settings file holds now
./start.sh --doctor            # check the paths, the binaries, the GGUF and PySide6, then exit
```

Settings live in `paintbench.json` at the repository root (or `$PAINTBENCH_CONFIG`). `--doctor` exits
non-zero when something needed is missing, so it can be used in a script.

## "exiting due to HTTP server error"

In llama.cpp at the pinned commit that line has exactly two sources, and both are at startup:
`ctx_http.start()` failed — the port is already bound — or the model/mmproj did not load. It is
printed once, with a timestamp near `0.00.05`, not on every answer.

That matters because a server *already listening* on that port answers `/health` and `/v1/models`
perfectly well. Earlier versions of this app would take that answer as "my server is up" and paint
against a model from another program entirely, which is exactly how a painting session ends up with a
model that answers about the wrong thing. Now:

* the port is checked **before** anything is spawned: `port 8912 is already in use (a llama-server is
  running there: 'qwen3.8-27b') — stop it, or set another port (e.g. 8913) in Settings`, and the app
  offers a **Use port 8913** button;
* after a healthy answer, the child process is checked to still be alive — the first `/health` 200 is
  held for 1.5 s before it is believed, because our own process may still be dying from a failed bind;
* a failed backend disables **Send**: a turn is refused rather than sent to a stranger;
* `./start.sh --doctor` names the process holding the port (`ss`), so the first question is answered
  without starting anything;
* that line is only believed when **llama.cpp itself** printed it — the pane it is shown in also
  carries the app's own launch notes, and one of them *mentioned* the phrase, so every start used to
  announce a port conflict on whatever port the user had picked while `--doctor` called the same port
  free. Notes and the `$ llama-server …` command line are no longer read as server output;
* a restart is sequenced: `stop()` and `start()` run on different threads, and the late stop used to
  be able to kill the server the restart had just brought up — or read the port of the app's own
  dying child and call it "already in use". A stop now belongs to the start it was fired for, and a
  port our own child has just released is waited for (up to 5 s) before it is called taken.

If your other apps use their own llama-server on the same port, either stop it while painting, or give
PaintBench a port of its own — the server it starts is private to the app anyway.

## When the painter only talks

The commonest failure with a real local model is not bad painting, it is no painting: the model answers
with a paragraph about what it is going to do, calls no tool, and stops.

There are two separate causes, and both are worked around:

**1. The template never emits a call.** With the Qwen3.5 / 3.6 / 3.8 templates llama-server neither
enforces `tool_choice` nor limits the prose before a call — its grammar allows an unbounded preamble
(upstream: `ggml-org/llama.cpp#33134`, `#32348`). A model can spend its whole token budget describing
the plan and call nothing, which is exactly what happened in testing. So the tools are offered **in the
system message, as a written catalogue**, and the model is asked for **one JSON call per answer**;
native calls are still understood if a template emits them. This is the default
(Settings → The painter → *Tools are offered as*).

The window shows what the model is doing while it does it: its reasoning streams into the painter
pane as a grey *thinking* line, one short sentence before each call is asked for (and shown), and a
long answer is one block that grows — it used to append the whole answer on every token, so a turn
ended with the same paragraph printed a hundred times.

**2. The loop used to end the turn.** An answer with no tool call read as "the model is finished". It
no longer is: before anything has been painted it is a stall, the model gets a short reminder naming
the tools, and the turn goes on. After the first stall the request also asks for
`tool_choice: "required"` (a build that rejects it is detected once and remembered). A call written
into the prose — `{"name": "wash", "arguments": {…}}`, `<tool_call>…</tool_call>`, or Qwen's
`<function=name><parameter=…>` — is read out of the text and run. An answer with no tool call *after*
tools have been used is a sign-off, and ends the turn cleanly; so does `save_project` followed by a
sentence.

Prompt-cache reuse is **off** by default: with `tool_choice: "required"` it degenerates into the same
prose preamble (`#32348`), and an external draft model can stall generation outright.

Two more ways a session paints nothing, both recovered from instead of reported:

**3. The server refuses the `tools` array.** A llama-server built without `--jinja` answers every
request with `400 … tools param requires --jinja flag`. The turn used to die on its first step — an
HTTP error, never a stroke. The catalogue in the system message does not need the array, so the
request is retried without it and every later answer goes the same way.

**4. The answer is cut off before the call.** With a thinking template the reasoning can use the whole
`max_tokens` budget, so `finish_reason` is `length` and no call is ever written; asking again the same
way truncates the same way. That answer is not counted as a stall: thinking is turned off for the rest
of the turn and the same request is made again.

**5. The conversation outgrows the context.** Pictures of the canvas and whole tool answers are re-sent
with every step; after enough steps there is no room left in the window at all, mid-painting. The
window is read once per turn from `/props` (`n_ctx`), and before each request the oldest steps are
dropped until the prompt fits with the answer's room reserved
(`context − min(max_tokens, 1024) − 128`). Only the newest two pictures stay in the history (the
reference always does).

*How big the prompt is* is the whole trick, and a flat *"3.5 characters to the token"* got it wrong:
a painting prompt is mostly point lists and JSON, which tokenize at more like 1.5–2 characters, so a
prompt the app believed was 6700 tokens was really **8105 of 8192**, and the answer had 87 tokens of
room. Two answers to that:

* the estimate counts digits and punctuation a second time, which is what tells prose from a point
  list without a tokenizer;
* **the server is asked, and believed.** llama.cpp reports `usage.prompt_tokens` (when
  `stream_options` is asked for and the build has it) or `timings.prompt_n`, and when it reports
  neither, an answer that stops far short of `max_tokens` with `finish_reason: length` *is* the
  measurement: the prompt was as big as the window. The agent keeps the ratio between the guess and
  the truth and fits every later request with it. It also never asks for more answer than the room
  that is left, so a model cannot be asked to write a call into a gap of 87 tokens.

A `finish_reason` of `length` in the middle of a painting compacts the history again, harder, instead
of pressing on; if nothing is left to drop, the turn ends as **`no room`** — with the number, and with
what to do about it (Settings → Model & llama.cpp → *Context*), rather than thirteen steps of nothing.

**6. The context is full in the middle of a tool call.** This is the nastiest one, and it cost a
session: with `n_tokens 8191 / n_ctx 8192` llama.cpp streamed a `stroke` whose arguments stopped
mid-object (`… "layer": "gazelle_bod`). The app took that fragment for a finished call, answered it
`{"ok": false, "why": "arguments are not JSON: …"}`, and **stored it in the conversation**. llama.cpp
parses every recorded call on every request, so from that moment on *every* request — including
"continue" — came back `500 Failed to parse tool call arguments as JSON`. Three changes:

* a streamed call only counts as a call if its arguments parse as a JSON object; the aggregate chunk
  reports the rest as `incomplete_calls` and hands over no call at all. A cut-off call is **never
  recorded**: the history is shortened and the same question asked again (twice, the second time with
  half the budget), and if it still does not fit the step ends with an error in the log instead of a
  broken session;
* a `500` that mentions tool-call parsing is treated as *this session is already poisoned*: the
  recorded calls that do not parse — and the tool answers left hanging under them — are removed from
  the history, and the step is retried once. That is what makes an old, broken conversation
  continuable instead of dead.

**7. A tool call is wrong.** Every tool answer is JSON, and a bad call is answered, not raised: an
unknown name comes back with the list of the fourteen tools and the nearest matches (*"did you mean
stroke?"*), wrong or missing arguments with that tool's own parameter list, and a `next` line saying
what to do — fix it, or use another tool. When every call of an answer failed, a sign-off sentence is
not taken as "finished": the model is told the tool did not work and asked to paint some other way.

**8. The model says what it is about to paint and calls nothing.** `Now the legs — I'll do them with
several strokes.` and then the answer ends. After a turn has already painted, that used to read as a
sign-off: the turn finished with 171 strokes on the canvas and the *next* stroke only happened if the
human typed "continue". An answer that announces an action is not a sign-off — it is a stall with a
different flavour:

* the model gets the sentence it just wrote handed back: *"that sentence was not the call — make the
  call now"*, and the server is asked for `tool_choice: "required"`;
* it happens at most twice; the third time the turn ends as **`paused`**, which says in the log that
  nothing is lost and that Continue picks it up. The canvas keeps every stroke either way.

A **`no tools`** turn says how many strokes are on the canvas — it used to say *"nothing was
painted"* after 171 of them, which is the sort of message that sends you looking in the wrong place.

`./start.sh --doctor` asks a running llama-server to call one trivial tool and tells you which of the
first two causes you have — before you start a painting. `app/PAINTBENCH.md` (or `$PAINTBENCH_DOC`) is
appended to the model's instructions: the place to say what *you* mean by "recreate this as an oil
painting".

## How the model is kept from copying the reference

This is the rule the whole tool layer is built around (*“it is not allowed to take any pixels
directly from the reference”*):

* **the reference is attached to the turn as a picture**, with the prompt — the model does not have
  to remember to ask for it, which is what used to happen: it painted a painting of the prompt. The
  attachment goes with the first turn and again whenever the reference changes; only the newest few
  pictures of the canvas stay in the history, so a long session does not fill the context with them;
* `look_reference` returns a **picture to the eye** — the model sees it as an image, and nothing in
  the tool language accepts an image as paint. There is no `paint_from(image)` to misuse.
* `describe_reference` and `sample_reference` return **words and numbers** — a 4×4 tone grid, the
  main colours, the sharpness and direction of an edge in one place — so the model has to rebuild
  the picture from what it knows, not transcribe it.
* `look` (its own canvas) is encouraged: the loop tells the model to look after every few strokes.
* the system prompt states the rule and asks for a `plan` before paint and a `critique` at the end.

The tools are deliberately coarse — six brushes, four loads, a stroke as a decision (place,
direction, tone, brush, load) — because that is the granularity a weak local model can be trusted
with. `wash` blocks in a mass in one call; `undo` makes a wrong decision cheap to take back.

## The tools

`stroke` · `wash` · `look` · `look_reference` · `describe_reference` · `sample_reference` ·
`measure_canvas` · `dry` · `new_layer` · `palette` · `undo` · `save_project` · `plan` · `critique`

Every tool answers JSON, and every failure is answered to the model as
`{"ok": false, "why": …, "next": …}` rather than raised — a model that gets an argument wrong learns
and goes on. Nothing a model can write in a call takes the session down: not a wrong name, not a
missing point, not arguments cut off by the context, not an exception inside the tool.

## Steering

The prompt box at the bottom works both ways:

* **queue for the next step** — the sentence is appended as a user message and read at the next step;
* **cut in now** — generation is stopped at the next streamed chunk and the sentence becomes the last
  thing the model reads, so “but add more clouds to the sky” lands before it finishes the sky.

## The sheet: canvas, ground, px/mm

Settings → *Session*:

* **Canvas, px** — the size of the sheet, in pixels (900×640 by default). It is what the model is told
  (`w`, `h` in its instructions, and `measure_canvas` answers in these coordinates), so a change means
  a new conversation too.
* **Ground (r, g, b)** — the colour of the bare sheet. A painter primes a canvas before starting; this
  is that priming, and the model is told it in its instructions (*“primed in rgb(150, 141, 126)”*). Nothing that has been painted shows it, so it is the colour of the paper the
  painting begins as: the tone that shows through a dry brush, the gaps the summary counts (*“share of
  bare ground”*), and what “unpainted” means to the model when it looks at its own canvas. The default
  `150, 141, 126` is a warm grey linen; `[240, 240, 235]` would be a bright primed white, `[60, 55, 50]`
  a dark toned ground that makes a light passage do the work.
* **px per mm** — the scale a brush width is measured against: with a bigger sheet, or fewer px/mm, the
  same brush covers a larger part of the picture.

The three are part of what a sheet *is* — the buffer, its priming and its scale are fixed when the
painting starts. Until recently changing them in Settings did nothing at all: the dialog wrote the file,
the backend restarted, and the sheet on screen (built when the window opened) was never rebuilt, so the
canvas stayed 900×640. Now a change to any of them is followed by the sheet it implies: a **blank**
sheet is replaced at once, and one **with paint on it** asks first — *start a new sheet* (the painting
is not kept unless you save it) or *keep this painting*, in which case the log says the new setting
applies from the next new sheet (Ctrl+N).

## Saving

* **Save canvas image** — a PNG of the sheet.
* **Save project** — a folder with `canvas.npz`, `journal.jsonl`, `canvas.png` and `project.json`
  (the strokes, the reference, the conversation). **Open project** puts it back and the model can
  continue exactly where it stopped.

## Benchmarking

```bash
./start.sh --benchmark tasks.json --out ~/bench/qwen3-vl
```

```json
[{"name": "harbour", "prompt": "a harbour at dusk", "steps": 60},
 {"name": "field", "prompt": "a winter field under a low sky", "steps": 60}]
```

Report (`report.md`) per run: steps, strokes, layers, share of bare ground left, mean L, seconds,
whether it finished. The report says what the model *did*; the pictures say whether it is any good —
open `canvas.png` in each run's folder.

## Tests

```bash
cd app
PYTHONPATH=.:tests python -m unittest discover -s tests
```

153 tests: the tool layer and the no-copying rule, the agent loop (tool answers, pictures, steering,
stop, project round-trip), GGUF→flags (dense, MoE, KV cache, localhost-only), the HTTP client against
a fake llama-server, `ServerManager` against a fake `llama-server` binary on disk (comes up, dies
while loading, goes away), the backend thread (a slow load never blocks the window; a second start
supersedes the first), and the window's wiring against a stub Qt (`tests/stubqt.py` — Qt itself needs
a display and a GL stack, which CI and containers do not have).

The backend is covered for the failure that started all of this: a foreign llama-server on the port
(refused before spawning), our child dying after the port looked free (not mistaken for ours), and a
failed backend (Send disabled, turn refused). The loop is covered from the failure side, over real HTTP
where it matters: a fake llama-server whose
template ignores `tools` and answers in prose until it is told the catalogue (then it paints), the same
server with native-only mode (it fails loudly), and the bug that made all of this invisible for a
release — the client yields the assembled tool calls *after* the chunk carrying `finish_reason`, so an
agent that breaks on the first `done` drops every call and paints nothing while every unit test passes.
The window's settings path is covered for the bug that made the canvas setting do nothing: a dialog
that changes the canvas size really rebuilds the sheet, a blank one at once, one with strokes only after
being asked, and a new ground or px/mm counts as a new sheet too.

Also: a model that answers in prose and never calls a
tool, a server that rejects `tool_choice: "required"`, calls written into the text, a `Stop` pressed
between turns, and the ways a turn can end (`finished`, `no tools`, `paused`, `no room`,
`budget`, `stopped`).

The context failure is covered from both ends: a fake llama-server that streams a `stroke` whose
arguments stop mid-object and reports `finish_reason: length` (the client must count it as incomplete
and hand over no call), and a session that *already* contains such a call, whose server answers `500
Failed to parse tool call arguments` to everything (the agent must clean the history, retry, and paint).
A third fake fills the window: it reports the prompt exactly as llama.cpp does, cuts the answer off
when there is no room for one, and the turn only paints once the agent has learned the real size,
dropped history and asked again — with an answer budget that fits in what is left. Plus the
announcement that is not a sign-off, the pause after three of them, and the `usage`/`timings`/refused-
`stream_options` paths of the client.
Alongside: a tool that gets a wrong name, a wrong argument and arguments that are not JSON, and the
sign-off that is not allowed to end a turn in which every call failed.

Two of those exist because of bugs that only show on a real desktop:

* the canvas used to be re-rendered from scratch every 400 ms whether or not the model had painted —
  a 900×640 render on the GUI thread, four times a second, which reads as a dead window. It now
  redraws only when the painting's revision counter moved, and the sheet is rendered under the same
  lock the painter holds, so a stroke in progress cannot be read half-written.
* the backend used to be started from the Settings slot, on the GUI thread, waiting up to 300 s for
  `/health`. It now starts on its own thread and reports through a signal.

## Limits, honestly

* The Qt window could not be run where it was written (no display, no libGL in the container): its
  wiring is tested against a stub, and the first real launches found the freeze and the crash this
  README describes — but a desktop can still hold layout or theme differences a stub cannot show.
* If the window ever disappears again, the traceback of every thread is in
  `app/.venv/paintbench-last-run.log` (`start.sh` keeps the last run's stderr; `faulthandler` is on).
* `llama-server` could not be started with a real model here either; the client, the flag planning
  and the process supervision are tested against fakes.
* `wash` is deliberately simple (parallel strokes, jittered ends) — it is a block-in, not a fill.
* The engine is single-threaded by default in the app (`cores=1`) so that the canvas can be
  snapshotted for undo at any moment. Pass more cores in `Painting(...)` if a sheet gets slow.
