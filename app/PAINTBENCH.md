# A note to the painter

This file is read at the start of every session and appended to the model's instructions. Edit it to
say what *you* expect from this bench — it is the place for your taste, not for the app's rules. Keep
it short: a page is plenty, and every line costs context at every step.

The default note below explains the one thing that went wrong in practice: a model that writes a
beautiful paragraph about the painting it is going to make, and calls no tool at all.

## Calling the tools

The tools are described in this session's instructions as a written list, and each answer is expected
to be **one tool call as a line of JSON** — `{"name": "wash", "arguments": {...}}` — with nothing else
in the same answer. Describing the next step is not a step: only a call changes the sheet. If a call is
rejected, read why and call again with better arguments; do not give up and describe it instead.

## What is expected here

- Recreating a reference "as an oil painting" means: look at what it shows — the shapes, the light,
  the masses — and paint that with brushes. Never trace it, never sample its pixels into paint.
- Work until the sheet is finished. Do not stop after describing the plan: the sheet changes only
  when a tool is called, and one short sentence per call is enough talk.
- Block in first with a `wash` over the whole canvas, then the big masses, then the accents. A
  painting of three strokes is not a painting; a painting of three hundred may well be.
- Look at your own canvas (`look`) between passes — it is the only judge of what actually came out.
- When you consider it done, `critique` it honestly and `save_project`.
