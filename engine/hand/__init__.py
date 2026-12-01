"""The hand — a module beside the Brush engine (block 10, Den 27.11 00:55 +04 "Yes"): it guides a brush stroke the way a
person would.

The engine (`brush/`) calls the hand only through a hook, when it is switched on (`c.hand(…)` or the `hand.json` knob —
`live.py`, Rm-3), and works as before without it. Rm-1, Rm-2 — patching a finished journal:

    python3 -m hand.patch entry.jsonl output.jsonl [--force 0.15] [--human N] [--grain N] [--force-subject face=0.1]
                        [--without-wet] [--tape_band]

The hand guides strokes given by control points ("ctrl"), by raw points ("core", "points"), strokes with a pressure
profile, and the tools (palette knife, stylus, rag, scraper, knife — each has its own measure of force, `patch.MEASURE`);
the tape band goes under `--tape_band`; a jab and a set of lines ("lines") stay as they are. From Python: `hand.rewrite`,
`hand.rewrite_file`, `hand.remove_hand`.

`motion.py` — motion (throws, lever, pressure, the brush in the hand), `alive.py` — the state of the hand from stroke to
stroke, `patch.py` — a journal through the hand. (`brush/hand.py` is something else: the measure of stroke shape, Mn-2.)"""
from .motion import Human, Hand, to_points, intention                      # noqa: F401
from .alive import Livehand, State                                  # noqa: F401


def __getattr__(name):                 # patch — on first use: `python3 -m hand.patch` must not load it twice
    if name in ('rewrite', 'rewrite_file', 'remove_hand', 'FORCE', 'MEASURE', 'patch'):
        import importlib
        m_ = importlib.import_module('.patch', __name__)
        return m_ if name == 'patch' else getattr(m_, name)
    raise AttributeError(name)
