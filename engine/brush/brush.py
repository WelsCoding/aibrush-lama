"""The model of a brush and of a stroke, version 2.

A stroke is a transverse profile of the film a brush pulls along its path:

  leading hairs   stand every 2–3 px; under the tip of each one — a groove (a thin film),
  ridges          between the leading ones: the paint is denser here. A ridge is a carrier of paint: it has a
                  supply of its own, paint of its own, a drop of its own on its tip (what it carries and lays down);
  strands         of 3–7 ridges: a strand shares its length (when it comes off), its load, its tone, its lag.

The course of one stroke:
  1. the path: points -> spline -> an even step <= 0.5 px; pressure, speed, the angle of the brush with a lag;
  2. the make-up of the brush anew from the seed of the stroke: the leading hairs, the ridges, the strands;
  3. the touch of a ridge — when the pressure is above the threshold of its strand; the trace spreads out and the
     strands part as the pressure grows;
  4. carrying the paint (a step of 2 px, ridge by ridge): supply -> the drop on the tip -> the canvas; on wet, the
     paint lying there gets into the drop (its volume is taken off the canvas), mixes with the brush's own in K/S and
     is laid down further;
  5. the raster: the profile of the brush is sampled every 0.5 px across and laid onto a grid twice finer than the
     canvas (a 3x3 kernel), then the grid is folded 2x2 — the edge of a groove lands inside a pixel, with no beading
     on a slanted pass;
  6. the layer: the thickness paints (coverage grows smoothly with the thickness of the film), the wet paint under the
     stroke is partly taken off by the brush, partly mixed into the new film.

The code is split along the seams (the behaviour is the same, the names here are taken as before):
  numbers.py     the thresholds, shares and sizes of the model — the one place to edit them;
  tool.py        the Brush class: the preset, the load, the paint picked up; parsing a colour out of a call;
  path.py        the path and the gestures: path_with_pressure, gesture, the even step, the angle of the brush (1);
  strands.py     the make-up of the brush, the noise, the edge of the trace, the landing and the lift (steps 2, 3);
  pick.py        picking up paint: laying it out over the ridges, an uneven pick, veins, thin places;
  groove.py      the living groove: the supply at the tip of a hair, slipping past, sticking together — the
                 profile of the film along the pass (step 5);
  laying.py      put_stroke: carrying the paint, the raster, writing it into the layer (steps 4–6).
What a stroke can do and where everything came from — README.md, the section on what a stroke can do; the history of
the shifts is in git.
"""

from .numbers import (  # noqa: F401
    _A_PRESSURE, _SIDE, _SIDE_PICK, _SIDE_ONE, _SIDE_SHIFT, _LENGTHS_FLAT, _SHARES, _DRIFT, _BREATHES, _VEIN_SPOTS,
    _BEHIND_EDGE, _GAP_MIN, _TIP, _BASKETS, _EDGE_ONE, _EDGE_NARROW, _RIM, _CIRCLE2, _SOFT_RUB, _SOFTNESS,
    _FERRULE, _LAG_GR, _OVERLOAD, _FLAT, _PAD, _PAD_0, _PAD_STROKE_T, _HALF_GROOVE, _FIELD, _ACROSS,
    _THRESHOLD_RUB, _LANDING, _LAYER_PRESSURE, _GRIP, _TAU, _TONE_STROKE_T, _ANGLE, _STROKE_T_RUB, _STEP_PATH, _TAPE_STEP, _HATCHLINE,
    _HATCHLINE_ONE, _CORE)
from .tool import (  # noqa: F401
    _number, Brush, LOADS, scale_thickness, parse_color)
from .path import (  # noqa: F401
    _window, _axial, _path, _hermite, GESTURES, gesture, path_with_pressure, pressure_along, profile_pressure, sections_touches, polyline, jab)
from .strands import (  # noqa: F401
    _Composition, _edge_ridge, _window_along, _landing, _composition, _noise)
from .pick import (  # noqa: F401
    _veins_along_spot, _pick, _layout, _hatchline)
from .laying import (  # noqa: F401
    _splashes2, _box, _blur, put_stroke)
