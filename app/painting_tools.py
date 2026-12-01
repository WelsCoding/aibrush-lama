"""LLM-friendly oil painting tools built on top of the aibrush engine.

Designed specifically for local Vision-LLMs:
- Uses normalized [0.0, 1.0] coordinates for intuitive spatial reasoning.
- Never samples or copies pixels from the reference image.
- Provides high-level artistic primitives (wash, stroke, batch strokes, dab texture, blend, scrape).
"""

import base64
import io
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

# Ensure engine/ is importable
_ENGINE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "engine"))
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from brush import Brush, Canvas, Paint, color, path_with_pressure  # noqa: E402


PRESET_MAP = {
    "round": "круглая.json",
    "flat": "плоская.json",
    "flat_narrow": "плоская_узкая.json",
    "soft": "мягкая.json",
    "fan": "веерная.json",
    "liner": "лайнер.json",
    "palette_knife": "мастихин.json",
    "dry": "сухая.json",
    "ragged": "растрёпанная.json",
}

PRESETS_DIR = os.path.join(_ENGINE_DIR, "presets")


def _parse_color(color_hex: str):
    c = color_hex.strip()
    if not c.startswith("#"):
        c = "#" + c
    if len(c) != 7:
        c = "#808080"
    return color(c)


class PaintingStudio:
    """Manages the aibrush Canvas, brushes, reference image (view-only), and tool execution."""

    def __init__(self, width: int = 800, height: int = 600, background: str = "#f5f0e6"):
        self.width = width
        self.height = height
        self.background = background
        self.canvas = Canvas(width, height, ground=background)
        self.reference_image_path: Optional[str] = None
        self.action_history: List[Dict[str, Any]] = []
        self._brush_cache: Dict[Tuple[str, int], Brush] = {}
        self.finished = False
        self.finish_summary = ""

    def reset(self, width: Optional[int] = None, height: Optional[int] = None) -> None:
        if width is not None:
            self.width = width
        if height is not None:
            self.height = height
        self.canvas = Canvas(self.width, self.height, ground=self.background)
        self.action_history.clear()
        self._brush_cache.clear()
        self.finished = False
        self.finish_summary = ""

    def set_reference_image(self, path: Optional[str]) -> None:
        self.reference_image_path = path

    def _get_brush(self, preset_name: str, width_px: int) -> Brush:
        name = preset_name if preset_name in PRESET_MAP else "round"
        w = max(2, min(200, int(width_px)))
        key = (name, w)
        if key not in self._brush_cache:
            preset_file = os.path.join(PRESETS_DIR, PRESET_MAP[name])
            if os.path.isfile(preset_file):
                self._brush_cache[key] = Brush.from_preset(preset_file, width=w)
            else:
                self._brush_cache[key] = Brush(width=w)
        return self._brush_cache[key]

    def _norm_to_px(self, x: float, y: float) -> Tuple[float, float]:
        px = max(0.0, min(1.0, float(x))) * self.width
        py = max(0.0, min(1.0, float(y))) * self.height
        return (px, py)

    def get_canvas_pil(self) -> Image.Image:
        """Render the current canvas to a PIL RGB Image."""
        arr = self.canvas.to_srgb()
        return Image.fromarray(arr, mode="RGB")

    def get_canvas_base64(self) -> str:
        """Return the current canvas as a base64-encoded PNG string."""
        img = self.get_canvas_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def get_reference_base64(self) -> Optional[str]:
        """Return the reference image as base64 PNG (for visual inspection only)."""
        if not self.reference_image_path or not os.path.isfile(self.reference_image_path):
            return None
        with Image.open(self.reference_image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((1024, 1024))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

    def save_canvas_png(self, path: str) -> None:
        self.get_canvas_pil().save(path, format="PNG")

    # ------------------------------------------------------------------
    # LLM Tool Implementations
    # ------------------------------------------------------------------

    def paint_wash(
        self,
        color_hex: str,
        x: float = 0.0,
        y: float = 0.0,
        width: float = 1.0,
        height: float = 1.0,
        opacity: float = 0.5,
    ) -> str:
        """Lay down a broad underpainting wash over a normalized rectangular region."""
        self.action_history.append({
            "tool": "paint_wash",
            "args": {
                "color_hex": color_hex,
                "x": x, "y": y, "width": width, "height": height,
                "opacity": opacity,
            },
        })
        c = _parse_color(color_hex)
        paint = Paint(c, load=max(0.15, min(0.9, float(opacity))))
        brush = self._get_brush("soft", max(40, int(min(self.width, self.height) * 0.12)))

        x0 = max(0.0, min(1.0, float(x)))
        y0 = max(0.0, min(1.0, float(y)))
        x1 = max(x0 + 0.02, min(1.0, x0 + float(width)))
        y1 = max(y0 + 0.02, min(1.0, y0 + float(height)))

        steps = max(3, int((y1 - y0) * 12))
        for i in range(steps):
            ty = y0 + (y1 - y0) * (i + 0.5) / steps
            p0 = self._norm_to_px(x0, ty)
            p1 = self._norm_to_px(x1, ty)
            pts = path_with_pressure([p0, p1], pressure=0.55)
            self.canvas.stroke(brush, pts, paint)

        return f"Painted wash {color_hex} over ({x0:.2f}, {y0:.2f}) -> ({x1:.2f}, {y1:.2f})."

    def paint_stroke(
        self,
        points: List[List[float]],
        color_hex: str,
        brush_preset: str = "round",
        width_px: int = 24,
        pressure: float = 0.65,
        load: float = 0.75,
    ) -> str:
        """Paint a single expressive brush stroke along normalized [x, y] points."""
        if not points or len(points) < 2:
            return "Error: points must contain at least 2 [x, y] coordinates."

        self.action_history.append({
            "tool": "paint_stroke",
            "args": {
                "points": points,
                "color_hex": color_hex,
                "brush_preset": brush_preset,
                "width_px": width_px,
                "pressure": pressure,
                "load": load,
            },
        })

        px_pts = [self._norm_to_px(p[0], p[1]) for p in points if len(p) >= 2]
        if len(px_pts) < 2:
            return "Error: invalid points."

        brush = self._get_brush(brush_preset, width_px)
        paint = Paint(_parse_color(color_hex), load=max(0.1, min(1.0, float(load))))
        pts = path_with_pressure(px_pts, pressure=max(0.1, min(1.0, float(pressure))))
        self.canvas.stroke(brush, pts, paint)
        return f"Painted {brush_preset} stroke ({width_px}px, {color_hex}) with {len(px_pts)} points."

    def paint_strokes_batch(self, strokes: List[Dict[str, Any]]) -> str:
        """Paint multiple strokes in a single tool call."""
        count = 0
        for s in strokes[:25]:
            pts = s.get("points", [])
            if len(pts) < 2:
                continue
            self.paint_stroke(
                points=pts,
                color_hex=s.get("color_hex", "#333333"),
                brush_preset=s.get("brush_preset", "round"),
                width_px=s.get("width_px", 20),
                pressure=s.get("pressure", 0.65),
                load=s.get("load", 0.75),
            )
            count += 1
        return f"Painted batch of {count} strokes."

    def dab_texture(
        self,
        center_x: float,
        center_y: float,
        radius: float,
        color_hex: str,
        count: int = 12,
        brush_preset: str = "ragged",
        width_px: int = 18,
    ) -> str:
        """Scatter natural dabs/touches around a center point (foliage, clouds, grass, sparkles)."""
        self.action_history.append({
            "tool": "dab_texture",
            "args": {
                "center_x": center_x, "center_y": center_y,
                "radius": radius, "color_hex": color_hex,
                "count": count, "brush_preset": brush_preset,
                "width_px": width_px,
            },
        })
        brush = self._get_brush(brush_preset, width_px)
        paint = Paint(_parse_color(color_hex), load=0.7)
        n = max(1, min(40, int(count)))
        rad = max(0.01, min(0.5, float(radius)))

        for _ in range(n):
            ang = random.uniform(0, 2 * math.pi)
            r = random.uniform(0, rad)
            x0 = center_x + r * math.cos(ang)
            y0 = center_y + r * math.sin(ang)
            dx = random.uniform(-0.02, 0.02)
            dy = random.uniform(-0.02, 0.02)
            p0 = self._norm_to_px(x0, y0)
            p1 = self._norm_to_px(x0 + dx, y0 + dy)
            pts = path_with_pressure([p0, p1], pressure=random.uniform(0.4, 0.8))
            self.canvas.stroke(brush, pts, paint)

        return f"Dabbed {n} {brush_preset} touches around ({center_x:.2f}, {center_y:.2f})."

    def blend_area(
        self,
        x: float,
        y: float,
        radius: float = 0.08,
        strength: float = 0.5,
    ) -> str:
        """Soften and blend wet paint in an area using a clean soft brush."""
        self.action_history.append({
            "tool": "blend_area",
            "args": {"x": x, "y": y, "radius": radius, "strength": strength},
        })
        w_px = max(16, int(min(self.width, self.height) * max(0.02, min(0.3, radius))))
        brush = self._get_brush("soft", w_px)
        paint = Paint(_parse_color("#808080"), load=0.0)
        p0 = self._norm_to_px(x - radius * 0.4, y)
        p1 = self._norm_to_px(x + radius * 0.4, y)
        pts = path_with_pressure([p0, p1], pressure=max(0.2, min(0.9, strength)))
        self.canvas.stroke(brush, pts, paint)
        return f"Blended area around ({x:.2f}, {y:.2f})."

    def scrape_area(
        self,
        points: List[List[float]],
        width_px: int = 30,
        pressure: float = 0.7,
    ) -> str:
        """Scrape/lift paint along a path using a palette knife."""
        if not points or len(points) < 2:
            return "Error: points must contain at least 2 [x, y] coordinates."
        self.action_history.append({
            "tool": "scrape_area",
            "args": {"points": points, "width_px": width_px, "pressure": pressure},
        })
        px_pts = [self._norm_to_px(p[0], p[1]) for p in points if len(p) >= 2]
        brush = self._get_brush("palette_knife", width_px)
        paint = Paint(_parse_color("#ffffff"), load=0.0)
        pts = path_with_pressure(px_pts, pressure=max(0.2, min(1.0, pressure)))
        self.canvas.stroke(brush, pts, paint)
        return f"Scraped with palette knife along {len(px_pts)} points."

    def execute_tool(self, name: str, args: Dict[str, Any]) -> Tuple[str, Optional[str]]:
        """Execute a tool by name. Returns (text_result, optional_base64_image)."""
        if name == "paint_wash":
            return self.paint_wash(**args), None
        elif name == "paint_stroke":
            return self.paint_stroke(**args), None
        elif name == "paint_strokes_batch":
            return self.paint_strokes_batch(**args), None
        elif name == "dab_texture":
            return self.dab_texture(**args), None
        elif name == "blend_area":
            return self.blend_area(**args), None
        elif name == "scrape_area":
            return self.scrape_area(**args), None
        elif name == "look_at_canvas":
            return "Here is the current painting canvas.", self.get_canvas_base64()
        elif name == "look_at_reference":
            ref_b64 = self.get_reference_base64()
            if ref_b64 is None:
                return "No reference image is loaded. Paint from your imagination and the user's prompt.", None
            return "Here is the reference image (for visual inspiration only — do not copy pixels).", ref_b64
        elif name == "finish_painting":
            self.finished = True
            self.finish_summary = args.get("summary", "Painting completed.")
            return f"Painting finished: {self.finish_summary}", None
        else:
            return f"Unknown tool: {name}", None


def get_openai_tools_schema() -> List[Dict[str, Any]]:
    """Return OpenAI-compatible tool definitions for llama-server."""
    return [
        {
            "type": "function",
            "function": {
                "name": "paint_wash",
                "description": "Lay down a broad underpainting wash or atmospheric block-in over a normalized [0..1] rectangular region.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "color_hex": {"type": "string", "description": "Hex color like '#4a7ba7'"},
                        "x": {"type": "number", "description": "Left edge [0.0..1.0]"},
                        "y": {"type": "number", "description": "Top edge [0.0..1.0]"},
                        "width": {"type": "number", "description": "Width [0.0..1.0]"},
                        "height": {"type": "number", "description": "Height [0.0..1.0]"},
                        "opacity": {"type": "number", "description": "Paint load/opacity [0.15..0.9]"},
                    },
                    "required": ["color_hex", "x", "y", "width", "height"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "paint_stroke",
                "description": "Paint a single expressive oil brush stroke along normalized [x, y] points.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "points": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                            "description": "List of [x, y] normalized coordinates in [0.0..1.0]",
                        },
                        "color_hex": {"type": "string", "description": "Hex color like '#d4a359'"},
                        "brush_preset": {
                            "type": "string",
                            "enum": list(PRESET_MAP.keys()),
                            "description": "Brush preset name",
                        },
                        "width_px": {"type": "integer", "description": "Brush width in pixels (4..150)"},
                        "pressure": {"type": "number", "description": "Brush pressure [0.1..1.0]"},
                        "load": {"type": "number", "description": "Paint load [0.1..1.0]"},
                    },
                    "required": ["points", "color_hex"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "paint_strokes_batch",
                "description": "Paint multiple brush strokes in one call (up to 25 strokes).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "strokes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                                    "color_hex": {"type": "string"},
                                    "brush_preset": {"type": "string", "enum": list(PRESET_MAP.keys())},
                                    "width_px": {"type": "integer"},
                                    "pressure": {"type": "number"},
                                },
                                "required": ["points", "color_hex"],
                            },
                        }
                    },
                    "required": ["strokes"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dab_texture",
                "description": "Scatter natural dabs/touches around a center point (foliage, clouds, grass, water sparkles).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "center_x": {"type": "number"},
                        "center_y": {"type": "number"},
                        "radius": {"type": "number"},
                        "color_hex": {"type": "string"},
                        "count": {"type": "integer"},
                        "brush_preset": {"type": "string", "enum": list(PRESET_MAP.keys())},
                        "width_px": {"type": "integer"},
                    },
                    "required": ["center_x", "center_y", "radius", "color_hex"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "blend_area",
                "description": "Soften and blend wet paint in an area on the canvas.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "radius": {"type": "number"},
                        "strength": {"type": "number"},
                    },
                    "required": ["x", "y"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "scrape_area",
                "description": "Scrape/lift paint along a path using a palette knife.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "width_px": {"type": "integer"},
                        "pressure": {"type": "number"},
                    },
                    "required": ["points"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "look_at_canvas",
                "description": "Inspect your current painting canvas visually.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "look_at_reference",
                "description": "Inspect the reference image visually (if one is loaded).",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish_painting",
                "description": "Call this when the painting is complete.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Brief summary of the completed painting."}
                    },
                    "required": ["summary"],
                },
            },
        },
    ]
