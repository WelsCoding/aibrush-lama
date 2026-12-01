"""Background QThread worker for autonomous LLM painting with live steering."""

import json
import queue
from typing import Any, Dict, List, Optional

from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from .llama_backend import LlamaServerManager
from .painting_tools import PaintingStudio, get_openai_tools_schema


SYSTEM_PROMPT = """You are an oil painter using the aibrush digital oil-painting engine.
You paint on a canvas using normalized coordinates (x from 0.0 left to 1.0 right, y from 0.0 top to 1.0 bottom).

Artistic principles:
1. Look and decide first, then paint. Plan your composition: background wash, mid-ground forms, foreground details, and highlights.
2. Never copy pixels from any reference image. Use `look_at_reference` only to understand the subject, mood, lighting, and composition, then paint expressively from your own artistic decisions.
3. Use `paint_wash` for broad sky/ground/background underpainting, `paint_strokes_batch` or `paint_stroke` for expressive brushwork, `dab_texture` for foliage/clouds/grass, `blend_area` for soft transitions, and `look_at_canvas` regularly to judge your progress by eye.
4. Explain your artistic reasoning briefly as you work.
5. When satisfied, call `finish_painting`.
"""


def pil_to_qimage(pil_img: Image.Image) -> QImage:
    rgb = pil_img.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
    return qimg.copy()


class PaintingAgentWorker(QThread):
    verbal_output = pyqtSignal(str)
    canvas_updated = pyqtSignal(QImage)
    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    finished_painting = pyqtSignal()

    def __init__(
        self,
        server: LlamaServerManager,
        studio: PaintingStudio,
        messages: Optional[List[Dict[str, Any]]] = None,
    ):
        super().__init__()
        self.server = server
        self.studio = studio
        self.messages: List[Dict[str, Any]] = (
            messages if messages is not None else [{"role": "system", "content": SYSTEM_PROMPT}]
        )
        self.prompt_queue: "queue.Queue[str]" = queue.Queue()
        self._stop_requested = False
        self._paused = False

    def enqueue_prompt(self, text: str) -> None:
        self.prompt_queue.put(text)

    def request_stop(self) -> None:
        self._stop_requested = True

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def run(self) -> None:
        tools = get_openai_tools_schema()
        self.status_changed.emit("Running")

        try:
            while not self._stop_requested and not self.studio.finished:
                if self._paused:
                    self.status_changed.emit("Paused")
                    self.msleep(200)
                    continue

                # Drain any user steering prompts
                while not self.prompt_queue.empty():
                    user_msg = self.prompt_queue.get_nowait()
                    self.messages.append({"role": "user", "content": user_msg})
                    self.verbal_output.emit(f"\n[User]: {user_msg}\n")

                # If no user message yet, wait for one
                if len(self.messages) <= 1:
                    self.status_changed.emit("Waiting for prompt")
                    self.msleep(200)
                    continue

                self.status_changed.emit("Thinking...")
                resp = self.server.chat_completion(self.messages, tools=tools)
                choice = resp["choices"][0]
                msg = choice["message"]

                reasoning = msg.get("reasoning_content")
                if reasoning:
                    self.verbal_output.emit(f"[Reasoning]\n{reasoning}\n")

                content = msg.get("content")
                if content:
                    self.verbal_output.emit(f"[LLM]: {content}\n")

                self.messages.append(msg)

                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    # Model finished its turn without tool calls; wait for next user prompt
                    self.status_changed.emit("Idle (waiting for prompt)")
                    while self.prompt_queue.empty() and not self._stop_requested:
                        self.msleep(200)
                    continue

                for tc in tool_calls:
                    if self._stop_requested:
                        break
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"].get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        args = {}

                    self.verbal_output.emit(f"[Tool: {fn_name}] {json.dumps(args)[:180]}\n")
                    result_text, img_b64 = self.studio.execute_tool(fn_name, args)

                    # Update canvas preview in real time
                    self.canvas_updated.emit(pil_to_qimage(self.studio.get_canvas_pil()))

                    if img_b64:
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": [
                                {"type": "text", "text": result_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                                },
                            ],
                        })
                    else:
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": result_text,
                        })

                if self.studio.finished:
                    self.verbal_output.emit(f"\n[Finished]: {self.studio.finish_summary}\n")
                    self.finished_painting.emit()
                    break

        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.status_changed.emit("Stopped")
