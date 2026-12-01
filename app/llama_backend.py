"""llama.cpp backend manager using llama-server (localhost-only, CORS restricted)."""

import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from .gguf_inspector import GGUFInfo, inspect_gguf


@dataclass
class LlamaConfig:
    llama_bin_dir: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    draft_model_path: str = ""
    host: str = "127.0.0.1"
    port: int = 8089
    ctx_size: int = 8192
    temperature: float = 0.7
    auto_tune_gguf: bool = True
    extra_args: str = ""


class LlamaServerManager:
    """Manages a local llama-server subprocess and its HTTP API."""

    def __init__(self, config: LlamaConfig):
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self.gguf_info: Optional[GGUFInfo] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, log_callback=None) -> None:
        if self.is_running():
            return

        server_bin = os.path.join(self.config.llama_bin_dir, "llama-server")
        if not os.path.isfile(server_bin):
            raise FileNotFoundError(
                f"llama-server binary not found at: {server_bin}"
            )
        if not os.path.isfile(self.config.model_path):
            raise FileNotFoundError(
                f"Model GGUF not found at: {self.config.model_path}"
            )

        cmd = [
            server_bin,
            "--model",
            self.config.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.config.port),
            # Restrict CORS origins to localhost only
            "--cors-allow-origin",
            "http://localhost",
        ]

        if self.config.mmproj_path and os.path.isfile(self.config.mmproj_path):
            cmd.extend(["--mmproj", self.config.mmproj_path])

        has_draft = bool(
            self.config.draft_model_path
            and os.path.isfile(self.config.draft_model_path)
        )
        if has_draft:
            cmd.extend(["--model-draft", self.config.draft_model_path])

        if self.config.auto_tune_gguf:
            try:
                self.gguf_info = inspect_gguf(self.config.model_path)
                flags = self.gguf_info.recommend_llama_flags(
                    has_draft_model=has_draft,
                    requested_ctx=self.config.ctx_size,
                )
                cmd.extend(flags)
                if log_callback:
                    log_callback(f"[GGUF Inspector]\n{self.gguf_info.summary()}")
                    log_callback(f"[llama-server flags] {' '.join(flags)}")
            except Exception as exc:
                if log_callback:
                    log_callback(f"[GGUF Inspector warning] {exc}")
                cmd.extend(["--ctx-size", str(self.config.ctx_size)])
        else:
            cmd.extend(["--ctx-size", str(self.config.ctx_size)])

        if self.config.extra_args.strip():
            cmd.extend(self.config.extra_args.strip().split())

        if log_callback:
            log_callback(f"[Starting llama-server] {' '.join(cmd)}")

        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Wait for /health to respond
        deadline = time.time() + 120.0
        while time.time() < deadline:
            if not self.is_running():
                out = ""
                if self.process and self.process.stdout:
                    out = self.process.stdout.read()
                raise RuntimeError(
                    f"llama-server exited prematurely (code={self.process.returncode}):\n{out[-2000:]}"
                )
            try:
                resp = requests.get(f"{self.base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") in ("ok", "no slot available", None):
                        if log_callback:
                            log_callback("[llama-server] Ready.")
                        return
            except requests.RequestException:
                pass
            time.sleep(0.5)

        self.stop()
        raise TimeoutError("Timed out waiting for llama-server to become healthy.")

    def stop(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.process = None

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": (
                temperature if temperature is not None else self.config.temperature
            ),
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()
