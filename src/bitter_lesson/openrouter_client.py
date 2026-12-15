"""Generic, standalone OpenRouter client for reproducible multimodal image segmentation.

Requires zero external HTTP libraries (pure Python stdlib + OpenCV) and stores or prints zero secrets.
API keys are resolved only from explicit arguments, environment variables (OPENROUTER_API_KEY),
or a user-supplied/local .env file excluded from version control.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .registry import resolve_repo_root

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai"
DEFAULT_HTTP_REFERER = "https://github.com/larry-york/bitter-lesson-plant-seg"
DEFAULT_APP_TITLE = "bitter-lesson-plant-seg"


def _parse_env_file(env_path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        parsed[key.strip()] = val
    return parsed


def load_openrouter_api_key(
    api_key: str | None = None,
    env_file: Path | str | None = None,
) -> str:
    """Resolve OPENROUTER_API_KEY from arg -> os.environ -> .env without ever echoing secrets."""
    if api_key and api_key.strip():
        return api_key.strip()

    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_val:
        return env_val

    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(Path(env_file).expanduser().resolve())
    candidates.append(resolve_repo_root() / ".env")
    candidates.append(Path.cwd().resolve() / ".env")

    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        kv = _parse_env_file(path)
        key = kv.get("OPENROUTER_API_KEY", "").strip()
        if key and key != "your_openrouter_api_key_here":
            return key

    raise RuntimeError(
        "OPENROUTER_API_KEY is not set. Export OPENROUTER_API_KEY in your shell or create "
        "a local .env file from .env.example (or pass --cache-only to evaluate existing outputs offline)."
    )


def encode_image_data_uri(
    img_bgr: np.ndarray,
    is_mask: bool = False,
    max_dim: int | None = None,
    jpeg_quality: int = 96,
) -> str:
    """Encode an OpenCV BGR image or label mask as a base64 data URI."""
    arr = img_bgr
    if max_dim is not None and max(arr.shape[:2]) > max_dim:
        h, w = arr.shape[:2]
        scale = max_dim / float(max(h, w))
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
        arr = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)

    ext = ".png" if is_mask else ".jpg"
    params: list[int] = [] if is_mask else [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    ok, buf = cv2.imencode(ext, arr, params)
    if not ok:
        raise RuntimeError("cv2.imencode failed when preparing OpenRouter payload")
    mime = "image/png" if is_mask else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def _decode_data_uri(uri: str) -> tuple[str, bytes] | None:
    m = re.match(r"^data:([^;]+);base64,(.+)$", uri.strip(), flags=re.DOTALL)
    if not m:
        return None
    return m.group(1).lower(), base64.b64decode(m.group(2))


def _bytes_to_mime_hint(img_bytes: bytes) -> str:
    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if img_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _sanitize_for_error(obj: Any) -> Any:
    if isinstance(obj, str):
        return f"<str len={len(obj)}>" if len(obj) > 160 else obj
    if isinstance(obj, list):
        return [_sanitize_for_error(x) for x in obj[:6]]
    if isinstance(obj, dict):
        return {k: _sanitize_for_error(v) for k, v in obj.items()}
    return obj


def extract_image_and_text(resp: dict[str, Any]) -> tuple[str, bytes, str]:
    """Extract generated image bytes, MIME type, and companion text from an OpenRouter chat response."""
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter response has no choices: {_sanitize_for_error(resp)}")
    msg = choices[0].get("message") or {}

    text_parts: list[str] = []
    raw_content = msg.get("content")
    if isinstance(raw_content, str) and raw_content.strip():
        text_parts.append(raw_content.strip())

    # 1. message.images list
    for item in msg.get("images") or []:
        if isinstance(item, str):
            dec = _decode_data_uri(item)
            if dec:
                return dec[0], dec[1], "\n".join(text_parts)
        elif isinstance(item, dict):
            url = (item.get("image_url") or {}).get("url") if isinstance(item.get("image_url"), dict) else None
            url = url or item.get("url")
            if isinstance(url, str):
                dec = _decode_data_uri(url)
                if dec:
                    return dec[0], dec[1], "\n".join(text_parts)
            b64 = item.get("b64_json") or item.get("data")
            if isinstance(b64, str):
                raw_bytes = base64.b64decode(b64)
                return item.get("mime_type") or _bytes_to_mime_hint(raw_bytes), raw_bytes, "\n".join(text_parts)

    # 2. structured content parts list
    if isinstance(raw_content, list):
        for part in raw_content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"].strip())
            elif ptype in ("image_url", "image", "output_image"):
                url = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else None
                url = url or part.get("url")
                if isinstance(url, str):
                    dec = _decode_data_uri(url)
                    if dec:
                        return dec[0], dec[1], "\n".join(text_parts)
                b64 = part.get("b64_json") or part.get("data")
                if not b64 and isinstance(part.get("source"), dict):
                    b64 = part["source"].get("data")
                if isinstance(b64, str):
                    raw_bytes = base64.b64decode(b64)
                    return part.get("mime_type") or _bytes_to_mime_hint(raw_bytes), raw_bytes, "\n".join(text_parts)

    # 3. inline data URI inside markdown text
    if isinstance(raw_content, str):
        m = re.search(r"data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)", raw_content)
        if m:
            raw_bytes = base64.b64decode(m.group(2))
            return m.group(1).lower(), raw_bytes, raw_content[: m.start()].strip()

    raise RuntimeError(f"OpenRouter response contained no generated image: {_sanitize_for_error(resp)}")


class OpenRouterImageClient:
    """Reusable OpenRouter chat-completions client with caching, telemetry, and offline cache-only mode."""

    def __init__(
        self,
        api_key: str | None = None,
        env_file: Path | str | None = None,
        cache_only: bool = False,
        base_url: str | None = None,
        http_referer: str | None = None,
        app_title: str | None = None,
    ) -> None:
        self.cache_only = cache_only
        self._api_key = None if cache_only else load_openrouter_api_key(api_key=api_key, env_file=env_file)
        self.base_url = (base_url or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_OPENROUTER_BASE_URL).rstrip("/")
        self.http_referer = http_referer or os.environ.get("OPENROUTER_HTTP_REFERER") or DEFAULT_HTTP_REFERER
        self.app_title = app_title or os.environ.get("OPENROUTER_APP_TITLE") or DEFAULT_APP_TITLE

    def _headers(self) -> dict[str, str]:
        if not self._api_key:
            raise RuntimeError("No API key initialized for live OpenRouter request")
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.http_referer,
            "X-OpenRouter-Title": self.app_title,
        }

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: int = 180,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
                return resp.status, (json.loads(raw_text) if raw_text else {})
        except urllib.error.HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(err_body)
            except json.JSONDecodeError:
                parsed = {"raw_error": err_body}
            return err.code, parsed

    def fetch_key_usage_snapshot(self) -> dict[str, Any] | None:
        """Query numeric API key usage counters without returning or logging secrets."""
        if self.cache_only or not self._api_key:
            return None
        status, body = self.request_json("GET", "/api/v1/key", timeout=30)
        if status != 200:
            return {"http_status": status}
        data = body.get("data", body)
        return {
            "usage": data.get("usage"),
            "usage_daily": data.get("usage_daily"),
            "usage_weekly": data.get("usage_weekly"),
            "usage_monthly": data.get("usage_monthly"),
            "limit": data.get("limit"),
            "limit_remaining": data.get("limit_remaining"),
            "is_free_tier": data.get("is_free_tier"),
        }

    def fetch_generation_cost(self, generation_id: str) -> float | None:
        if not generation_id or self.cache_only:
            return None
        encoded = urllib.parse.quote(generation_id, safe="")
        for attempt in range(4):
            status, body = self.request_json("GET", f"/api/v1/generation?id={encoded}", timeout=30)
            data = body.get("data") if isinstance(body, dict) else None
            if status == 200 and isinstance(data, dict) and data.get("total_cost") is not None:
                return float(data["total_cost"])
            if attempt < 3:
                time.sleep(2.5)
        return None

    def generate_segmentation_image(
        self,
        content_parts: list[dict[str, Any]],
        cache_path: Path,
        model_id: str = "google/gemini-nano-banana-3",
        aspect_ratio: str = "1:1",
        image_size: str = "1K",
        force: bool = False,
        max_retries: int = 3,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run or load cached OpenRouter image generation and record sanitized telemetry."""
        telem_path = cache_path.with_suffix(".telem.json")
        if not force and cache_path.is_file() and cache_path.stat().st_size > 10000:
            cached_bgr = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
            if cached_bgr is not None:
                if telem_path.is_file():
                    return cached_bgr, json.loads(telem_path.read_text(encoding="utf-8"))
                return cached_bgr, {
                    "generation_id": "cached",
                    "model_id": model_id,
                    "latency_s": 0.0,
                    "mime_type": "image/jpeg",
                    "native_width": int(cached_bgr.shape[1]),
                    "native_height": int(cached_bgr.shape[0]),
                    "file_bytes": cache_path.stat().st_size,
                    "cost_usd": 0.0,
                    "cached": True,
                }

        if self.cache_only:
            raise FileNotFoundError(
                f"Missing cached prediction at {cache_path} while running in --cache-only offline mode."
            )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": model_id,
            "modalities": ["image", "text"],
            "image_config": {"aspect_ratio": aspect_ratio, "image_size": image_size},
            "usage": {"include": True},
            "messages": [{"role": "user", "content": content_parts}],
        }

        t0 = time.monotonic()
        last_err: Any = None
        resp: dict[str, Any] = {}
        for attempt in range(max_retries):
            status, resp = self.request_json("POST", "/api/v1/chat/completions", payload=payload, timeout=180)
            if status == 200:
                break
            last_err = (status, resp)
            if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise RuntimeError(f"OpenRouter HTTP {status}: {json.dumps(_sanitize_for_error(resp))[:500]}")
        else:
            raise RuntimeError(f"OpenRouter call failed after retries: {last_err}")

        latency_s = time.monotonic() - t0
        mime, img_bytes, text_out = extract_image_and_text(resp)
        cache_path.write_bytes(img_bytes)
        out_bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if out_bgr is None:
            raise RuntimeError(f"Failed decoding generated image saved at {cache_path}")

        gen_id = str(resp.get("id") or "")
        usage = resp.get("usage") or {}
        cost_usd = usage.get("cost")
        if cost_usd is None and gen_id:
            cost_usd = self.fetch_generation_cost(gen_id)

        telem: dict[str, Any] = {
            "generation_id": gen_id,
            "model_id": model_id,
            "latency_s": round(latency_s, 3),
            "mime_type": mime,
            "native_width": int(out_bgr.shape[1]),
            "native_height": int(out_bgr.shape[0]),
            "file_bytes": len(img_bytes),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost_usd": float(cost_usd or 0.0),
        }
        if text_out:
            telem["assistant_text"] = text_out
        telem_path.write_text(json.dumps(telem, indent=2) + "\n", encoding="utf-8")
        return out_bgr, telem
