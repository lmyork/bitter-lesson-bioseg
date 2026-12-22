"""Provider clients (design §4.4): fal queue API and OpenRouter /api/v1/images, with
  - a cache keyed on model, endpoint, input SHA-256, prompt SHA-256, settings and draw number;
  - one spending ledger across providers that counts calls in flight and stops at the caps;
  - retries for transport errors only (timeouts, 429, 5xx; at most 2); a content refusal is a result;
  - a call log with request ID, timestamps, settings sent and dropped, returned bytes facts, cost, latency.
API keys are read from the environment or an env file and are never logged or written."""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import config as C
from .models import BY_TAG, Model, body
from .readout import decode_bytes, sniff

TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
MAX_RETRIES = 2


def load_keys(env_file: Path | None = None) -> dict[str, str]:
    names = ("FAL_KEY", *C.OPENROUTER_KEY_VARS)
    keys = {k: os.environ.get(k, "") for k in names}
    files = [Path(env_file)] if env_file else []
    files += [f for f in (C.ROOT / ".env.study2", C.ENV_FILE_DEFAULT) if f not in files]
    for f in files:
        if f and f.is_file():
            for line in f.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    k = k.strip().removeprefix("export ").strip()
                    if k in keys and not keys[k]:
                        keys[k] = v.strip().strip('"').strip("'")
    # the dedicated benchmark key wins (variable, else the stored "agenticforge-openrouter" file); the general key is
    # the fallback. Which one is used is recorded by name only.
    if not keys.get("OPENROUTER_BENCH_KEY") and C.BENCH_KEY_FILE.is_file():
        v = C.BENCH_KEY_FILE.read_text().strip()
        if v:
            keys["OPENROUTER_BENCH_KEY"] = v
            keys["_bench_from_file"] = "1"
    used = next((n for n in C.OPENROUTER_KEY_VARS if keys.get(n)), "")
    name = C.BENCH_KEY_FILE.name if used == "OPENROUTER_BENCH_KEY" and keys.get("_bench_from_file") else used
    out = {"FAL_KEY": keys["FAL_KEY"], "OPENROUTER_API_KEY": keys.get(used, ""), "openrouter_key_name": name}
    return out


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def cache_key(m: Model, input_sha: str, prompt_sha: str, settings: dict, draw: int) -> str:
    return hashlib.sha256(canonical({"model": m.tag, "endpoint": m.endpoint, "input": input_sha, "prompt": prompt_sha,
                                     "settings": settings, "draw": draw}).encode()).hexdigest()


def draw_seed(input_sha: str, model: str, draw: int) -> int:
    """Draw-specific seed: different across draws, models and images; reproducible."""
    h = hashlib.sha256(f"{input_sha}|{model}|{draw}|{C.SEED_BASE}".encode()).digest()
    return int.from_bytes(h[:4], "little") % 2_000_000_000


# ------------------------------------------------------------------ ledger
class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Append-only JSONL. Each call reserves its estimated price before it is sent and is settled with the
    reported cost (or the estimate) afterwards. Totals = settled + open reservations."""

    def __init__(self, path: Path = C.RUNS / "ledger.jsonl", cap: float = C.BUDGET_CAP_USD,
                 provider_caps: dict | None = None):
        self.path, self.cap = path, cap
        self.provider_caps = provider_caps or C.PROVIDER_CAPS_USD
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    @contextlib.contextmanager
    def _lock(self):
        with open(self.path.with_suffix(".lock"), "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def _entries(self) -> list[dict]:
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def totals(self) -> dict:
        open_, settled = {}, {}
        for e in self._entries():
            if e["kind"] == "reserve":
                open_[e["id"]] = e
            elif e["kind"] == "settle":
                r = open_.pop(e["id"], None)
                if r is not None:
                    settled[e["id"]] = {**r, "cost": e["cost"]}
        tot = {"total": 0.0, "fal": 0.0, "openrouter": 0.0, "in_flight": 0.0, "n_calls": len(settled)}
        for r in settled.values():
            tot["total"] += r["cost"]
            tot[r["provider"]] += r["cost"]
        for r in open_.values():
            tot["total"] += r["est"]
            tot[r["provider"]] += r["est"]
            tot["in_flight"] += r["est"]
        return tot

    def reserve(self, call_id: str, provider: str, est: float, label: str = "") -> None:
        with self._lock():
            t = self.totals()
            if t["total"] + est > self.cap:
                raise BudgetExceeded(f"total {t['total']:.2f} + {est:.3f} > cap {self.cap:.2f}")
            if t[provider] + est > self.provider_caps.get(provider, self.cap):
                raise BudgetExceeded(f"{provider} {t[provider]:.2f} + {est:.3f} > cap {self.provider_caps[provider]:.2f}")
            self._append({"kind": "reserve", "id": call_id, "provider": provider, "est": est, "label": label})

    def settle(self, call_id: str, cost: float) -> None:
        with self._lock():
            self._append({"kind": "settle", "id": call_id, "cost": float(cost)})

    def _append(self, e: dict) -> None:
        e["t"] = dt.datetime.now(dt.timezone.utc).isoformat()
        with open(self.path, "a") as f:
            f.write(json.dumps(e) + "\n")


# ------------------------------------------------------------------ HTTP
def _http(url: str, payload: dict | None, headers: dict, timeout: int = 180) -> tuple[int, dict | bytes]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET",
                                 headers={**headers, "Content-Type": "application/json",
                                          "User-Agent": "bitter-lesson-study2/1.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ct = r.headers.get("Content-Type", "")
            return r.status, (json.loads(raw) if "json" in ct or raw[:1] in (b"{", b"[") else raw)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:  # noqa: BLE001
            return e.code, {"error": raw[:500].decode("utf-8", "replace")}


def _fetch_bytes(url: str, tries: int = 3) -> bytes:
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bitter-lesson-study2/1.1"}),
                                        timeout=180) as r:
                return r.read()
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def _transient(rec: dict) -> bool:
    """A failure that says nothing about the model (transport, timeout, provider 5xx): not cached, so a rerun
    retries it; settled at $0."""
    e = str(rec.get("error") or "")
    return rec.get("http_status") in TRANSIENT or e.startswith(("transport errors", "timeout waiting",
                                                                   "fetch failed"))


def _rejected_setting(st: int, resp, body: dict) -> str | None:
    """A 400/422 naming one of the request settings: that setting is dropped for this model and logged."""
    if st not in (400, 422):
        return None
    text = json.dumps(resp).lower() if not isinstance(resp, bytes) else resp[:2000].decode("utf-8", "replace").lower()
    for k in body:
        if k not in ("prompt", "image_url", "image_urls", "input_references", "model") and k.lower() in text:
            return k
    return None


@dataclass
class CallResult:
    ok: bool
    data: bytes | None
    record: dict


class Client:
    def __init__(self, keys: dict, ledger: Ledger, out_root: Path = C.RUNS / "calls", drops: dict | None = None,
                 dry: bool = False):
        self.keys, self.ledger, self.out_root, self.dry = keys, ledger, out_root, dry
        self.drops = drops if drops is not None else self._load_drops()

    @staticmethod
    def _load_drops() -> dict:
        p = C.RUNS / "dropped_settings.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def request_body(self, m: Model, prompt: str, png: bytes, aspect: str, draw: int,
                     extra_pngs: tuple = ()) -> tuple[dict, dict]:
        input_sha = hashlib.sha256(png).hexdigest()
        if extra_pngs:  # one-shot examples (§9.4): the cache key covers every input image, in order
            input_sha = hashlib.sha256((input_sha + "".join(hashlib.sha256(x).hexdigest() for x in extra_pngs))
                                       .encode()).hexdigest()
        seed = draw_seed(input_sha, m.tag, draw - 1000 if draw >= 1000 else draw) if m.seed else None
        uri = "data:image/png;base64," + base64.b64encode(png).decode()
        extra = tuple("data:image/png;base64," + base64.b64encode(x).decode() for x in extra_pngs)
        b = body(m, prompt, uri, aspect, seed, extra)
        dropped = sorted(set(self.drops.get(m.tag, [])) | set(m.drop))
        for k in self.drops.get(m.tag, []):
            b.pop(k, None)
        settings = {k: v for k, v in b.items() if k not in ("prompt", "image_urls", "image_url", "input_references")}
        return b, {"settings": settings, "dropped": dropped, "seed": seed, "input_sha256": input_sha}

    def call(self, tag: str, prompt: str, png: bytes, aspect: str, draw: int = 1, label: str = "",
             extra_pngs: tuple = (), model=None) -> CallResult:
        """draw >= 1000 is the fixed-seed repeat of draw (draw - 1000), for the pre-flight seed check (§4.4).
        model overrides the manifest entry (pre-flight and route-check calls use the registered routes)."""
        m = model or BY_TAG[tag]
        if sniff(png) != "png" or any(sniff(x) != "png" for x in extra_pngs):
            raise ValueError("input must be PNG bytes")
        b, info = self.request_body(m, prompt, png, aspect, draw, tuple(extra_pngs))
        if extra_pngs:
            info["n_example_images"] = len(extra_pngs)
        psha = hashlib.sha256(prompt.encode()).hexdigest()
        key = cache_key(m, info["input_sha256"], psha, info["settings"], draw)
        d = self.out_root / tag / key[:2]
        rec_p, out_p = d / f"{key}.json", d / f"{key}.out"
        if rec_p.is_file():
            rec = json.loads(rec_p.read_text())
            return CallResult(rec["ok"], out_p.read_bytes() if out_p.is_file() else None, rec)
        rec = {"cache_key": key, "model": tag, "provider": m.provider, "endpoint": m.endpoint, "label": label,
               "draw": draw, "aspect": aspect, "prompt_sha256": psha, **info,
               "t_start": dt.datetime.now(dt.timezone.utc).isoformat()}
        if self.dry:
            return CallResult(False, None, {**rec, "ok": False, "error": "dry run"})
        self.ledger.reserve(key, m.provider, m.price, label)
        if m.provider == "openrouter":
            rec["key_name"] = self.keys.get("openrouter_key_name", "")
        t0 = time.time()
        data, cost = None, None
        try:
            if m.provider == "fal":
                data, extra = self._fal(m, b)
            else:
                data, extra = self._openrouter(m, b)
            k = _rejected_setting(extra.get("http_status"), extra.get("error", ""), b) if data is None else None
            if k:  # drop the rejected setting for this model, log it, retry once
                self.drops.setdefault(m.tag, [])
                if k not in self.drops[m.tag]:
                    self.drops[m.tag].append(k)
                    p = C.RUNS / "dropped_settings.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(self.drops, indent=1))
                b.pop(k, None)
                rec["dropped"] = sorted(set(rec.get("dropped", [])) | {k})
                rec["settings"] = {kk: v for kk, v in rec["settings"].items() if kk != k}
                data, extra = (self._fal(m, b) if m.provider == "fal" else self._openrouter(m, b))
            cost = extra.pop("cost", None)
            rec.update(extra)
        finally:
            # provider-reported cost if given; a failed call with no reported cost is settled at $0 (providers do
            # not bill failed generations); otherwise the price list
            settle = cost if isinstance(cost, (int, float)) else (m.price if data is not None else 0.0)
            self.ledger.settle(key, settle)
            rec["cost_usd"] = settle
            rec["cost_source"] = "provider" if isinstance(cost, (int, float)) else (
                "price_list" if data is not None else "failed_unbilled")
        rec["latency_s"] = round(time.time() - t0, 2)
        rec["ok"] = data is not None
        if data is not None:
            try:
                _, facts = decode_bytes(data)
                rec["returned"] = {**facts, "sha256": hashlib.sha256(data).hexdigest()}
            except ValueError as e:
                rec["ok"], rec["error"] = False, f"undecodable: {e}"
        d.mkdir(parents=True, exist_ok=True)
        if data is not None:
            out_p.write_bytes(data)
        if data is not None or not _transient(rec):  # transient failures are not cached: a rerun retries them
            rec_p.write_text(json.dumps(rec, indent=1, default=str))
        with open(self.out_root / "calls.jsonl", "a") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if k != "settings"} | {"settings": rec["settings"]},
                               default=str) + "\n")
        return CallResult(rec["ok"], data, rec)

    # ---------------- fal queue API
    def _fal(self, m: Model, b: dict) -> tuple[bytes | None, dict]:
        h = {"Authorization": f"Key {self.keys['FAL_KEY']}"}
        attempts = []
        for attempt in range(MAX_RETRIES + 1):
            try:
                st, sub = _http(f"https://queue.fal.run/{m.endpoint}", b, h)
            except (TimeoutError, urllib.error.URLError, ConnectionError) as e:
                attempts.append(f"submit transport error: {e}")
                time.sleep(5 * (attempt + 1))
                continue
            if st in TRANSIENT:
                attempts.append(f"submit HTTP {st}")
                time.sleep(5 * (attempt + 1))
                continue
            if st >= 400 or not isinstance(sub, dict) or "status_url" not in sub:
                return None, {"error": f"submit HTTP {st}: {str(sub)[:400]}", "attempts": attempts, "http_status": st}
            t0 = time.time()
            while True:
                try:
                    s2, stat = _http(sub["status_url"], None, h, timeout=60)
                except (TimeoutError, urllib.error.URLError, ConnectionError):
                    s2, stat = 503, None
                    if time.time() - t0 > 900:
                        return None, {"error": "timeout waiting for fal", "request_id": sub.get("request_id")}
                    time.sleep(5)
                    continue
                status = stat.get("status") if isinstance(stat, dict) else None
                if status == "COMPLETED":
                    break
                if status in ("FAILED", "ERROR") or (s2 >= 400 and s2 not in TRANSIENT):
                    return None, {"error": f"status {status or s2}: {str(stat)[:300]}", "request_id": sub.get("request_id")}
                if time.time() - t0 > 900:
                    return None, {"error": "timeout waiting for fal", "request_id": sub.get("request_id")}
                time.sleep(3)
            s3, res = None, None
            for i in range(3):
                try:
                    s3, res = _http(sub["response_url"], None, h)
                    if s3 not in TRANSIENT:
                        break
                except (TimeoutError, urllib.error.URLError, ConnectionError):
                    s3 = 503
                time.sleep(5 * (i + 1))
            if s3 in TRANSIENT:  # the generation failed downstream (5xx): a transport error, so resubmit (§4.4)
                attempts.append(f"result HTTP {s3}")
                time.sleep(5 * (attempt + 1))
                continue
            if s3 >= 400 or not isinstance(res, dict) or not res.get("images"):
                return None, {"error": f"result HTTP {s3}: {str(res)[:400]}", "request_id": sub.get("request_id"),
                              "attempts": attempts, "http_status": s3}
            img = res["images"][0]
            try:
                data = _fetch_bytes(img["url"])
            except (TimeoutError, urllib.error.URLError, ConnectionError) as e:
                return None, {"error": f"fetch failed: {e}", "request_id": sub.get("request_id")}
            return data, {"request_id": sub.get("request_id"), "attempts": attempts,
                          "provider_media_type": img.get("content_type"),
                          "provider_wh": [img.get("width"), img.get("height")], "returned_seed": res.get("seed"),
                          "returned_text": res.get("description") or res.get("revised_prompt"),
                          "version": res.get("version") or res.get("model_version"),
                          "cost": (res.get("usage") or {}).get("cost") if isinstance(res.get("usage"), dict) else None,
                          "has_nsfw_flag": res.get("has_nsfw_concepts")}
        return None, {"error": "transport errors after retries", "attempts": attempts}

    # ---------------- OpenRouter images API
    def _openrouter(self, m: Model, b: dict) -> tuple[bytes | None, dict]:
        h = {"Authorization": f"Bearer {self.keys['OPENROUTER_API_KEY']}",
             "HTTP-Referer": "https://github.com/bitter-lesson-plant-seg", "X-Title": "bitter-lesson-plant-seg"}
        attempts = []
        for attempt in range(MAX_RETRIES + 1):
            try:
                st, resp = _http("https://openrouter.ai/api/v1/images", b, h, timeout=600)
            except (TimeoutError, urllib.error.URLError, ConnectionError) as e:
                attempts.append(f"transport error: {e}")
                time.sleep(5 * (attempt + 1))
                continue
            if st in TRANSIENT:
                attempts.append(f"HTTP {st}")
                time.sleep(5 * (attempt + 1))
                continue
            if st != 200 or not isinstance(resp, dict) or not resp.get("data"):
                return None, {"error": f"HTTP {st}: {str(resp)[:400]}", "attempts": attempts, "http_status": st}
            item = resp["data"][0]
            data = base64.b64decode(item["b64_json"]) if item.get("b64_json") else _fetch_bytes(item["url"])
            usage = resp.get("usage") or {}
            return data, {"request_id": resp.get("id"), "attempts": attempts, "provider_media_type": item.get("media_type"),
                          "returned_text": item.get("revised_prompt"), "version": resp.get("model"),
                          "routed_provider": resp.get("provider"), "cost": usage.get("cost"), "usage": usage}
        return None, {"error": "transport errors after retries", "attempts": attempts}
