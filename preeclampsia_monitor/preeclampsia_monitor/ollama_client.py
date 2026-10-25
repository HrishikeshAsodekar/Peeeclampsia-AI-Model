"""
ollama_client.py  (v5 - Qwen-ready, streaming)
===============================================
Minimal client for a locally running Ollama server, standard library only.
Ollama listens on http://localhost:11434 - everything stays on your machine.

New in v5:
  - pick_preferred_model(): auto-selects a Qwen model if one is installed
  - chat_stream(): token-by-token streaming so replies appear live
  - "think" tags (<think>...</think>, emitted by reasoning-style Qwen3
    models) are switched off and also stripped from the output
  - keep_alive so the model stays loaded between live updates
The original chat() / list_models() functions still work unchanged.
"""

import json
import re
import urllib.request
import urllib.error

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b"       # used only if no model list is available
PREFERRED_FAMILY = "qwen"          # substring matched against installed model names
KEEP_ALIVE = "30m"


class OllamaError(Exception):
    pass


def list_models(host=DEFAULT_HOST, timeout=3):
    """Returns a list of locally available model names."""
    req = urllib.request.Request(f"{host}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise OllamaError(f"Could not reach Ollama at {host} ({e}). Is it running? Try: ollama serve")
    return [m.get("name", "?") for m in data.get("models", [])]


def pick_preferred_model(models, family=PREFERRED_FAMILY):
    """First installed model whose name contains `family` (e.g. 'qwen'), else the first model."""
    for m in models:
        if family in m.lower():
            return m
    return models[0] if models else DEFAULT_MODEL


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _payload(messages, model, stream, options, think):
    p = {"model": model, "messages": messages, "stream": stream, "keep_alive": KEEP_ALIVE}
    if options:
        p["options"] = options
    if think is not None:
        p["think"] = think
    return json.dumps(p).encode("utf-8")


def _post(host, payload, timeout):
    req = urllib.request.Request(f"{host}/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise OllamaError(f"Ollama returned an error ({e.code}): {body}")
    except urllib.error.URLError as e:
        raise OllamaError(f"Could not reach Ollama at {host} ({e}). Is it running? Try: ollama serve")


def chat(messages, model=DEFAULT_MODEL, host=DEFAULT_HOST, timeout=120, options=None, think=False):
    """Non-streaming call. Returns the assistant's reply text."""
    with _post(host, _payload(messages, model, False, options, think), timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "error" in data:
        raise OllamaError(data["error"])
    return strip_think(data.get("message", {}).get("content", ""))


class _ThinkStripper:
    """Removes <think>...</think> from a stream even if a tag is split across chunks."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buf, self.inside = "", False

    @staticmethod
    def _partial(buf, tag):
        for k in range(min(len(tag) - 1, len(buf)), 0, -1):
            if buf.endswith(tag[:k]):
                return k
        return 0

    def feed(self, s):
        self.buf += s
        out = ""
        while True:
            if self.inside:
                i = self.buf.find(self.CLOSE)
                if i == -1:
                    k = self._partial(self.buf, self.CLOSE)
                    self.buf = self.buf[len(self.buf) - k:] if k else ""
                    return out
                self.buf = self.buf[i + len(self.CLOSE):]
                self.inside = False
            else:
                i = self.buf.find(self.OPEN)
                if i == -1:
                    k = self._partial(self.buf, self.OPEN)
                    out += self.buf[:len(self.buf) - k]
                    self.buf = self.buf[len(self.buf) - k:] if k else ""
                    return out
                out += self.buf[:i]
                self.buf = self.buf[i + len(self.OPEN):]
                self.inside = True

    def flush(self):
        out = "" if self.inside else self.buf
        self.buf = ""
        return out


def chat_stream(messages, model=DEFAULT_MODEL, host=DEFAULT_HOST, timeout=180, options=None,
                think=False, should_stop=None):
    """Generator yielding reply text pieces as Ollama produces them."""
    stripper = _ThinkStripper()
    started = False
    with _post(host, _payload(messages, model, True, options, think), timeout) as resp:
        for raw in resp:
            if should_stop and should_stop():
                break
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue
            if "error" in data:
                raise OllamaError(data["error"])
            piece = stripper.feed(data.get("message", {}).get("content", ""))
            if piece:
                if not started:
                    piece = piece.lstrip()
                    started = bool(piece)
                if piece:
                    yield piece
            if data.get("done"):
                break
    tail = stripper.flush()
    if tail.strip():
        yield tail
