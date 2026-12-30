#!/usr/bin/env python3
"""Voice proxy between Home Assistant and the Hermes Agent API server.

Hermes can take many seconds to answer, which is dead air for a voice assistant. This proxy
looks like an Ollama server to Home Assistant (whose Ollama integration can stream) and:

- passes a quick answer straight through;
- otherwise speaks a short acknowledgement first, then continues with the real answer in the
  same message;
- for a question from a voice satellite, closes the turn after the acknowledgement and
  announces the answer on that satellite when it is ready.

It also serves the OpenAI-style /v1/chat/completions for clients that cannot stream.

Every client must send the Hermes API key as a bearer token. Standard library only; all
settings come from environment variables (see .env.example).
"""
import hmac
import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_list(name: str, default: str, sep: str) -> list:
    return [part.strip() for part in _env(name, default).split(sep) if part.strip()]


# --- Settings ---------------------------------------------------------------------------------

API_KEY = _env("API_SERVER_KEY")
LISTEN_HOST = _env("LISTEN_HOST", "127.0.0.1")
LISTEN_PORT = int(_env("LISTEN_PORT", "8645"))
UPSTREAM = _env("UPSTREAM", "http://127.0.0.1:8642").rstrip("/")
UPSTREAM_MODEL = _env("UPSTREAM_MODEL", "hermes-agent")
UPSTREAM_TIMEOUT = float(_env("UPSTREAM_TIMEOUT", "300"))
OLLAMA_MODEL = _env("OLLAMA_MODEL", "hermes-agent:latest")

OLLAMA_ACK_AFTER = float(_env("OLLAMA_ACK_AFTER", "3"))  # streaming path
ACK_AFTER = float(_env("ACK_AFTER", "5"))                # /v1 path

HA_URL = _env("HA_URL", "http://homeassistant.local:8123").rstrip("/")
HA_TOKEN = _env("HA_TOKEN")
NOTIFY_SERVICE = _env("NOTIFY_SERVICE")
SPEAK_ON_PHONE = _env("SPEAK_ON_PHONE", "0") == "1"

ASSISTANT_NAME = _env("ASSISTANT_NAME", "Assistant")
NICKNAME = _env("NICKNAME")
NICKNAME_ENTITY = _env("NICKNAME_ENTITY")

ACK_PERSONA = _env("ACK_PERSONA", "a friendly, helpful voice assistant")
ACK_STYLES = _env_list("ACK_STYLES", "cheerful|calm and confident|playful|like a polite butler", "|")
ACK_LLM_URL = _env("ACK_LLM_URL").rstrip("/")
ACK_LLM_MODEL = _env("ACK_LLM_MODEL")
ACK_LLM_KEY = _env("ACK_LLM_KEY")
ACK_LLM_TIMEOUT = float(_env("ACK_LLM_TIMEOUT", "2.5"))
ACK_LOCAL_URL = _env("ACK_LOCAL_URL").rstrip("/")
ACK_LOCAL_MODEL = _env("ACK_LOCAL_MODEL")
ACK_LOCAL_LANGS = set(_env_list("ACK_LOCAL_LANGS", "en", ","))

LOG_TEXT = _env("LOG_TEXT", "0") == "1"  # questions and answers are private: off by default

MAX_BODY = 2_000_000
# Home Assistant only starts streaming TTS once enough text has arrived.
MIN_STREAM_CHARS = 70

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("voice-proxy")


def _shown(text: str) -> str:
    """Text for the log: the content only when LOG_TEXT is on, otherwise just its length."""
    return repr(text[:80]) if LOG_TEXT else f"<{len(text)} chars>"


# --- Phrases ----------------------------------------------------------------------------------

LANG_NAMES = {"en": "English", "hu": "Hungarian"}

# Used when no acknowledgement LLM is configured or it is too slow. "{n}" is " Nickname" or "".
ACK_POOL = {
    "en": ["Okay{n}, give me a moment, I'm checking that for you right now.",
           "On it{n}, let me take a quick look for you.",
           "Good question{n}. Let me find that out for you.",
           "Hang on{n}, I'm looking into that right now.",
           "One sec{n}, I'm digging that up for you.",
           "Sure thing{n}, let me check and I'll tell you in a moment."],
    "hu": ["Rendben{n}, egy pillanat, máris utánanézek neked.",
           "Máris intézem{n}, egy pillanat türelmet.",
           "Jó kérdés{n}, gyorsan utánanézek.",
           "Egy pillanat{n}, már nézem is.",
           "Rögtön kiderítem{n}, várj egy kicsit."],
}
# Sent right after the acknowledgement. Piper only speaks a sentence once the next one has
# started, so without this the acknowledgement would be held back until the answer arrives.
BRIDGE_POOL = {
    "en": ["Here's what I found: ", "Okay, so here it is: ", "Alright, here's the deal: ",
           "Found it. ", "Got it, so: "],
    "hu": ["Ezt találtam: ", "Na, megvan: ", "Megvan. ", "Na, ezt sikerült kiderítenem: ",
           "Szóval, ezt találtam neked: ", "Lássuk csak, mi jött ki: "],
}
FILLER = {"en": "Just a few seconds. ", "hu": "Csak pár másodperc. "}

ACK_LLM_PROMPT = (
    "You are {name}, {persona}, speaking out loud. The user just asked something that will take a "
    "few seconds to look up. Reply with ONE short spoken sentence (6 to 16 words) that acknowledges "
    "this specific request and says you are checking it. Tone for this one: {style}. Reply in {lang}. "
    "{nick} Do NOT answer the question or guess the result. No emoji, no quotes, no lists.")

_HU_STRONG = re.compile(r"[áéíóöőúüű]|\b(naptar|holnap|hogy|milyen|mennyi|keress|mondd|kapcsold)\b", re.I)
_HU_WEAK = re.compile(r"\b(mi|mit|van|ma|az|egy|ez)\b", re.I)


def detect_lang(text: str) -> str:
    """Hungarian or English. Words that also exist in English ("van") only count in pairs."""
    text = text or ""
    weak = {word.lower() for word in _HU_WEAK.findall(text)}
    return "hu" if _HU_STRONG.search(text) or len(weak) >= 2 else "en"


_EMOJI = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F\u200D]")


def clean_for_speech(text: str) -> str:
    """Remove emoji and Markdown, and join lines into sentences, so TTS reads naturally."""
    text = _EMOJI.sub("", text)
    text = re.sub(r"`{1,3}|\*+|_{2,}|^#+\s*|^>\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = re.sub(r"\s*\n+\s*", ". ", text.strip())
    text = re.sub(r"([.!?:])\.(?=\s|$)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


# --- Home Assistant ---------------------------------------------------------------------------

def ha_call(path: str, payload=None, method: str = "POST", timeout: float = 10):
    if not HA_TOKEN:
        raise RuntimeError("HA_TOKEN is not set")
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(HA_URL + path, data=data, method=method, headers={
        "Authorization": "Bearer " + HA_TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        return json.loads(body) if body else None


def current_nickname() -> str:
    """The nickname, or "" when none is set or its Home Assistant switch is off or unreadable."""
    if not NICKNAME or not NICKNAME_ENTITY:
        return NICKNAME
    try:
        state = ha_call(f"/api/states/{NICKNAME_ENTITY}", method="GET", timeout=1)
        return NICKNAME if state.get("state") == "on" else ""
    except Exception:
        return ""


def leave_notification(user_text: str, answer: str):
    ha_call("/api/services/persistent_notification/create",
            {"title": f"{ASSISTANT_NAME}: {user_text[:60]}", "message": answer[:4000]})


def deliver_late(user_text: str, answer: str):
    """Late answer for a /v1 client: phone notification (optional) and an HA notification."""
    spoken = clean_for_speech(answer)[:1000]
    try:
        if NOTIFY_SERVICE:
            ha_call(f"/api/services/notify/{NOTIFY_SERVICE}", {"title": ASSISTANT_NAME, "message": spoken})
            if SPEAK_ON_PHONE:
                ha_call(f"/api/services/notify/{NOTIFY_SERVICE}",
                        {"message": "TTS", "data": {"tts_text": spoken, "media_stream": "music_stream"}})
        leave_notification(user_text, answer)
        log.info("late answer delivered %s", _shown(answer))
    except Exception as exc:
        log.error("late delivery failed: %s", exc)


# The HA prompt template adds this marker; it is removed before the text reaches Hermes.
SATELLITE_MARK = re.compile(r"\[(?:[a-z]+-)?satellite:([a-z0-9_.]*)\]")


def announce_on_satellite(satellite: str, user_text: str, answer: str):
    """Speak a late answer on the satellite the question came from."""
    try:
        # HA silently accepts service calls for unknown or offline entities, so check first.
        state = ha_call(f"/api/states/{satellite}", method="GET").get("state")
        if state in (None, "unavailable", "unknown"):
            raise RuntimeError(f"satellite state is {state}")
        ha_call("/api/services/assist_satellite/announce",
                {"entity_id": satellite, "message": clean_for_speech(answer), "preannounce": False},
                timeout=120)
        log.info("late answer announced %s", _shown(answer))
    except Exception as exc:
        log.error("announce failed: %s; leaving a persistent notification", exc)
        try:
            leave_notification(user_text, answer)
        except Exception as exc2:
            log.error("fallback notification failed: %s", exc2)


# --- Acknowledgements -------------------------------------------------------------------------

_last_pick: dict = {}


def _pick(kind: str, lang: str, options: list) -> str:
    """Random choice that avoids repeating the previous one."""
    last = _last_pick.get((kind, lang))
    choice = random.choice([o for o in options if o != last] or options)
    _last_pick[(kind, lang)] = choice
    return choice


def canned_ack(lang: str, nickname: str) -> str:
    return _pick("ack", lang, ACK_POOL[lang]).format(n=f" {nickname}" if nickname else "")


def _tidy_ack(text: str) -> str:
    text = clean_for_speech(text.strip().split("\n")[0]).strip("\"“”„' ")
    if not text or len(text) > 180 or len(text.split()) < 3:
        return ""
    return text if text[-1] in ".!?…" else text + "."


def llm_ack(user_text: str, lang: str, nickname: str, url: str, model: str, key: str, label: str) -> str:
    """Ask a fast LLM for an acknowledgement that fits the question. Returns "" on any problem."""
    nick = f"Call the user {nickname}." if nickname else "Do not use a nickname."
    system = ACK_LLM_PROMPT.format(name=ASSISTANT_NAME, persona=ACK_PERSONA, lang=LANG_NAMES[lang],
                                   nick=nick, style=random.choice(ACK_STYLES or ["friendly"]))
    body = {"model": model, "max_tokens": 60, "temperature": 1.0, "seed": random.randint(1, 2**31 - 1),
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user_text[:500]}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=ACK_LLM_TIMEOUT) as r:
            return _tidy_ack(json.loads(r.read())["choices"][0]["message"].get("content") or "")
    except Exception as exc:
        log.info("%s acknowledgement LLM unavailable (%s)", label, str(exc)[:80])
        return ""


class AckPlan:
    """Prepares the acknowledgement while Hermes is already working, so it costs no extra time."""

    def __init__(self, user_text: str):
        self.user_text = user_text
        self.lang = detect_lang(user_text)
        self.nickname = current_nickname()
        self.source = "canned"
        self._texts: dict = {}
        self._threads: list = []
        if ACK_LLM_URL and ACK_LLM_MODEL:
            self._start("primary", ACK_LLM_URL, ACK_LLM_MODEL, ACK_LLM_KEY)
        if ACK_LOCAL_URL and ACK_LOCAL_MODEL and self.lang in ACK_LOCAL_LANGS:
            self._start("local", ACK_LOCAL_URL, ACK_LOCAL_MODEL, "")

    def _start(self, label: str, url: str, model: str, key: str):
        def run():
            self._texts[label] = llm_ack(self.user_text, self.lang, self.nickname, url, model, key, label)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self._threads.append(thread)

    def ack(self) -> str:
        for thread in self._threads:
            thread.join(timeout=0.15)  # normally finished long ago; never hold the reply up
        for label in ("primary", "local"):
            text = self._texts.get(label)
            if text and text != _last_pick.get(("llm", self.lang)):
                _last_pick[("llm", self.lang)] = text
                self.source = label
                return text
        return canned_ack(self.lang, self.nickname)

    def streaming_pair(self) -> tuple:
        """(acknowledgement, bridge), together long enough for HA to start speaking early."""
        ack = self.ack().rstrip() + " "
        bridges = BRIDGE_POOL[self.lang]
        long_enough = [b for b in bridges if len(ack) + len(b) >= MIN_STREAM_CHARS]
        bridge = _pick("bridge", self.lang, long_enough) if long_enough else max(bridges, key=len)
        while len(ack) + len(bridge) < MIN_STREAM_CHARS:
            ack += FILLER[self.lang]
        return ack, bridge


# --- Hermes -----------------------------------------------------------------------------------

class Job:
    """One Hermes request, running in its own thread."""

    def __init__(self, body: dict, user_text: str, on_late=None):
        """on_late(user_text, answer) runs if the client was already sent an acknowledgement."""
        self.raw = json.dumps(body).encode()
        self.user_text = user_text
        self.on_late = on_late
        self.done = threading.Event()
        self.status = 502
        self.body = b""
        self._acked = False
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        req = urllib.request.Request(UPSTREAM + "/v1/chat/completions", data=self.raw, method="POST", headers={
            "Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT) as r:
                self.status, self.body = r.status, r.read()
        except urllib.error.HTTPError as e:
            self.status, self.body = e.code, e.read()
        except Exception as e:
            self.status, self.body = 504, json.dumps({"error": str(e)}).encode()
        with self._lock:
            self.done.set()
            late = self._acked
        if late and self.on_late:
            self.on_late(self.user_text, self.answer())

    def finished_within(self, seconds: float) -> bool:
        """Wait for the answer. On False, the answer will go to on_late instead."""
        self.done.wait(seconds)
        with self._lock:
            if self.done.is_set():
                return True
            self._acked = True
            return False

    def answer(self) -> str:
        try:
            text = json.loads(self.body)["choices"][0]["message"]["content"]
        except Exception:
            text = None
        if text:
            return text
        reason = "Hermes sent an empty answer" if self.status == 200 else f"Hermes error {self.status}"
        return f"Sorry, I couldn't finish that ({reason})."


def openai_completion(content: str, model: str) -> dict:
    return {"id": f"chatcmpl-proxy-{int(time.time() * 1000)}", "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def ollama_message(content: str, model: str, done: bool = False) -> dict:
    msg = {"model": model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "message": {"role": "assistant", "content": content}, "done": done}
    if done:
        msg.update({"done_reason": "stop", "total_duration": 0, "load_duration": 0, "prompt_eval_count": 0,
                    "prompt_eval_duration": 0, "eval_count": 0, "eval_duration": 0})
    return msg


def last_user_text(messages: list) -> str:
    return next((m["content"] for m in reversed(messages)
                 if m.get("role") == "user" and isinstance(m.get("content"), str)), "")


# --- HTTP -------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log.info("%s %s", self.client_address[0], fmt % args)

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode())

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""
        return bool(token) and hmac.compare_digest(token.encode(), API_KEY.encode())

    def _refuse(self):
        self.close_connection = True  # the request body was not read
        log.warning("rejected request without a valid key from %s", self.client_address[0])
        self._json(401, {"error": "unauthorized"})

    def do_GET(self):
        path = self.path.rstrip("/")
        if path == "/health":
            return self._json(200, {"status": "ok"})
        if path == "":
            return self._send(200, b"Ollama is running", "text/plain")
        if path == "/api/version":
            return self._json(200, {"version": "0.12.0"})
        if not self._authorized():
            return self._refuse()
        if path in ("/api/tags", "/api/ps"):
            return self._json(200, {"models": [{
                "name": OLLAMA_MODEL, "model": OLLAMA_MODEL, "modified_at": "1970-01-01T00:00:00Z", "size": 0,
                "digest": "0" * 64, "details": {"parent_model": "", "format": "gguf", "family": "hermes",
                                                "families": ["hermes"], "parameter_size": "",
                                                "quantization_level": ""}}]})
        if path == "/v1/models":
            return self._json(200, {"object": "list", "data": [
                {"id": UPSTREAM_MODEL, "object": "model", "owned_by": "hermes"}]})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._refuse()
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.close_connection = True
            return self._json(413, {"error": "too large"})
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(req, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"error": "bad json"})
        path = self.path.rstrip("/")
        if path == "/api/chat":
            return self._ollama_chat(req)
        if path == "/api/show":
            return self._json(200, {"modelfile": "", "parameters": "", "template": "",
                                    "details": {"family": "hermes"}, "model_info": {},
                                    "capabilities": ["completion"]})
        if path == "/v1/chat/completions":
            return self._openai_chat(req)
        return self._json(404, {"error": "not found"})

    def _openai_chat(self, req: dict):
        req["stream"] = False
        model = req.get("model", UPSTREAM_MODEL)
        user_text = last_user_text(req.get("messages", []))
        job = Job(req, user_text, on_late=deliver_late)
        if not job.finished_within(ACK_AFTER):
            log.info("slow /v1 request %s, acknowledged", _shown(user_text))
            return self._json(200, openai_completion(
                canned_ack(detect_lang(user_text), current_nickname()), model))
        if job.status != 200:
            return self._send(job.status, job.body)
        return self._json(200, openai_completion(clean_for_speech(job.answer()), model))

    def _ollama_chat(self, req: dict):
        model = req.get("model") or OLLAMA_MODEL
        messages, satellite = [], ""
        for m in req.get("messages", []):
            role, content = m.get("role"), m.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                continue
            if role == "system":
                found = SATELLITE_MARK.search(content)
                if found and found.group(1).startswith("assist_satellite."):
                    satellite = found.group(1)
                content = SATELLITE_MARK.sub("", content).strip()
            if content:
                messages.append({"role": role, "content": content})
        user_text = last_user_text(messages)

        on_late = (lambda text, answer: announce_on_satellite(satellite, text, answer)) if satellite else None
        job = Job({"model": UPSTREAM_MODEL, "messages": messages, "stream": False}, user_text, on_late)

        if req.get("stream") is False:
            job.done.wait(UPSTREAM_TIMEOUT)
            return self._json(200, ollama_message(clean_for_speech(job.answer()), model, done=True))

        plan = AckPlan(user_text)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            if not job.finished_within(OLLAMA_ACK_AFTER):
                if satellite:
                    # A speaker would drop a stream that stays silent, so end the turn here.
                    self._stream(plan.ack(), model)
                    log.info("slow request %s, %s acknowledgement, will announce", _shown(user_text), plan.source)
                    return self._end_stream(model)
                ack, bridge = plan.streaming_pair()
                self._stream(ack, model)
                self._stream(bridge, model)
                log.info("slow request %s, %s acknowledgement", _shown(user_text), plan.source)
                while not job.done.wait(10):
                    self._stream("", model)  # keep the connection alive
            self._stream(clean_for_speech(job.answer()), model)
            self._end_stream(model)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            log.warning("client closed the stream before Hermes finished")

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _stream(self, content: str, model: str, done: bool = False):
        self._chunk((json.dumps(ollama_message(content, model, done), ensure_ascii=False) + "\n").encode())

    def _end_stream(self, model: str):
        self._stream("", model, done=True)
        self._chunk(b"")


def main():
    if not API_KEY:
        raise SystemExit("API_SERVER_KEY is not set (it must match the Hermes API server key)")
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    server.daemon_threads = True
    log.info("listening on %s:%d, Hermes at %s", LISTEN_HOST, LISTEN_PORT, UPSTREAM)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
