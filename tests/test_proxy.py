"""End-to-end tests: the real proxy process against fake Hermes, Home Assistant and LLM servers.

Run with: python3 -m unittest discover -s tests -v
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "hermes_voice_proxy.py"
KEY = "test-key"
SATELLITE = "assist_satellite.test_speaker"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeServer:
    """Plays Hermes, Home Assistant and the acknowledgement LLM, and records every request."""

    def __init__(self):
        self.delay = 0.0
        self.answer = "The answer."
        self.status = 200
        self.llm_text = "Let me look into that calendar for you."
        self.states = {}
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                state = fake.states.get(self.path.rsplit("/", 1)[-1])
                self.reply(200, {"state": state}) if state else self.reply(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                if self.path == "/v1/chat/completions":
                    time.sleep(fake.delay)
                    return self.reply(fake.status, {"choices": [{"message": {"content": fake.answer}}]})
                if self.path == "/llm/chat/completions":
                    return self.reply(200, {"choices": [{"message": {"content": fake.llm_text}}]})
                self.reply(200, [])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def sent_to(self, path):
        return [body for p, body in self.requests if p == path]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ProxyTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeServer()
        self.addCleanup(self.fake.close)

    def start(self, **settings):
        port = free_port()
        env = {"PATH": os.environ["PATH"], "API_SERVER_KEY": KEY, "LISTEN_PORT": str(port),
               "UPSTREAM": self.fake.url, "HA_URL": self.fake.url, "HA_TOKEN": "ha-token",
               "OLLAMA_ACK_AFTER": "0.3", "ACK_AFTER": "0.3", **settings}
        self.proc = subprocess.Popen([sys.executable, str(SCRIPT)], env=env, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop)
        self.url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                return urllib.request.urlopen(self.url + "/health", timeout=1).read()
            except OSError:
                time.sleep(0.05)
        self.fail("proxy did not start")

    def stop(self) -> str:
        if self.proc.poll() is None:
            self.proc.terminate()
        return "" if self.proc.stderr.closed else self.proc.communicate(timeout=5)[1]

    def request(self, path, body=None, key=KEY):
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        data = json.dumps(body).encode() if body is not None else None
        return urllib.request.urlopen(urllib.request.Request(self.url + path, data, headers), timeout=15)

    def chat(self, text, system="Be brief.", **extra):
        """Stream a question; returns [(seconds since start, message), ...]."""
        t0 = time.time()
        body = {"model": "hermes-agent:latest", "stream": True, **extra,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
        return [(time.time() - t0, json.loads(line)) for line in self.request("/api/chat", body)]

    def texts(self, lines):
        return [m["message"]["content"] for _, m in lines if m["message"]["content"]]

    def wait_for(self, path):
        for _ in range(60):
            if self.fake.sent_to(path):
                return self.fake.sent_to(path)[0]
            time.sleep(0.05)
        self.fail(f"nothing was sent to {path}")

    def test_key_is_required(self):
        self.start()
        for path, body in (("/api/tags", None), ("/api/chat", {}), ("/v1/chat/completions", {})):
            for key in (None, "wrong"):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    self.request(path, body, key)
                self.assertEqual(caught.exception.code, 401)
        self.assertEqual(self.fake.requests, [])

    def test_refuses_to_start_without_a_key(self):
        result = subprocess.run([sys.executable, str(SCRIPT)], env={"PATH": os.environ["PATH"]},
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("API_SERVER_KEY", result.stderr)

    def test_model_is_listed(self):
        self.start()
        models = json.load(self.request("/api/tags"))["models"]
        self.assertEqual([m["model"] for m in models], ["hermes-agent:latest"])

    def test_quick_answer_has_no_acknowledgement(self):
        self.start()
        lines = self.chat("What is two plus two?")
        self.assertEqual(self.texts(lines), ["The answer."])
        self.assertTrue(lines[-1][1]["done"])

    def test_slow_answer_is_acknowledged_first(self):
        self.fake.delay = 1.5
        self.start()
        lines = self.chat("What is on my calendar?")
        texts = self.texts(lines)
        self.assertEqual(len(texts), 3)  # acknowledgement, bridge, answer
        self.assertLess(lines[1][0], 1.0)
        self.assertGreaterEqual(len(texts[0] + texts[1]), 70)
        self.assertEqual(texts[2], "The answer.")
        self.assertGreater(lines[2][0], 1.3)

    def test_acknowledgement_language(self):
        self.fake.delay = 0.8
        self.start()
        self.assertRegex(self.texts(self.chat("Milyen idő lesz holnap?"))[0], "[áéíóöőúüű]")
        self.assertNotRegex(self.texts(self.chat("Where did I park the van?"))[0], "[áéíóöőúüű]")

    def test_llm_writes_the_acknowledgement(self):
        self.fake.delay = 0.8
        self.start(ACK_LLM_URL=self.fake.url + "/llm", ACK_LLM_MODEL="small")
        self.assertTrue(self.texts(self.chat("Check my calendar"))[0].startswith(self.fake.llm_text))

    def test_canned_acknowledgement_when_llm_is_down(self):
        self.fake.delay = 0.8
        self.start(ACK_LLM_URL=f"http://127.0.0.1:{free_port()}", ACK_LLM_MODEL="small")
        self.assertEqual(len(self.texts(self.chat("Check my calendar"))), 3)

    def test_nickname_follows_its_switch(self):
        self.fake.delay = 0.8
        self.start(NICKNAME="Captain", NICKNAME_ENTITY="input_boolean.nickname")
        for state, expected in (("on", True), ("off", False), (None, False)):
            self.fake.states["input_boolean.nickname"] = state
            self.assertEqual("Captain" in self.texts(self.chat("Check my calendar"))[0], expected, state)

    def test_satellite_turn_ends_and_answer_is_announced(self):
        self.fake.delay = 1.2
        self.fake.states[SATELLITE] = "idle"
        self.start()
        lines = self.chat("Check my calendar", system=f"Be brief.\n[satellite:{SATELLITE}]")
        self.assertEqual(len(self.texts(lines)), 1)
        self.assertLess(lines[-1][0], 1.0)
        sent = self.wait_for("/api/services/assist_satellite/announce")
        self.assertEqual((sent["entity_id"], sent["message"]), (SATELLITE, "The answer."))
        self.assertNotIn("satellite", json.dumps(self.fake.sent_to("/v1/chat/completions")))

    def test_offline_satellite_leaves_a_notification(self):
        self.fake.delay = 0.8
        self.fake.states[SATELLITE] = "unavailable"
        self.start()
        self.chat("Check my calendar", system=f"[satellite:{SATELLITE}]")
        self.assertEqual(self.wait_for("/api/services/persistent_notification/create")["message"], "The answer.")
        self.assertEqual(self.fake.sent_to("/api/services/assist_satellite/announce"), [])

    def test_answer_is_cleaned_for_speech(self):
        self.fake.answer = "**Two** events:\n- `Dentist` \U0001F9B7\n- Lunch!\n"
        self.start()
        self.assertEqual(self.texts(self.chat("Calendar?")), ["Two events: Dentist. Lunch!"])

    def test_failures_are_spoken(self):
        self.start()
        self.fake.answer = None
        self.assertIn("empty answer", self.texts(self.chat("Hi"))[-1])
        self.fake.status = 503
        self.assertIn("Hermes error 503", self.texts(self.chat("Hi"))[-1])
        self.fake.close()
        self.assertIn("Hermes error 504", self.texts(self.chat("Hi"))[-1])

    def test_non_streaming_chat(self):
        self.start()
        body = {"stream": False, "messages": [{"role": "user", "content": "Hi"}]}
        reply = json.load(self.request("/api/chat", body))
        self.assertEqual((reply["message"]["content"], reply["done"]), ("The answer.", True))

    def test_openai_path_delivers_a_late_answer(self):
        self.fake.delay = 1.0
        self.start(NOTIFY_SERVICE="mobile_app_test_phone")
        body = {"messages": [{"role": "user", "content": "Check my calendar"}]}
        reply = json.load(self.request("/v1/chat/completions", body))
        self.assertNotIn("The answer.", reply["choices"][0]["message"]["content"])
        self.assertEqual(self.wait_for("/api/services/notify/mobile_app_test_phone")["message"], "The answer.")

    def test_log_contains_no_questions_or_answers(self):
        self.fake.delay = 0.8
        self.fake.answer = "Secret appointment"
        self.start()
        self.chat("Private question")
        output = self.stop()
        self.assertIn("slow request", output)
        self.assertNotIn("Private question", output)
        self.assertNotIn("Secret appointment", output)


if __name__ == "__main__":
    unittest.main()
