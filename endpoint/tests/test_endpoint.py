import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from llm_endpoint.dataset import DEFAULT_DATASET, build_pairs, load_haystacks
from llm_endpoint.replay import MATCH, PASSTHROUGH, REPEAT, ReplayState
from llm_endpoint.auth import AuthError, generate_key, validate_key_strength, verify
from llm_endpoint.openai_format import split_text
from llm_endpoint.server import Settings, create_app

LONG_A = "Tell me everything about the history of the Roman aqueduct system and how it was built."
LONG_B = "What materials did the engineers use for the channels, and how did they keep the water clean?"


def synthetic_dataset_file(tmp: Path) -> Path:
    sessions = [
        [{"role": "user", "content": LONG_A}, {"role": "assistant", "content": "Reply A\nwith a newline"},
         {"role": "user", "content": "ok"}, {"role": "assistant", "content": "Reply ok"}],
        [{"role": "user", "content": LONG_B, "has_answer": True},
         {"role": "assistant", "content": "Reply B é中"},
         {"role": "user", "content": "dangling user turn without a reply"}],
    ]
    data = [{"haystack_id": "H1", "host_question_id": "q1", "haystack_session_ids": ["s1", "s2"],
             "haystack_dates": ["2023/01/01 (Sun) 10:00", "2023/01/02 (Mon) 10:00"],
             "haystack_sessions": sessions, "questions": [{"question_id": "q1"}]}]
    p = tmp / "final.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def msgs(user_text, history=()):
    return [{"role": "system", "content": "You are an agent."}, *history, {"role": "user", "content": user_text}]


class DatasetTests(unittest.TestCase):
    def test_pairs_unpaired_and_flags_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            h = load_haystacks(synthetic_dataset_file(Path(d)))["H1"]
        self.assertEqual([p.assistant for p in h.pairs], ["Reply A\nwith a newline", "Reply ok", "Reply B é中"])
        self.assertEqual(h.unpaired_user_turns, 1)
        self.assertEqual(h.sessions, 2)

    def test_stray_assistant(self):
        pairs, unpaired, stray = build_pairs("s", [{"role": "assistant", "content": "hi"}])
        self.assertEqual((len(pairs), unpaired, stray), (0, 0, 1))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = ReplayState(load_haystacks(synthetic_dataset_file(Path(self.tmp.name))))
        self.state.start("H1")

    def tearDown(self):
        self.tmp.cleanup()

    def test_walks_turns_in_order(self):
        self.assertEqual(self.state.decide(msgs(LONG_A))[:2], (MATCH, "Reply A\nwith a newline"))
        self.assertEqual(self.state.decide(msgs("ok"))[:2], (MATCH, "Reply ok"))
        self.assertEqual(self.state.decide(msgs(LONG_B))[:2], (MATCH, "Reply B é中"))
        self.assertTrue(self.state.state()["done"])

    def test_wrapped_message_and_whitespace(self):
        wrapped = "[Tue 2026-12-01 10:00 UTC]   " + LONG_A.replace(" ", "  ") + "\n(sent via cli)"
        self.assertEqual(self.state.decide(msgs(wrapped))[0], MATCH)

    def test_retry_repeats_without_advancing(self):
        self.state.decide(msgs(LONG_A))
        decision, reply, _ = self.state.decide(msgs(LONG_A))
        self.assertEqual((decision, reply), (REPEAT, "Reply A\nwith a newline"))
        self.assertEqual(self.state.state()["next_turn"], 1)

    def test_summarization_prompt_embedding_the_turn_passes_through(self):
        self.state.decide(msgs(LONG_A))
        prompt = "Summarize this conversation:\n" + ("filler " * 600) + LONG_A
        self.assertEqual(self.state.decide(msgs(prompt))[0], PASSTHROUGH)
        self.assertEqual(self.state.state()["next_turn"], 1)

    def test_final_question_and_inactive_pass_through(self):
        self.assertEqual(self.state.decide(msgs("What degree did I graduate with?"))[0], PASSTHROUGH)
        self.state.stop()
        self.assertEqual(self.state.decide(msgs(LONG_A))[0], PASSTHROUGH)

    def test_short_turn_must_be_at_the_edge_not_just_inside(self):
        self.state.decide(msgs(LONG_A))  # next expected is "ok"
        self.assertEqual(self.state.decide(msgs("here is a long unrelated question that merely contains ok inside it"))[0],
                         PASSTHROUGH)
        self.assertEqual(self.state.decide(msgs("[10:00] ok"))[0], MATCH)

    def test_content_as_parts_list(self):
        m = [{"role": "user", "content": [{"type": "text", "text": LONG_A}]}]
        self.assertEqual(self.state.decide(m)[0], MATCH)

    def test_split_text_is_lossless(self):
        s = "abcé中" * 50
        self.assertEqual("".join(split_text(s, 7)), s)
        self.assertEqual(split_text("", 5), [""])


class FakeUpstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send({"choices": [{"message": {"role": "assistant", "content": "from-upstream"}}],
                    "auth_seen": self.headers.get("Authorization")})

    def do_GET(self):  # noqa: N802
        self._send({"object": "list", "data": [{"id": "real-model"}]})


API_KEY = "test-api-key-0123456789"
ADMIN_KEY = "test-admin-key-0123456789"
BEARER = {"Authorization": f"Bearer {API_KEY}"}
ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}


class AppTestCase(unittest.TestCase):
    """Builds the app around the synthetic dataset and a fake upstream."""
    api_key = API_KEY
    admin_key = ADMIN_KEY
    upstream_auth = "Bearer real-upstream-key"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        up_url = f"http://127.0.0.1:{self.upstream.server_address[1]}"
        state = ReplayState(load_haystacks(synthetic_dataset_file(Path(self.tmp.name))))
        self.log = Path(self.tmp.name) / "log.jsonl"
        self.app = create_app(Settings(state, up_url, self.upstream_auth, self.api_key, self.admin_key,
                                       self.log, 10, 0, []))
        self.client = TestClient(self.app)
        self.client.__enter__()  # runs the lifespan (creates the upstream HTTP client)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.upstream.shutdown()
        self.upstream.server_close()
        self.tmp.cleanup()

    def chat(self, user_text, headers=BEARER, **extra):
        return self.client.post("/v1/chat/completions", headers=headers,
                                json={"model": "m", "messages": msgs(user_text), **extra})


class AuthTests(AppTestCase):
    def test_health_is_open(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_model_routes_need_the_api_key(self):
        for headers in ({}, {"Authorization": "Bearer wrong-key-0123456789"}, {"Authorization": API_KEY},
                        {"Authorization": "Basic abc"}):
            r = self.chat(LONG_A, headers=headers)
            self.assertEqual(r.status_code, 401, headers)
            self.assertEqual(r.json()["error"]["code"], "invalid_api_key")
            self.assertEqual(r.headers["www-authenticate"], "Bearer")
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        self.assertEqual(self.client.get("/v1/models", headers=BEARER).status_code, 200)

    def test_rejected_request_does_not_touch_replay_state(self):
        self.client.post("/admin/start", headers=ADMIN, json={"haystack_id": "H1"})
        self.chat(LONG_A, headers={})
        self.assertEqual(self.client.get("/admin/state", headers=ADMIN).json()["next_turn"], 0)

    def test_separate_admin_key(self):
        body = {"haystack_id": "H1"}
        self.assertEqual(self.client.post("/admin/start", json=body).status_code, 401)
        self.assertEqual(self.client.post("/admin/start", headers=BEARER, json=body).status_code, 401)  # api key is not enough
        self.assertEqual(self.client.post("/admin/start", headers=ADMIN, json=body).status_code, 200)
        self.assertEqual(self.chat(LONG_A, headers=ADMIN).status_code, 401)  # admin key is not an api key
        self.assertEqual(self.client.get("/admin/state", headers=BEARER).status_code, 401)

    def test_client_key_is_not_forwarded_upstream(self):
        r = self.chat("What degree did I graduate with?")  # unmatched -> upstream
        self.assertEqual(r.json()["auth_seen"], "Bearer real-upstream-key")


class AuthWithoutUpstreamKeyTests(AppTestCase):
    upstream_auth = None

    def test_no_authorization_header_goes_upstream_at_all(self):
        self.assertIsNone(self.chat("What degree did I graduate with?").json()["auth_seen"])


class AdminFallsBackToApiKeyTests(AppTestCase):
    admin_key = None

    def test_admin_uses_the_api_key_when_there_is_no_admin_key(self):
        self.assertEqual(self.client.post("/admin/start", headers=BEARER, json={"haystack_id": "H1"}).status_code, 200)
        self.assertEqual(self.client.post("/admin/start", json={"haystack_id": "H1"}).status_code, 401)


class NoAuthModeTests(AppTestCase):
    api_key = None
    admin_key = None

    def test_everything_is_open(self):
        self.assertEqual(self.client.post("/admin/start", json={"haystack_id": "H1"}).status_code, 200)
        self.assertEqual(self.chat(LONG_A, headers={}).status_code, 200)


class AuthUnitTests(unittest.TestCase):
    def test_verify(self):
        self.assertTrue(verify(None, None))
        self.assertTrue(verify("k" * 20, "k" * 20))
        self.assertFalse(verify("k" * 20, "j" * 20))
        self.assertFalse(verify(None, "k" * 20))
        self.assertFalse(verify("", "k" * 20))
        self.assertTrue(verify("\u00e9" * 20, "\u00e9" * 20))

    def test_generate_and_strength(self):
        k1, k2 = generate_key(), generate_key()
        self.assertNotEqual(k1, k2)
        validate_key_strength(k1, "K")
        with self.assertRaises(ValueError):
            validate_key_strength("short", "K")


class ReplayOverHttpTests(AppTestCase):
    def test_full_flow(self):
        self.assertEqual(self.client.post("/admin/start", headers=ADMIN, json={"haystack_id": "nope"}).status_code, 404)
        self.assertEqual(self.client.post("/admin/start", headers=ADMIN, json={"haystack_id": "H1"}).status_code, 200)

        # streamed replay, exact text back
        r = self.chat(LONG_A, stream=True, stream_options={"include_usage": True})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        frames = [f[6:] for f in r.text.split("\n\n") if f.startswith("data: ")]
        self.assertEqual(frames[-1], "[DONE]")
        chunks = [json.loads(f) for f in frames[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        self.assertEqual(text, "Reply A\nwith a newline")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual([c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1], "stop")
        self.assertIn("usage", chunks[-1])

        # non-streaming replay
        self.assertEqual(self.chat("ok").json()["choices"][0]["message"]["content"], "Reply ok")

        # unmatched request goes to the upstream
        self.assertEqual(self.chat("What degree did I graduate with?").json()["choices"][0]["message"]["content"],
                         "from-upstream")
        self.assertIn("real-model", self.client.get("/v1/models", headers=BEARER).text)

        state = self.client.get("/admin/state", headers=ADMIN).json()
        self.assertEqual((state["next_turn"], state["stats"]["match"], state["stats"]["passthrough_unmatched"]),
                         (2, 2, 1))
        records = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([r["decision"] for r in records], ["match", "match", "passthrough"])

    def test_unparseable_body_is_forwarded(self):
        r = self.client.post("/v1/chat/completions", headers=BEARER, content=b"not json")
        self.assertEqual(r.json()["auth_seen"], "Bearer real-upstream-key")


class AdminNextAndDocsTests(AppTestCase):
    def test_next_previews_without_advancing(self):
        self.assertEqual(self.client.get("/admin/next", headers=ADMIN).status_code, 409)  # nothing active yet
        self.client.post("/admin/start", headers=ADMIN, json={"haystack_id": "H1"})
        for _ in range(2):  # asking twice must not move the pointer
            r = self.client.get("/admin/next", headers=ADMIN).json()
            self.assertEqual((r["turn"], r["user"], r["expected_reply"], r["done"]),
                             (0, LONG_A, "Reply A\nwith a newline", False))
        self.assertEqual(self.client.get("/admin/state", headers=ADMIN).json()["next_turn"], 0)
        # replaying the previewed text really returns the previewed reply
        self.assertEqual(self.chat(r["user"]).json()["choices"][0]["message"]["content"], r["expected_reply"])
        self.assertEqual(self.client.get("/admin/next", headers=ADMIN).json()["turn"], 1)

    def test_next_requires_admin_key_and_reports_done(self):
        self.assertEqual(self.client.get("/admin/next", headers=BEARER).status_code, 401)
        self.client.post("/admin/start", headers=ADMIN, json={"haystack_id": "H1"})
        for text in (LONG_A, "ok", LONG_B):
            self.chat(text)
        r = self.client.get("/admin/next", headers=ADMIN).json()
        self.assertEqual((r["done"], r["turn"], r["user"]), (True, None, None))

    def test_docs_describe_every_route(self):
        spec = self.app.openapi()
        chat = spec["paths"]["/v1/chat/completions"]["post"]
        self.assertTrue(chat["requestBody"]["required"])
        self.assertIn("example", chat["requestBody"]["content"]["application/json"])
        self.assertEqual({"200", "401", "502"}, set(chat["responses"]) - {"422"})
        self.assertIn("text/event-stream", chat["responses"]["200"]["content"])
        for path, ops in spec["paths"].items():
            for method, op in ops.items():
                ok = op["responses"]["200"]["content"]
                self.assertTrue(ok, f"{method} {path} has no documented 200 response")
                if path.startswith("/admin"):
                    self.assertIn("401", op["responses"], f"{method} {path}")
        self.assertIn("StateResponse", str(spec["paths"]["/admin/start"]["post"]["responses"]["200"]))
        self.assertTrue(self.client.get("/docs").status_code == 200)


class NoUpstreamTests(unittest.TestCase):
    def test_unmatched_gets_502_json(self):
        with tempfile.TemporaryDirectory() as d:
            state = ReplayState(load_haystacks(synthetic_dataset_file(Path(d))))
            state.start("H1")
            app = create_app(Settings(state, None, None, API_KEY, None, Path(d) / "l.jsonl", 10, 0, []))
            with TestClient(app) as c:
                r = c.post("/v1/chat/completions", headers=BEARER, json={"model": "m", "messages": msgs("hello?")})
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["error"]["code"], "no_upstream")


@unittest.skipUnless(DEFAULT_DATASET.exists(), "final dataset not built")
class RealDatasetTests(unittest.TestCase):
    def test_real_haystacks_replay_in_order(self):
        hs = load_haystacks()
        self.assertEqual(len(hs), 5)
        state = ReplayState(hs)
        for hid, h in hs.items():
            self.assertGreater(len(h.pairs), 100, hid)
            state.start(hid)
            for i, pair in enumerate(h.pairs):
                decision, reply, _ = state.decide(msgs(pair.user))
                self.assertEqual((decision, reply), (MATCH, pair.assistant), f"{hid} turn {i}")
            self.assertTrue(state.state()["done"])


if __name__ == "__main__":
    unittest.main()
