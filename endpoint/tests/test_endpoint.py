import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from llm_endpoint.dataset import DEFAULT_DATASET, build_pairs, load_haystacks
from llm_endpoint.replay import MATCH, PASSTHROUGH, REPEAT, ReplayState
from llm_endpoint.server import Config, build_server, split_text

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

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "from-upstream"}}],
                           "auth_seen": self.headers.get("Authorization")}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        body = b'{"object":"list","data":[{"id":"real-model"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def call(url, path, payload=None, headers=None, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url + path, data=data, method=method or ("POST" if data else "GET"),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        up_url = start(self.upstream)
        state = ReplayState(load_haystacks(synthetic_dataset_file(Path(self.tmp.name))))
        self.log = Path(self.tmp.name) / "log.jsonl"
        cfg = Config(state, up_url, "Bearer real-key", "s3cret", self.log, 10, 0, [])
        self.server = build_server("127.0.0.1", 0, cfg)
        self.url = start(self.server)

    def tearDown(self):
        self.server.shutdown()
        self.upstream.shutdown()
        self.tmp.cleanup()

    def test_full_flow(self):
        self.assertEqual(call(self.url, "/health")[0], 200)
        self.assertEqual(call(self.url, "/admin/start", {"haystack_id": "H1"})[0], 401)  # token required
        auth = {"X-Admin-Token": "s3cret"}
        self.assertEqual(call(self.url, "/admin/start", {"haystack_id": "nope"}, auth)[0], 404)
        self.assertEqual(call(self.url, "/admin/start", {"haystack_id": "H1"}, auth)[0], 200)

        # streamed replay, exact text back
        code, body = call(self.url, "/v1/chat/completions",
                          {"model": "m", "stream": True, "stream_options": {"include_usage": True},
                           "messages": msgs(LONG_A)})
        self.assertEqual(code, 200)
        frames = [f[6:] for f in body.split("\n\n") if f.startswith("data: ")]
        self.assertEqual(frames[-1], "[DONE]")
        chunks = [json.loads(f) for f in frames[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        self.assertEqual(text, "Reply A\nwith a newline")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual([c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1], "stop")
        self.assertIn("usage", chunks[-1])

        # non-streaming replay
        code, body = call(self.url, "/v1/chat/completions", {"model": "m", "messages": msgs("ok")})
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "Reply ok")

        # unmatched request goes to the upstream with the upstream's key
        code, body = call(self.url, "/v1/chat/completions",
                          {"model": "m", "messages": msgs("What degree did I graduate with?")},
                          {"Authorization": "Bearer placeholder"})
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "from-upstream")
        self.assertEqual(json.loads(body)["auth_seen"], "Bearer real-key")

        # models list comes from the upstream
        self.assertIn("real-model", call(self.url, "/v1/models")[1])

        state = json.loads(call(self.url, "/admin/state", headers=auth)[1])
        self.assertEqual((state["next_turn"], state["stats"]["match"], state["stats"]["passthrough_unmatched"]),
                         (2, 2, 1))
        records = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([r["decision"] for r in records], ["match", "match", "passthrough"])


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
