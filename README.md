# eval-for-conversation-memory

Evaluation of how OpenClaw handles long conversations with and without the lossless-claw
context engine, using a derived version of LongMemEval_S. The rules of the experiment are in
[`SCOPE.md`](SCOPE.md).

```
SCOPE.md            experiment scope, rules, procedure (read this first)
dataset/
  original/         unchanged LongMemEval_S (NOT in git: 277 MB; only its checksum is)
  final/            our derived dataset: 5 haystacks x 6 questions, plus manifest.json
scripts/
  download_dataset.py   fetch the original from Hugging Face into dataset/original/
  build_dataset.py      build dataset/final/ from the original
endpoint/           fake chat-completions endpoint that replays the haystack's assistant replies
  src/llm_endpoint/   dataset.py, replay.py, openai_format.py, passthrough.py, auth.py, server.py
  tests/
```

## Test the endpoint

Python 3.10+. The endpoint is a FastAPI app (installs `fastapi`, `uvicorn`, `httpx`). The final dataset is
already in the repo, so the original download is not needed for this.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e endpoint

python -m unittest discover -s endpoint/tests -v     # 27 tests, includes a replay of all 5 real haystacks
python -m llm_endpoint.server --check-dataset        # what each haystack looks like
```

### Run it (with the static API key)

The server needs a key and refuses to start without one. Make one and start the server:

```bash
export LLM_ENDPOINT_API_KEY=$(python -m llm_endpoint.server --gen-key)
python -m llm_endpoint.server --port 8765 &         # add --upstream <real endpoint URL> for passthrough
# local testing without a key:  python -m llm_endpoint.server --no-auth
```

Clients send `Authorization: Bearer $LLM_ENDPOINT_API_KEY`. `/health` is open. Optionally set
`LLM_ENDPOINT_ADMIN_KEY` to protect `/admin/*` with a different key (the normal key then does not open it).

### Test it in the browser (http://127.0.0.1:8765/docs)

1. Click **Authorize**, paste the key (just the key, no "Bearer"), click **Authorize**, then **Close**.
2. `POST /admin/start` -> **Try it out**, body `{"haystack_id": "H1"}`, **Execute**.
3. `GET /admin/next` -> **Execute**. Copy the `user` text. This route only looks, it never advances.
4. `POST /v1/chat/completions` -> **Try it out**. In the body, replace the placeholder in `content` with that
   `user` text, **Execute**. The reply is the dataset's original assistant text (same as `expected_reply`).
5. `GET /admin/next` again shows turn 1; `GET /admin/state` shows `stats.match` going up.
   Sending any other text returns 502 (no upstream) or goes upstream if `--upstream` is set.

Every route lists its possible responses (200, 401, 404, 409, 502) with examples on that page.

The same flow with curl:

```bash
H="Authorization: Bearer $LLM_ENDPOINT_API_KEY"
curl -s -H "$H" -XPOST localhost:8765/admin/start -H 'Content-Type: application/json' -d '{"haystack_id":"H1"}'
curl -s -H "$H" localhost:8765/admin/state

# stream the first haystack turn (use the first user turn of H1 from dataset/final/*.json)
curl -sN -H "$H" localhost:8765/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"replay","stream":true,
  "messages":[{"role":"user","content":"<first user turn of H1>"}]}'
```

Requests that are not the next haystack turn (compaction summaries, the final question) are forwarded to
`--upstream <real endpoint URL>`; without an upstream they get a 502. The client's key is never sent upstream;
use `--upstream-auth-env VAR` to give the upstream its own `Authorization` value. Every decision can be logged
with `--log-file`.

## Rebuild the data

```bash
python3 scripts/download_dataset.py     # needs network; verifies size and sha256
python3 scripts/build_dataset.py --force
```

## Data note

The data is derived from LongMemEval (https://github.com/xiaowu0162/LongMemEval,
https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned). Check its license before sharing this
repository beyond internal use.
