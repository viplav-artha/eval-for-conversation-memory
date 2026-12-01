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
  src/llm_endpoint/   dataset.py, replay.py, passthrough.py, server.py
  tests/
```

## Test the endpoint

Python 3.10+, standard library only. The final dataset is already in the repo, so the original
download is not needed for this.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e endpoint

python -m unittest discover -s endpoint/tests -v     # 12 tests, includes a replay of all 5 real haystacks
python -m llm_endpoint.server --check-dataset        # what each haystack looks like
```

Run the server and replay a haystack by hand (no upstream is needed to try the replay itself):

```bash
python -m llm_endpoint.server --port 8765 &
curl -s -XPOST localhost:8765/admin/start -d '{"haystack_id":"H1"}'
curl -s localhost:8765/admin/state

# stream the first haystack turn (use the user text of the first turn in dataset/final/*.json)
curl -sN localhost:8765/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"replay","stream":true,
  "messages":[{"role":"user","content":"<first user turn of H1>"}]}'
```

Requests that are not the next haystack turn (compaction summaries, the final question) are forwarded
to `--upstream <real endpoint URL>`; without an upstream they get a 502. Every decision can be logged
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
