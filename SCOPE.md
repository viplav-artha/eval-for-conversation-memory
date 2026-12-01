# Scope: Conversation-memory evaluation of OpenClaw (baseline, no lossless-claw)

Status: ACTIVE. Created 2026-11-27. This file is the contract for the experiment.
Once the baseline run starts, the rules below are followed as written. Changes are
allowed only through the Amendments log at the bottom, never by silently editing.

## 0. Controlled-comparison rule (overrides every other section)

The experiment has two arms:
- Arm A (baseline): legacy context engine, lossless-claw NOT installed.
- Arm B (treatment): same sandbox, lossless-claw installed and set as the context engine.

The ONLY difference between the arms is the context engine. Everything else is identical.
A comparison between the arms is valid only if every item below holds. Any run that breaks
one is marked INVALID-PARITY and is not used.

1. Same inputs. The same scenario files, the same filler files (byte-identical, checksummed),
   the same turn order, and the same message wording in both arms.
2. Same model and settings. Model, provider, `thinking` level, `maxTokens`, and the
   context window (131072) are unchanged between arms. The model used to write
   summaries is the same in both arms (the session model). `summaryModel` and
   `summaryProvider` for lossless-claw stay unset so it cannot use a different model.
3. Same compaction trigger point, in tokens. Compaction must fire at the same absolute
   prompt size in both arms, not at the same nominal setting. The legacy trigger is read from
   the gateway log (`promptBudgetBeforeReserve`, last seen as 111072 tokens). The lossless-claw
   `contextThreshold` is then set so its trigger equals that token count (fraction =
   legacy trigger / 131072, about 0.847 for 111072). The default 0.75 is NOT used, because it
   would trigger earlier than legacy and make the arms unequal. If the plugin measures its
   fraction against a different base (for example the budget instead of the full window),
   the value is corrected until the observed trigger matches.
   The match is verified in a calibration run before any scored run (section 7a).
4. Same trigger timing. Compaction must fire at the same turn in both arms. Lossless-claw
   runs with `proactiveThresholdCompactionMode: inline` (not the default `deferred`), so it
   does not postpone its compaction to a later turn.
5. One compaction, one summary. Each scored run must contain exactly one compaction event,
   so all the pre-trigger context goes into a single summary in both arms. The filler is sized
   so the prompt crosses the trigger once, at a planned turn K, and the post-compaction
   prompt plus the remaining turns stays below the trigger, so a second compaction never
   fires. A run with zero or two or more compactions is INVALID-PARITY.
6. Same content is compacted. The planted facts must lie inside the part that gets
   summarized in both arms (older than the protected recent tail). Lossless-claw protects
   the last `freshTailCount` messages (README example: 64). The scenarios keep the facts
   far enough back, and the recall turn after compaction, so that this holds in both arms.
   The tail sizes of the two engines are recorded, and any difference is reported.
7. Same starting state. A fresh session id per run, the same sandbox, and the same plugin
   list apart from lossless-claw. The heartbeat and any cron job's activity is logged for
   both arms.
8. Order and drift. Runs alternate between arms where possible (A, B, A, B...) so time of day,
   endpoint latency and model drift hit both arms equally. If switching arms needs a gateway
   restart, the runs are batched per arm and the date, time and endpoint latency are recorded.

What cannot be made identical, and is reported instead of hidden:
- The text of the summary. Both arms use the same model, but the model is not deterministic and
  the two engines use different summarization prompts and structures.
- The size of the protected recent tail and the summary format.
- The model's own variance between runs, which is why each scenario is run 5 times per arm.

Parity is checked and recorded for every run in `results/<run-id>/parity.json`: trigger tokens
observed, turn index of the compaction, number of compaction events, model, settings, filler
checksums.

## 1. Objective

Measure how OpenClaw behaves on long conversations WITHOUT the lossless-claw plugin
(legacy context engine), so a later run with lossless-claw can be compared fairly.

Primary question: when a conversation grows past the point where compaction fires,
does the agent still correctly recall facts stated early in the conversation?

Secondary questions: latency per turn, token usage per turn, and reliability
(overflows, errors, compaction loops).

## 2. System under test (frozen for the baseline)

| Item | Value |
|---|---|
| Host | VM `nemoclaw-test-2` |
| Sandbox | `nemoclaw-test` |
| OpenClaw | 2026.9.1 |
| Model | `moonshotai.kimi-k2.5` via `compatible-anthropic-endpoint` |
| Context window | 131072 tokens (from `openclaw.json`), `maxTokens` 4096 |
| Context engine | Arm A: `legacy` (lossless-claw uninstalled on 2026-11-26). Arm B: `lossless-claw` 1.0.0, with the trigger matched to Arm A (section 0). |
| Plugins | Whatever is enabled now. Record `openclaw plugins list` at the start of each run. |

Rule: nothing in this table changes during a run, except the context-engine row between the
two arms. If anything else changes between runs, the run is labelled with the new value and
is not compared to earlier runs.

## 3. In scope

- Scripted conversations sent through `nemoclaw nemoclaw-test exec -- openclaw agent`
  with an explicit `--session-id`.
- Planted facts, filler text that pushes the prompt past the compaction point, and recall questions.
- Collecting timing, token and log data for each turn.
- Scoring each answer with an evaluator that compares it to the dataset's real answer
  (section 6A).

## 4. Out of scope

- Any change to the production bot or any production system.
- Delivering messages to WhatsApp or any channel. Never pass `--deliver`.
- Changing the model, provider, policies, image or plugins during a run. The only allowed
  difference between the arms is the context engine (section 0).
- Judging anything other than "does the answer match the dataset's real answer". The
  evaluator in section 6A does that and nothing else.
- Fixing OpenClaw or NemoClaw bugs found along the way. They are logged, not fixed here.

## 5. Hard rules

1. VM only. All runs target sandbox `nemoclaw-test` on this VM.
2. No `--deliver`, no WhatsApp sends, no external messages.
3. Every run uses a fresh session id of the form `eval-<scenario>-<run#>-<date>`.
   Session ids are never reused.
4. No commits or pushes from the VM. Everything stays uncommitted in this directory.
5. Only read-only Artha DFS tools, if any scenario touches them. In this baseline none do.
6. Prompts, planted facts and expected answers are written before the run and not edited
   after seeing results.
7. Every run is recorded, including failed and weird ones. No run is dropped or rerun
   to get a better number. A rerun is allowed only when it is logged as a rerun, with the
   reason, next to the original result.
8. No config change and no gateway restart between runs of the same series. Restarts
   take several minutes here because the gateway drains active work first.
9. The experiment is followed through to the end of section 8 regardless of how the early
   results look. Bad baseline results are still the baseline.
10. Secrets: no API keys or tokens in this directory. Transcripts may contain test content
    only, never real user data.

## 6. Scenarios (SUPERSEDED for scored runs by section 6A; S1 is kept only as a sanity check)

All scenarios use synthetic facts. Filler is varied text, not repeated paragraphs.
Each scenario is run 5 times.

| ID | Name | Shape | Purpose |
|---|---|---|---|
| S1 | short-recall | Plant 5 facts, 2 unrelated questions, recall | Sanity check. No compaction expected. |
| S2 | long-recall | Plant 5 facts in turn 1, then filler turns to about 125k tokens total, then recall | Main test. Compaction must fire before the recall question. |
| S3 | late-fact | Plant facts in the middle and at the end of the filler, then recall everything | Checks whether recent facts survive better than early ones. |

Planted facts per scenario: 5 key-value facts (codename, deadline, owner, vendor, city style).
Recall is scored per fact: 1 if the exact value appears in the answer, else 0.

## 6A. Experiment procedure (dataset-based; this is the scored experiment)

### Dataset

LongMemEval_S, file `longmemeval_s_cleaned.json`.
- Source: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
- Local copy: `dataset/original/longmemeval_s_cleaned.json`, 277,383,467 bytes,
  sha256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
- 500 instances. Each instance has: a `question`, its real `answer`, a `question_type`,
  a `haystack_sessions` list (about 40 chat sessions, about 115k tokens in the dataset
  authors' Llama 3 count), and `answer_session_ids`. Turns that contain the evidence
  are marked `has_answer: true`.
- Each question has its OWN haystack. Haystacks are never shared between questions and
  the whole file is never loaded into OpenClaw.

### Procedure for one question (one instance = one run)

1. Pick the question instance from the fixed question list (see "Question selection").
2. Launch ONE fresh OpenClaw session for it, with a new id
   `eval-<question_id>-<arm>-<run#>-<date>`.
3. Fill that session with that question's haystack. Replay `haystack_sessions` into the
   session in order, until the context is full enough that the summarization (compaction)
   is triggered.
4. Confirm from the gateway log that compaction fired exactly once, and record the prompt
   size at which it fired. If it did not fire after the full haystack was replayed, the run
   is INVALID-NO-COMPACTION, unless the calibration step defined a fixed neutral padding
   for this case (same padding in both arms).
5. Only after compaction has completed, send the question: one message containing the
   dataset's `question`, and nothing else. One question per session. No other question is
   ever asked in that session.
6. Capture the model's answer verbatim from the endpoint, with latency and token counts.
7. Evaluate: the evaluator compares the model's answer to the dataset's real `answer`
   (and the question's type) and returns correct or incorrect with a short reason.
8. Save everything to `results/<run-id>/` (haystack checksum, compaction log lines,
   question, model answer, real answer, evaluator output, parity.json) and discard the
   session. The next question starts in a new session.

### Evaluator rules

- The same evaluator, the same model, the same prompt and the same settings are used for
  both arms. They are fixed before calibration and do not change afterwards.
- The evaluator sees only the question, the real answer and the model's answer. It is not
  told which arm produced the answer.
- The evaluator is not the model under test (Kimi K2.5).
- The evaluator's output is saved verbatim. A random sample of 5 judgments per arm is
  checked by hand and the result is recorded.
- Default candidate: the dataset authors' own evaluation script (`evaluate_qa.py` in
  https://github.com/xiaowu0162/LongMemEval), which uses question-type specific
  prompts. Its judge model is OPEN ITEM 3.

### Question selection

- A stratified sample from the 500 instances: questions spread across every
  `question_type`, including abstention questions (ids ending in `_abs`).
- Drawn with a recorded random seed, written to `scenarios/questions.json` with the question
  ids and a checksum BEFORE any run, and never edited afterwards.
- Both arms use exactly the same list.

### Evidence check (parity rule 6 in practice)

For every run, check from `answer_session_ids` and `has_answer` that the evidence turns
lie in the part of the history that was compacted, not in the protected recent tail. A run
where the evidence is still in the tail is INVALID-PARITY and is reported.

### Metrics

- Accuracy: share of questions the evaluator marks correct, overall and per `question_type`,
  per arm. Abstention questions are reported separately.
- Compaction: fired yes/no, number of events, prompt tokens before and after.
- Latency and token usage per question, and errors or timeouts.

### Open items (must be decided and recorded in the Amendments log before calibration)

1. Number of questions N (planned about 30) and repeats per question per arm. Both are set
   after one pilot question gives the real token count and cost. The pilot is not scored.
2. Replay method for step 3: either send the haystack through `openclaw agent` turn by
   turn (a model call per turn), or write it into the session transcript directly. It is
   not yet tested whether the second is supported. Whichever is chosen is used identically
   in both arms.
3. The evaluator's judge model and prompt (section "Evaluator rules").
4. Whether fixed neutral padding is needed to make compaction fire once (step 4).

## 7. Method

1. Generate filler files of about 30k tokens each (about 120 KB, roughly 4 characters per
   token) and send them with `--message-file`. Ask for a one-line reply to each filler turn.
2. Send turns in order on one session id. Do not interleave other work on that session.
3. After each turn, record: wall-clock time, reply text, and the gateway log lines for that
   turn (`estimatedPromptTokens`, `promptBudgetBeforeReserve`, compaction events,
   `model-fetch elapsedMs`).
4. Compaction check for S2 and S3: `estimatedPromptTokens` must rise above the budget and
   a compaction event must appear in the log before the recall turn. If it does not,
   the run is marked INVALID-NO-COMPACTION and more filler is added in a logged rerun.
5. Record `openclaw plugins list`, the config values in section 2, and the gateway start
   time at the start of every series.
6. Save raw outputs under `results/<run-id>/`.

7a. Calibration before any scored run (both arms). Send a fixed calibration conversation
that grows in known steps and note the exact prompt size at which compaction fires in each arm.
Arm B's `contextThreshold` is adjusted until its trigger matches Arm A's within 2% of the
window (about 2.6k tokens) and fires at the same planned turn. The calibration runs and the
final threshold value are saved in `results/calibration/`. Scored runs do not start until this
passes. Calibration runs are not scored.

Known noise source: the heartbeat cron job shares the gateway and has run an oversized
session (about 170k estimated tokens against a 111k budget). Its log lines are recorded
but kept separate from the eval sessions, and the heartbeat is not paused unless it blocks
a run (amendment required).

## 8. Metrics and completion

Per run:
- Recall score per fact, and per scenario: facts recalled out of 5.
- Turn latency (seconds), and input and output tokens when available.
- Compaction fired (yes/no), and prompt tokens before and after it.
- Errors, timeouts and overflow events.

Per scenario (5 runs): mean and range of recall, median latency.

The experiment is complete when S1, S2 and S3 each have 5 valid recorded runs in BOTH arms
(parity checks passed) and a summary table is written to `results/SUMMARY.md`. S1 is a
sanity check with no compaction expected, so rule 5 of section 0 applies to S2 and S3 only
(S1 must have zero compactions in both arms). Results are reported as they are, with no
pass/fail threshold set in advance. Both arms use the same scenarios and the same scoring.
Arm A runs first and is the baseline. Arm B starts only after calibration (section 7a).

## 9. Stop conditions

Stop and report to the user, instead of pushing on, if:
- the sandbox or gateway is unreachable for more than 15 minutes,
- a run would require breaking a hard rule in section 5,
- a message could reach WhatsApp or production,
- disk or the model endpoint cost grows far beyond what section 7 predicts
  (expected: about 300k input tokens for each long run).

## 10. Data left over from earlier work

- `/sandbox/.openclaw/lcm.db` (and `-wal`, `-shm`) from the lossless-claw test is still on
  disk. The legacy engine does not read it. It stays untouched and is noted here so
  nobody mistakes it for eval data.
- Earlier test session `lcm-test-1` is not part of this experiment.

## 11. Amendments log

| Date | Change | Reason | Approved by |
|---|---|---|---|
| 2026-11-27 | Added section 0 (controlled-comparison rule), calibration step 7a, and two-arm completion criteria | User asked that both setups be identical, with compaction triggering at the same point and one summary. Made before any run started. | User |
| 2026-11-27 | Added section 6A (LongMemEval_S, one fresh session per question, fill with its haystack until compaction fires, ask the question, evaluator checks against the real answer). Section 6 scenarios S2 and S3 superseded. Evaluator now allowed (sections 3 and 4 updated). | User described the procedure and asked for an evaluator. Made before any run started. | User |
