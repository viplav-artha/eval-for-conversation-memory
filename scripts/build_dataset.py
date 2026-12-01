#!/usr/bin/env python3
"""Build our derived dataset from LongMemEval_S: few haystacks, several questions each.

Idea (see SCOPE.md, section 6A):
  * Pick N "host" instances. Each keeps its own haystack and its own question.
  * Other instances donate extra questions to the hosts. A donated question brings its real
    answer AND its evidence sessions (answer_session_ids), because without the evidence the
    host haystack could not answer it.
  * To keep each haystack at its original size, the same amount of filler is removed from the
    host haystack. Sessions are then sorted by their timestamps again.
  * The result: N haystacks with (1 + borrowed) questions each, all with original answers.

Usage:
    python3 scripts/build_dataset.py                    # 5 hosts x (1 + 5 borrowed) = 30 questions
    python3 scripts/build_dataset.py --hosts 5 --borrow-per-host 5 --seed 42
    python3 scripts/build_dataset.py --force            # overwrite an existing build

Output (dataset/final/):
    longmemeval_s_merged.json         the derived dataset (+ .sha256)
    manifest.json                     seed, args, what was moved/removed, checks, warnings

Notes:
  * The `has_answer` flags are kept in the output so the evidence can be checked. They MUST be
    stripped before a haystack is replayed into OpenClaw, or the model would see them.
  * Token counts are estimates (tiktoken if installed, otherwise chars/4). The real count with
    Kimi's tokenizer is measured in calibration.
  * The whole 277 MB input is loaded into memory (roughly 1-2 GB of RAM).
  * By default hosts and donors are limited to the single-session question types. Knowledge-update,
    temporal-reasoning and multi-session questions depend on the whole history and on dates, so
    mixing other people's sessions into them can change the correct answer.
  * Per SCOPE.md the final dataset is fixed before any run: this script refuses to overwrite an
    existing build unless --force is given.
Standard library only (tiktoken is optional). Python 3.10+.
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "dataset" / "original" / "longmemeval_s_cleaned.json"
DEFAULT_OUT = ROOT / "dataset" / "final"
OUT_NAME = "longmemeval_s_merged.json"
SAFE_TYPES = ["single-session-user", "single-session-assistant", "single-session-preference"]
DATE_FMT = "%Y/%m/%d (%a) %H:%M"
REQUIRED = ["question_id", "question_type", "question", "answer", "question_date",
            "haystack_session_ids", "haystack_dates", "haystack_sessions", "answer_session_ids"]

try:  # optional, only for better token estimates
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    TOKEN_METHOD = "tiktoken cl100k_base"

    def count_tokens(text: str) -> int:
        return len(_enc.encode(text, disallowed_special=()))
except Exception:  # noqa: BLE001
    TOKEN_METHOD = "chars/4 estimate"

    def count_tokens(text: str) -> int:
        return (len(text) + 3) // 4

_session_token_cache: dict[str, int] = {}


def session_tokens(sid: str, session: list) -> int:
    if sid not in _session_token_cache:
        _session_token_cache[sid] = sum(count_tokens(t["content"]) for t in session)
    return _session_token_cache[sid]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def is_abs(x: dict) -> bool:
    return x["question_id"].endswith("_abs")


def haystack_tokens(x: dict) -> int:
    return sum(session_tokens(s, sess) for s, sess in zip(x["haystack_session_ids"], x["haystack_sessions"]))


def evidence_ok(x: dict) -> bool:
    return bool(x["answer_session_ids"]) and all(s in x["haystack_session_ids"] for s in x["answer_session_ids"])


def round_robin(by_type: dict, types: list, used: set):
    """Yield instances cycling over the types, skipping ones already used."""
    queues = {t: [x for x in by_type.get(t, []) if x["question_id"] not in used] for t in types}
    while any(queues.values()):
        for t in types:
            if queues[t]:
                yield queues[t].pop(0)


def make_entry(sid, date, session, kind, qid, order):
    return {"sid": sid, "date": date, "dt": datetime.strptime(date.strip(), DATE_FMT),
            "session": session, "tokens": session_tokens(sid, session),
            "kind": kind, "qid": qid, "order": order}


def sorted_entries(entries: list) -> list:
    return sorted(entries, key=lambda e: (e["dt"], e["order"]))


def turns_after(entries: list, evidence_ids: list) -> int:
    """Number of chat turns after the last evidence session of a question."""
    pos = {e["sid"]: i for i, e in enumerate(entries)}
    last = max(pos[s] for s in evidence_ids)
    return sum(len(e["session"]) for e in entries[last + 1:])


def build_group(gi, host, by_type, used, args, rng, stats):
    import copy
    host_ev = set(host["answer_session_ids"])
    entries = []
    for i, (sid, date, sess) in enumerate(zip(host["haystack_session_ids"], host["haystack_dates"],
                                              host["haystack_sessions"])):
        kind = "host_evidence" if sid in host_ev else "filler"
        entries.append(make_entry(sid, date, copy.deepcopy(sess), kind, host["question_id"] if sid in host_ev else None, i))
    original_tokens = sum(e["tokens"] for e in entries)
    next_order = len(entries)

    questions = [{
        "question_id": host["question_id"], "question_type": host["question_type"],
        "question": host["question"], "answer": host["answer"], "question_date": host["question_date"],
        "answer_session_ids": list(host["answer_session_ids"]), "origin": "host",
    }]
    group_sids = {e["sid"] for e in entries}
    borrowed = []

    for cand in round_robin(by_type, args.borrow_types, used):
        if len(borrowed) >= args.borrow_per_host:
            break
        if any(s in group_sids for s in cand["answer_session_ids"]):
            stats["skipped_duplicate_session"] += 1
            continue
        new = []
        for sid in cand["answer_session_ids"]:
            i = cand["haystack_session_ids"].index(sid)
            new.append(make_entry(sid, cand["haystack_dates"][i], copy.deepcopy(cand["haystack_sessions"][i]),
                                  "borrowed_evidence", cand["question_id"], next_order))
            next_order += 1
        trial = sorted_entries(entries + new)
        all_q = questions + [{"question_id": cand["question_id"], "answer_session_ids": cand["answer_session_ids"]}]
        if any(turns_after(trial, q["answer_session_ids"]) < args.min_turns_after for q in all_q):
            stats["skipped_evidence_too_late"] += 1
            continue
        entries = trial
        group_sids |= {e["sid"] for e in new}
        used.add(cand["question_id"])
        borrowed.append(cand["question_id"])
        questions.append({
            "question_id": cand["question_id"], "question_type": cand["question_type"],
            "question": cand["question"], "answer": cand["answer"], "question_date": cand["question_date"],
            "answer_session_ids": list(cand["answer_session_ids"]), "origin": "borrowed",
        })
    if len(borrowed) < args.borrow_per_host:
        sys.exit(f"Group {gi}: only found {len(borrowed)} usable donor questions "
                 f"(wanted {args.borrow_per_host}). Candidate skips so far: {stats}. "
                 f"Lower --borrow-per-host or --min-turns-after.")

    # remove filler so the haystack returns to about its original size
    added = sum(e["tokens"] for e in entries if e["kind"] == "borrowed_evidence")
    tol = args.tolerance * original_tokens
    removable = [e for e in entries if e["kind"] == "filler"]
    rng.shuffle(removable)
    removed, removed_ids = 0, []
    for e in removable:
        if removed >= added - tol:
            break
        if removed + e["tokens"] > added + tol:
            continue
        # never remove a filler session if that would leave a question too close to the end
        trial = [x for x in entries if x["sid"] not in set(removed_ids) and x["sid"] != e["sid"]]
        if any(turns_after(trial, q["answer_session_ids"]) < args.min_turns_after for q in questions):
            stats["skipped_filler_would_break_tail"] += 1
            continue
        removed += e["tokens"]
        removed_ids.append(e["sid"])
    entries = [x for x in entries if x["sid"] not in set(removed_ids)]
    entries = sorted_entries(entries)

    final_tokens = sum(e["tokens"] for e in entries)
    deviation = (final_tokens - original_tokens) / original_tokens

    # hard checks
    problems = []
    ids = [e["sid"] for e in entries]
    if len(ids) != len(set(ids)):
        problems.append("duplicate session ids in the merged haystack")
    per_q = {}
    for q in questions:
        if not all(s in ids for s in q["answer_session_ids"]):
            problems.append(f"{q['question_id']}: evidence session missing from merged haystack")
            continue
        marked = sum(1 for e in entries if e["sid"] in q["answer_session_ids"]
                     for t in e["session"] if t.get("has_answer"))
        if marked == 0 and not q["question_id"].endswith("_abs"):
            problems.append(f"{q['question_id']}: no has_answer turn left in its evidence")
        ta = turns_after(entries, q["answer_session_ids"])
        per_q[q["question_id"]] = ta
        if ta < args.min_turns_after:
            problems.append(f"{q['question_id']}: only {ta} turns after its evidence "
                            f"(min {args.min_turns_after})")
    if abs(deviation) > args.max_token_deviation:
        problems.append(f"haystack size is {deviation:+.1%} from the original "
                        f"(limit {args.max_token_deviation:.0%})")

    # soft warning: a question dated before some session in its haystack
    latest = max(e["dt"] for e in entries)
    early_q = [q["question_id"] for q in questions
               if datetime.strptime(q["question_date"].strip(), DATE_FMT) < latest]

    group = {
        "haystack_id": f"H{gi}",
        "host_question_id": host["question_id"],
        "haystack_session_ids": ids,
        "haystack_dates": [e["date"] for e in entries],
        "haystack_sessions": [e["session"] for e in entries],
        "questions": questions,
    }
    info = {
        "haystack_id": f"H{gi}", "host_question_id": host["question_id"],
        "borrowed_question_ids": borrowed,
        "moved_evidence_session_ids": [e["sid"] for e in entries if e["kind"] == "borrowed_evidence"],
        "removed_filler_session_ids": removed_ids,
        "sessions": len(entries), "turns": sum(len(e["session"]) for e in entries),
        "tokens_original": original_tokens, "tokens_final": final_tokens,
        "token_deviation": round(deviation, 4),
        "turns_after_evidence": per_q,
        "warnings_question_dated_before_a_session": early_q,
        "problems": problems,
    }
    return group, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--hosts", type=int, default=5, help="number of haystacks to keep")
    ap.add_argument("--borrow-per-host", type=int, default=5, help="extra questions per haystack")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host-types", nargs="+", default=SAFE_TYPES)
    ap.add_argument("--borrow-types", nargs="+", default=SAFE_TYPES)
    ap.add_argument("--host-size-band", type=float, default=0.10,
                    help="hosts must be within this fraction of the median haystack size")
    ap.add_argument("--min-turns-after", type=int, default=100,
                    help="evidence must have at least this many turns after it (keeps it out of the recent tail)")
    ap.add_argument("--tolerance", type=float, default=0.02,
                    help="aim for the haystack to return to its original size within this fraction")
    ap.add_argument("--max-token-deviation", type=float, default=0.05,
                    help="hard limit on size change versus the original haystack")
    ap.add_argument("--force", action="store_true", help="overwrite an existing build")
    args = ap.parse_args()

    out_file, manifest_file = args.out_dir / OUT_NAME, args.out_dir / "manifest.json"
    if (out_file.exists() or manifest_file.exists()) and not args.force:
        sys.exit(f"{out_file} already exists. The final dataset is fixed before runs (SCOPE.md). "
                 f"Use --force only to rebuild deliberately.")
    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}\nRun scripts/download_dataset.py first.")

    print(f"Loading {args.input} ...")
    data = json.load(open(args.input))
    missing = [k for k in REQUIRED if k not in data[0]]
    if missing:
        sys.exit(f"Input is missing expected fields {missing}. Fields found: {list(data[0].keys())}")
    print(f"{len(data)} instances; token method: {TOKEN_METHOD}")

    rng = random.Random(args.seed)

    # --- choose hosts: right type, normal size, round-robin over types ---
    def own_turns_after(x):
        ents = sorted_entries([make_entry(s, d, ss, "f", None, i) for i, (s, d, ss) in enumerate(
            zip(x["haystack_session_ids"], x["haystack_dates"], x["haystack_sessions"]))])
        return turns_after(ents, x["answer_session_ids"])

    hosts_pool = [x for x in data if x["question_type"] in args.host_types and not is_abs(x) and evidence_ok(x)]
    n_all = len(hosts_pool)
    # a host whose own evidence is already near the end of its haystack can never pass the tail check
    hosts_pool = [x for x in hosts_pool if own_turns_after(x) >= args.min_turns_after]
    print(f"host candidates: {len(hosts_pool)} of {n_all} have >= {args.min_turns_after} turns after their own evidence")
    sizes ={x["question_id"]: haystack_tokens(x) for x in hosts_pool}
    med = statistics.median(sizes.values())
    band = [x for x in hosts_pool if abs(sizes[x["question_id"]] - med) <= args.host_size_band * med]
    host_by_type = {}
    for x in band:
        host_by_type.setdefault(x["question_type"], []).append(x)
    for lst in host_by_type.values():
        rng.shuffle(lst)
    hosts = []
    for x in round_robin(host_by_type, args.host_types, set()):
        hosts.append(x)
        if len(hosts) == args.hosts:
            break
    if len(hosts) < args.hosts:
        sys.exit(f"Only {len(hosts)} suitable hosts found (median size {med:.0f} tokens).")
    used = {h["question_id"] for h in hosts}

    # --- donor pool ---
    donor_by_type = {}
    for x in data:
        if x["question_id"] in used or x["question_type"] not in args.borrow_types:
            continue
        if is_abs(x) or not evidence_ok(x):
            continue
        donor_by_type.setdefault(x["question_type"], []).append(x)
    for lst in donor_by_type.values():
        rng.shuffle(lst)

    stats = {"skipped_duplicate_session": 0, "skipped_evidence_too_late": 0,
             "skipped_filler_would_break_tail": 0}
    groups, infos = [], []
    for gi, host in enumerate(hosts, start=1):
        g, info = build_group(gi, host, donor_by_type, used, args, rng, stats)
        groups.append(g)
        infos.append(info)

    # check BEFORE writing anything: a bad build must not be left on disk
    bad = [(i["haystack_id"], p) for i in infos for p in i["problems"]]
    if bad:
        for hid, p in bad:
            print(f"PROBLEM {hid}: {p}", file=sys.stderr, flush=True)
        print("\nBUILD HAS PROBLEMS. Nothing was written. Fix the options and run again.",
              file=sys.stderr, flush=True)
        return 1

    # --- write ---
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(groups, open(out_file, "w"), indent=1)
    digest = sha256_of(out_file)
    (args.out_dir / f"{OUT_NAME}.sha256").write_text(f"{digest}  {OUT_NAME}\n")
    all_ids = [q["question_id"] for g in groups for q in g["questions"]]
    manifest = {
        "built_with": "scripts/build_dataset.py",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "input_sha256": sha256_of(args.input),
        "output_sha256": digest,
        "token_method": TOKEN_METHOD,
        "median_host_pool_tokens": med,
        "haystacks": len(groups),
        "questions_total": len(all_ids),
        "unique_questions": len(set(all_ids)) == len(all_ids),
        "candidate_skips": stats,
        "groups": infos,
    }
    json.dump(manifest, open(manifest_file, "w"), indent=1)

    # --- report ---
    print(f"\nWrote {out_file}  ({out_file.stat().st_size / 1e6:.1f} MB)\n      sha256 {digest}")
    print(f"Wrote {manifest_file}\n")
    print(f"{'haystack':8} {'host question':14} {'sessions':>8} {'turns':>6} {'tokens(orig->final)':>22} {'questions':>9}")
    for g, i in zip(groups, infos):
        print(f"{i['haystack_id']:8} {i['host_question_id']:14} {i['sessions']:8d} {i['turns']:6d} "
              f"{i['tokens_original']:>10d} -> {i['tokens_final']:<8d} {len(g['questions']):9d}")
    print(f"\ntotal questions: {len(all_ids)} | candidate skips: {stats}")
    for i in infos:
        if i["warnings_question_dated_before_a_session"]:
            print(f"note {i['haystack_id']}: {len(i['warnings_question_dated_before_a_session'])} question(s) are "
                  f"dated before the latest session in the haystack (soft warning, see manifest)")
    print("\nAll hard checks passed. Review the borrowed questions in manifest.json by hand before using the dataset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
