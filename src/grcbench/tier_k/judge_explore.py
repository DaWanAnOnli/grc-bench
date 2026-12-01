"""`./gb tier-k judge-x DIR` and `./gb tier-k judges DIR ...`: exploratory Tier-K judges, one record per judge.

The registered judge is MiniMax-M3 (fallback Kimi K2.6; `./gb tier-k judge`, judge_run). It grades no test
answer before it passes calibration, and until then no judge score is reported (pre-registration §5.1,
§10); Anthropic models are not on the panel (§4). This module lets any other judge grade a routed run for
an internal, preliminary reading, beside the registered judge and without touching its files:

  * the same requests: the run's judge queue, checked as `./gb tier-k judge` checks it (judge_run.load_work:
    rules version, rubric copy, every answer routed again, the queue rebuilt by the current template).
    A test-split run needs --allow-test. No calibration is asked for and none is claimed: every row and
    summary carries "exploratory": true and "calibrated": false;
  * the same parsing and scoring: judge_prompt.parse_verdict (with the rules' result) and explain_score.
    A malformed reply (one parse_verdict rejects, one cut at max_tokens, a refusal) is asked again, at most
    judge_prompt.MAX_ATTEMPTS requests in all; then the answer scores 0 (judge_failed). There is no
    fallback judge, so every decision in a record comes from the judge that names it. A request that
    fails is sent again (run.MAX_TRIES); after that the answer is request_failed, not scored, and sent
    again by a later command;
  * its own record, DIR/judges/<judge id>/:
      judge.json      backend, model and settings (one judge id names one setting; another setting
                      needs its own --judge-id)
      decisions.jsonl one row per answer, appended as it is decided (the last row counts): the request's
                      SHA-256, the judge and rules versions, the verdict, the score and its parts
      requests.jsonl  one row per request: attempt, finish, validity, errors, usage, estimated cost,
                      request id (and batch id)
      summary.json    counts, cost and the preliminary Tier-K score with this judge (the rules' answers
                      and this judge's answers; mean over answers, and over items of the item means)
      batch_state.json  the batch in flight and the attempts used (--batch)
    The run's judge_scores.jsonl, judge_requests.jsonl and summary.json are never written.

Backends (--judge BACKEND:MODEL):
  anthropic  Claude through the Anthropic SDK (judge_anthropic). --effort sets the thinking depth
             (default low: the registered setting asks for reasoning off where the API allows it, and
             Claude Opus 5.5 cannot turn it off); --thinking JSON is sent as given. --batch (the default)
             sends the requests through the Message Batches API at half price: one batch per round, a
             malformed reply goes into the next round; the batch id is saved before waiting, so a
             command that stops re-attaches to its batch instead of sending it again. --live sends them
             at once, --concurrency at a time.
  openai     any OpenAI-compatible endpoint (--base-url, --api-key-env, --reasoning JSON) with the
             registered request settings (judge_run._request: JUDGE_REQUEST, seed + attempt index); live.

--only-failed-of JUDGE_ID makes this judge a fallback, as in the registered FAILURE_POLICY: it judges only
the answers that judge's record scores judge_failed (malformed replies after every attempt); `judges
--fallback FIRST=FALLBACK` reports the first judge with the fallback's decisions on those answers. Each record
still holds one judge's decisions only.
--limit N judges at most N of the answers still to decide, spread evenly over the queue (a pilot).
--max-usd stops sending new requests once the record's estimated cost reaches it (default 25 USD; with
--batch a batch is cut to what fits); decided answers are kept and a later command continues. Costs are
estimates from the usage the API reports (judge_anthropic.PRICES); the account's bill is the authority.
The API key is read from the environment variable --api-key-env names, or that one variable of
--env-file, and is never written or printed.

`./gb tier-k judges DIR ...` compares the judges of each run (the registered judge's judge_scores.jsonl
too, as "registered"): per judge the decided answers, failures, cost and preliminary score; per pair of
judges, on the answers both decided, the share of equal scores, the mean difference (first minus second),
linear-weighted Cohen's kappa on the score bands and Cohen's kappa on the per-line credits (P and N rows),
as in the calibration (stats.agreement). --csv FILE writes one row per answer and judge.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

from grcbench.common.io import read_json, read_jsonl, write_json
from grcbench.tier_k import judge_anthropic as ja
from grcbench.tier_k import judge_prompt as jp
from grcbench.tier_k import judge_run
from grcbench.tier_k import run as krun

JUDGES_DIR = "judges"
REGISTERED = "registered"
DEFAULT_MAX_USD = 25.0
DEFAULT_EFFORT = "low"
BACKENDS = ("anthropic", "openai")
NOTE = ("Exploratory judge: not the registered judge (MiniMax-M3, fallback Kimi K2.6) and not calibrated. "
        "Pre-registration §10: no judge score is reported until the registered judge passes calibration. "
        "For internal, preliminary reading only.")


class Refused(RuntimeError):
    """Nothing is judged as asked (the message says why)."""


@dataclass
class Judge:
    """One judge: backend, model, the settings that define it, the object that sends its requests
    (send(messages, attempt); with batches also submit, batch_status, batch_results) and its id."""

    backend: str
    model: str
    settings: dict[str, Any]
    client: Any
    judge_id: str
    endpoint: str | None = None
    priced: bool = False


def default_id(model: str, *, effort: str | None = None, thinking: dict[str, Any] | None = None,
               reasoning: dict[str, Any] | None = None) -> str:
    parts = [model]
    if effort:
        parts.append(f"effort-{effort}")
    if thinking:
        parts.append(f"thinking-{thinking.get('type', 'set')}")
    if reasoning:
        parts.append("r" + hashlib.sha256(json.dumps(reasoning, sort_keys=True).encode()).hexdigest()[:8])
    return re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(parts)).strip("-")


def claude_judge(model: str, *, effort: str | None = DEFAULT_EFFORT, thinking: dict[str, Any] | None = None,
                 client: Any = None, judge_id: str | None = None, timeout: float = judge_run.TIMEOUT_S) -> Judge:
    c = ja.Claude(model, effort=effort, thinking=thinking, client=client, timeout=timeout)
    return Judge("anthropic", model, c.settings(), c, judge_id or default_id(model, effort=effort, thinking=thinking),
                 priced=c.priced)


class _OpenAICompatible:
    """The registered request (judge_run._request) to any OpenAI-compatible endpoint."""

    def __init__(self, ep: judge_run.Endpoint, timeout: float) -> None:
        self.ep, self.timeout = ep, timeout

    def send(self, messages: list[dict[str, str]], attempt: int) -> dict[str, Any]:
        got = judge_run._request(self.ep, messages, jp.JUDGE_REQUEST["seed"] + attempt, self.timeout)
        return {**got, "cost_usd": None}


def openai_judge(model: str, *, base_url: str, api_key_env: str | None = None,
                 reasoning: dict[str, Any] | None = None, judge_id: str | None = None,
                 timeout: float = judge_run.TIMEOUT_S) -> Judge:
    if api_key_env and not os.environ.get(api_key_env):
        raise Refused(f"the API key variable {api_key_env} is not set")
    ep = judge_run.Endpoint(base_url, model, api_key_env, dict(reasoning or {}))
    settings = {"request": {k: jp.JUDGE_REQUEST[k] for k in judge_run.REQUEST_KEYS},
                "seed": "JUDGE_REQUEST seed + attempt index", "reasoning": dict(reasoning or {})}
    return Judge("openai", model, settings, _OpenAICompatible(ep, timeout),
                 judge_id or default_id(model, reasoning=reasoning), endpoint=base_url)


def api_key(name: str, env_file: Path | None = None) -> str:
    """The key in environment variable `name`, else that one variable of a KEY=VALUE file; never printed."""
    value = os.environ.get(name)
    if not value and env_file is not None and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8-sig").splitlines():   # a Windows BOM is dropped
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, sep, v = line.partition("=")
            if sep and k.strip() == name:
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                value = v
    if not value:
        where = f"the environment or {env_file}" if env_file else "the environment"
        raise Refused(f"the API key variable {name} is not set (in {where})")
    return value


def make_anthropic_client(key: str) -> Any:
    import anthropic
    return anthropic.Anthropic(api_key=key, max_retries=4)


# ------------------------------------------------------------------------------ one judge's record --------

def _utc() -> str:
    return krun.runlog.utc_now()


def _last_rows(path: Path) -> dict[tuple, dict[str, Any]]:
    rows: dict[tuple, dict[str, Any]] = {}
    for r in read_jsonl(path) if path.exists() else []:
        rows[(r["item_id"], r["sample"])] = r
    return rows


def _spread(todo: list, n: int) -> list:
    if n >= len(todo):
        return todo
    return [todo[int(i * len(todo) / n)] for i in range(n)]


def _check(got: dict[str, Any], rubric: dict[str, Any], rules_result: dict[str, Any] | None
           ) -> tuple[dict[str, Any] | None, list[str]]:
    """(verdict, []) for a valid reply, else (None, the errors)."""
    if got.get("finish_reason") == "length":
        return None, [f"reply cut at max_tokens ({jp.JUDGE_REQUEST['max_tokens']})"]
    if got.get("finish_reason") == "refusal":
        return None, ["the judge declined to answer (stop_reason refusal)"]
    try:
        return jp.parse_verdict(got.get("text") or "", rubric, rules_result=rules_result), []
    except jp.VerdictError as exc:
        return None, list(exc.errors)


def _request_fields(got: dict[str, Any]) -> dict[str, Any]:
    return {k: got.get(k) for k in ("finish_reason", "usage", "seconds", "request_id", "served_by",
                                    "refusal_category", "cost_usd")}


def _invalid_text(got: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    """A malformed reply's text is kept in requests.jsonl (a valid one is in decisions.jsonl as its verdict)."""
    return {"text": (got.get("text") or "")[:20000]} if errors else {}


def _decide_live(judge: Judge, messages: list[dict[str, str]], rubric: dict[str, Any],
                 rules_result: dict[str, Any] | None, log: Callable[..., None], retry_wait: float) -> dict[str, Any]:
    for attempt in range(jp.MAX_ATTEMPTS):
        for t in range(krun.MAX_TRIES):
            try:
                got = judge.client.send(messages, attempt)
                break
            except krun.ChatError as exc:
                log(attempt=attempt, attempt_try=t, error=str(exc), valid=None)
                if t + 1 == krun.MAX_TRIES:
                    return {"request_failed": True, "error": str(exc), "attempts": attempt}
                time.sleep(retry_wait)
        verdict, errors = _check(got, rubric, rules_result)
        log(attempt=attempt, attempt_try=t, **_request_fields(got), valid=not errors, errors=errors[:10],
            **_invalid_text(got, errors))
        if not errors:
            return {"verdict": verdict, "attempts": attempt + 1}
    return {"judge_failed": True, "attempts": jp.MAX_ATTEMPTS}


class _Record:
    """A judge's files and the state shared by the threads that write them."""

    def __init__(self, jdir: Path, judge: Judge, lw: dict[str, Any]) -> None:
        self.jdir, self.judge, self.lw = jdir, judge, lw
        self.lock = threading.Lock()
        self.decisions = _last_rows(jdir / "decisions.jsonl")
        old = read_jsonl(jdir / "requests.jsonl") if (jdir / "requests.jsonl").exists() else []
        self.spent = sum(r.get("cost_usd") or 0.0 for r in old)
        self.costs: dict[str, list[float]] = {"batch": [], "live": []}   # per request with a reply, by mode
        for r in old:
            if r.get("cost_usd") and r.get("mode") in self.costs:
                self.costs[r["mode"]].append(r["cost_usd"])
        self.req_fh = open(jdir / "requests.jsonl", "a", encoding="utf-8", newline="\n")
        self.dec_fh = open(jdir / "decisions.jsonl", "a", encoding="utf-8", newline="\n")

    def close(self) -> None:
        self.req_fh.close()
        self.dec_fh.close()

    def log(self, key: tuple, mode: str, **row: Any) -> None:
        full = {"item_id": key[0], "sample": key[1], "judge_id": self.judge.judge_id, "model": self.judge.model,
                "mode": mode, "judge_prompt_version": jp.PROMPT_VERSION, "utc": _utc(), **row}
        with self.lock:
            self.req_fh.write(json.dumps(full, ensure_ascii=False, sort_keys=True) + "\n")
            self.req_fh.flush()
            if row.get("cost_usd"):
                self.spent += row["cost_usd"]
                self.costs[mode].append(row["cost_usd"])

    def per_request_estimate(self, messages: list[dict[str, str]]) -> float:
        """A batch request's expected cost: 1.2 times the mean seen in batches, else half the live mean,
        else the cautious prior (judge_anthropic.prior_cost_usd)."""
        if self.costs["batch"]:
            return 1.2 * fmean(self.costs["batch"])
        if self.costs["live"]:
            return 1.2 * ja.BATCH_DISCOUNT * fmean(self.costs["live"])
        return ja.prior_cost_usd(messages, self.judge.model, batch=True) or 0.0

    def decide(self, key: tuple, stamp: dict[str, str], got: dict[str, Any], rubric: dict[str, Any],
               routed: dict[str, Any], mode: str) -> dict[str, Any]:
        lw = self.lw
        base = {"item_id": key[0], "sample": key[1], **stamp, "judge_id": self.judge.judge_id,
                "backend": self.judge.backend, "model": self.judge.model, "mode": mode,
                "attempts": got.get("attempts"), "exploratory": True, "calibrated": False, "utc": _utc()}
        if got.get("request_failed"):
            row = {**base, "judge_failed": False, "request_failed": True, "score": None, "reason": "request_failed",
                   "error": got.get("error")}
        else:
            explained = jp.explain_score(got.get("verdict"), rubric, rules_result=routed["rules_result"],
                                         judge_failed=bool(got.get("judge_failed")), answer=lw["by_key"][key]["text"],
                                         allow_placeholder=krun.placeholder_ok(lw["items"][key[0]]))
            row = {**base, "judge_failed": bool(got.get("judge_failed")), "request_failed": False,
                   "verdict": got.get("verdict"), "score": explained["score"], "reason": explained["reason"],
                   "explained": explained}
        with self.lock:
            self.dec_fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            self.dec_fh.flush()
            self.decisions[key] = row
        return row


def _spec(judge: Judge) -> dict[str, Any]:
    return json.loads(json.dumps({"backend": judge.backend, "model": judge.model, "settings": judge.settings}))


def _open_record(out_dir: Path, judge: Judge) -> Path:
    jdir = out_dir / JUDGES_DIR / judge.judge_id
    jdir.mkdir(parents=True, exist_ok=True)
    path = jdir / "judge.json"
    spec = _spec(judge)
    if path.exists():
        old = read_json(path)
        if {k: old.get(k) for k in spec} != spec:
            raise Refused(f"judge id {judge.judge_id} already names another setting ({old.get('model')}, "
                          f"{json.dumps(old.get('settings'), sort_keys=True)}); give this one its own --judge-id")
    else:
        write_json(path, {"judge_id": judge.judge_id, **spec, "endpoint": judge.endpoint,
                          "judge_prompt_version": jp.PROMPT_VERSION, "exploratory": True, "calibrated": False,
                          "note": NOTE, "created_utc": _utc()})
    return jdir


def run_judge(out_dir: Path, judge: Judge, *, allow_test: bool = False, limit: int | None = None,
              max_usd: float | None = DEFAULT_MAX_USD, batch: bool = False, concurrency: int = 1,
              poll_s: float = 60.0, retry_wait: float = 5.0, echo: Callable[[str], None] = lambda s: None,
              only_failed_of: str | None = None) -> dict[str, Any]:
    """Judge the queued answers of a routed run into this judge's record (module docstring); returns its
    summary. only_failed_of: judge only the answers that judge's record scores judge_failed (a fallback)."""
    out_dir = Path(out_dir)
    try:
        lw = judge_run.load_work(out_dir)
    except judge_run.JudgeRefused as exc:
        raise Refused(str(exc)) from None
    if lw["manifest"]["split"] == "test" and not allow_test:
        raise Refused("judging test-split answers needs --allow-test (an exploratory judge: no calibration is "
                      "asked for and none is claimed)")
    if batch and not hasattr(judge.client, "submit"):
        raise Refused(f"the {judge.backend} backend has no batch mode; use --live")
    jdir = _open_record(out_dir, judge)
    rec = _Record(jdir, judge, lw)
    todo = []
    for idx, (key, q, rubric, routed) in enumerate(lw["work"]):
        stamp = judge_run.request_stamp(q["messages"])
        old = rec.decisions.get(key)
        if old is not None and judge_run.stamp_matches(old, stamp):
            explained = judge_run.rescore(old, rubric, routed, lw["by_key"][key]["text"], lw["items"][key[0]])
            if explained is not None:
                rec.decisions[key] = {**old, "score": explained["score"], "reason": explained["reason"],
                                      "explained": explained}
                continue
        todo.append((idx, key, q, rubric, routed, stamp))
    scope = None
    if only_failed_of is not None:
        if only_failed_of == judge.judge_id:
            rec.close()
            raise Refused("a judge cannot be its own fallback")
        first = _current(lw, _last_rows(out_dir / JUDGES_DIR / only_failed_of / "decisions.jsonl"))
        if not first:
            rec.close()
            raise Refused(f"no decisions of judge {only_failed_of} in {out_dir / JUDGES_DIR}")
        scope = {k for k, r in first.items() if r.get("judge_failed")}
        todo = [t for t in todo if t[1] in scope]
    if limit is not None:
        todo = _spread(todo, max(0, limit))

    def over_budget() -> bool:
        return judge.priced and max_usd is not None and rec.spent >= max_usd

    flags = {"stopped_at_budget": False, "stopped_after_failed_requests": False}
    try:
        if batch:
            _run_batches(rec, todo, flags, max_usd, poll_s, retry_wait, echo)
        else:
            _run_live(rec, todo, flags, over_budget, concurrency, retry_wait)
    except ja.JudgeConfigError as exc:
        raise Refused(f"the judge's API rejects the request itself: {exc}") from None
    finally:
        rec.close()
    return _summary(rec, flags, scope=scope, only_failed_of=only_failed_of)


def _run_live(rec: _Record, todo: list, flags: dict[str, bool], over_budget: Callable[[], bool],
              concurrency: int, retry_wait: float) -> None:
    failed = [0]

    def one(t: tuple) -> dict[str, Any]:
        _, key, q, rubric, routed, stamp = t
        got = _decide_live(rec.judge, q["messages"], rubric, routed["rules_result"],
                           lambda **row: rec.log(key, "live", **row), retry_wait)
        return rec.decide(key, stamp, got, rubric, routed, "live")

    def done(row: dict[str, Any]) -> bool:
        failed[0] = failed[0] + 1 if row.get("request_failed") else 0
        if failed[0] >= judge_run.MAX_FAILED_IN_A_ROW:
            flags["stopped_after_failed_requests"] = True
        return flags["stopped_after_failed_requests"]

    if concurrency <= 1:
        for t in todo:
            if over_budget():
                flags["stopped_at_budget"] = True
                return
            if done(one(t)):
                return
        return
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        running: set[Future] = set()
        for t in todo:
            while len(running) >= concurrency:
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                stop = False
                for f in finished:                       # every result is read (a config error is raised)
                    stop = done(f.result()) or stop
                if stop:
                    break
            if flags["stopped_after_failed_requests"]:
                break
            if over_budget():
                flags["stopped_at_budget"] = True
                break
            running.add(ex.submit(one, t))
        for f in wait(running)[0]:
            done(f.result())


def _wait_for_batch(client: Any, batch_id: str, poll_s: float, echo: Callable[[str], None]) -> None:
    last = 0.0
    while True:
        try:
            status, counts = client.batch_status(batch_id)
        except krun.ChatError as exc:
            echo(f"batch {batch_id}: status not read ({exc}); trying again")
            time.sleep(max(poll_s, 1.0))
            continue
        if status == "ended":
            return
        if time.monotonic() - last >= 600:
            echo(f"batch {batch_id}: {status} {json.dumps(counts)} ({time.strftime('%H:%M')})")
            last = time.monotonic()
        time.sleep(poll_s)


def _run_batches(rec: _Record, todo: list, flags: dict[str, bool], max_usd: float | None, poll_s: float,
                 retry_wait: float, echo: Callable[[str], None]) -> None:
    judge, work = rec.judge, rec.lw["work"]
    state_path = rec.jdir / "batch_state.json"
    state = read_json(state_path) if state_path.exists() else {"n_batches": 0, "inflight": None,
                                                                "attempts": {}, "errors": {}}
    given_up: set[tuple] = set()

    def save() -> None:
        write_json(state_path, state)

    def clear(skey: str) -> None:
        state["attempts"].pop(skey, None)
        state["errors"].pop(skey, None)

    while True:
        if state.get("inflight"):
            inflight = state["inflight"]
            _wait_for_batch(judge.client, inflight["batch_id"], poll_s, echo)
            results = judge.client.batch_results(inflight["batch_id"])
            config_errors = []
            for cid, meta in inflight["custom_ids"].items():
                idx, key = meta["idx"], (meta["item_id"], meta["sample"])
                if (idx >= len(work) or work[idx][0] != key
                        or judge_run.request_stamp(work[idx][1]["messages"])["request_sha256"] != meta["request_sha256"]):
                    continue                                   # the run was scored again since: asked again
                _, q, rubric, routed = work[idx]
                stamp, skey = judge_run.request_stamp(q["messages"]), f"{key[0]}|{key[1]}"
                got = results.get(cid, {"error": "missing from the batch results", "config": False})
                common = {"attempt": meta["attempt"], "batch_id": inflight["batch_id"], "custom_id": cid}
                if "error" in got:
                    rec.log(key, "batch", **common, error=got["error"], valid=None)
                    if got.get("config"):
                        config_errors.append(got["error"])
                        continue
                    state["errors"][skey] = state["errors"].get(skey, 0) + 1
                    if state["errors"][skey] >= krun.MAX_TRIES:
                        rec.decide(key, stamp, {"request_failed": True, "error": got["error"],
                                                "attempts": state["attempts"].get(skey, 0)}, rubric, routed, "batch")
                        given_up.add(key)
                        clear(skey)
                    continue
                verdict, errors = _check(got, rubric, routed["rules_result"])
                rec.log(key, "batch", **common, **_request_fields(got), valid=not errors, errors=errors[:10],
                        **_invalid_text(got, errors))
                used = state["attempts"].get(skey, 0) + 1
                if not errors:
                    rec.decide(key, stamp, {"verdict": verdict, "attempts": used}, rubric, routed, "batch")
                    clear(skey)
                elif used >= jp.MAX_ATTEMPTS:
                    rec.decide(key, stamp, {"judge_failed": True, "attempts": used}, rubric, routed, "batch")
                    clear(skey)
                else:
                    state["attempts"][skey] = used
            state["inflight"] = None
            save()
            if config_errors:
                raise ja.JudgeConfigError(config_errors[0])
        pending = [t for t in todo if t[1] not in given_up
                   and not (t[1] in rec.decisions and judge_run.stamp_matches(rec.decisions[t[1]], t[5]))]
        if not pending:
            return
        send = pending
        if judge.priced and max_usd is not None:
            room = max_usd - rec.spent
            per = max(rec.per_request_estimate(t[2]["messages"]) for t in pending)
            n_fit = int(room / per) if per > 0 and room > 0 else 0
            if n_fit < len(pending):
                flags["stopped_at_budget"] = True
            if n_fit == 0:
                return
            send = pending[:n_fit]
        state["n_batches"] += 1
        b = state["n_batches"]
        requests, mapping = [], {}
        for idx, key, q, _, _, stamp in send:
            cid = f"b{b}-{idx}"
            mapping[cid] = {"idx": idx, "item_id": key[0], "sample": key[1], "request_sha256": stamp["request_sha256"],
                            "attempt": state["attempts"].get(f"{key[0]}|{key[1]}", 0)}
            requests.append((cid, q["messages"]))
        for t in range(krun.MAX_TRIES):
            try:
                batch_id = judge.client.submit(requests)
                break
            except krun.ChatError as exc:
                if t + 1 == krun.MAX_TRIES:
                    raise Refused(f"the batch could not be sent: {exc}") from None
                time.sleep(retry_wait)
        state["inflight"] = {"batch_id": batch_id, "submitted_utc": _utc(), "custom_ids": mapping}
        save()
        echo(f"batch {batch_id}: {len(requests)} requests sent ({time.strftime('%H:%M')})")
        if flags["stopped_at_budget"]:
            todo = [t for t in todo if f"b{b}-{t[0]}" in mapping]   # collect this batch, then stop


def _scores(lw: dict[str, Any], decisions: dict[tuple, dict[str, Any]]) -> dict[str, Any]:
    """The preliminary Tier-K score of a run with these judge decisions (and the rules' answers)."""
    pairs = judge_run.answer_results(lw["items"], lw["answers"], decisions)
    by_item: dict[str, list[float]] = defaultdict(list)
    for (item, _), e in pairs:
        by_item[item].append(float(e["score"]))
    scores = [s for v in by_item.values() for s in v]
    return {"n_scored_answers": len(scores), "score_mean_answers": fmean(scores) if scores else None,
            "n_items": len(by_item), "score_mean_items": fmean(fmean(v) for v in by_item.values()) if by_item else None,
            "report_counts": jp.report_counts([e for _, e in pairs])}


def _current(lw: dict[str, Any], rows: dict[tuple, dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """The rows that decide the run's current requests."""
    stamps = {k: judge_run.request_stamp(q["messages"]) for k, q, *_ in lw["work"]}
    return {k: r for k, r in rows.items() if k in stamps and judge_run.stamp_matches(r, stamps[k])}


def _summary(rec: _Record, flags: dict[str, bool], scope: set[tuple] | None = None,
             only_failed_of: str | None = None) -> dict[str, Any]:
    lw, judge = rec.lw, rec.judge
    keys = [k for k, *_ in lw["work"] if scope is None or k in scope]
    final = {k: rec.decisions[k] for k in keys if k in rec.decisions}
    decided = _current(lw, final)
    summary = {"judge_id": judge.judge_id, "backend": judge.backend, "model": judge.model,
               "exploratory": True, "calibrated": False, "note": NOTE,
               "config_id": lw["manifest"].get("config_id"), "split": lw["manifest"]["split"],
               "n_queue": len(keys), "n_decided": len(decided),
               "n_judge_failed": sum(1 for r in decided.values() if r.get("judge_failed")),
               "n_request_failed": sum(1 for r in final.values() if r.get("request_failed")),
               "complete": len(decided) == len(keys), **flags,
               **({"scope": {"only_failed_of": only_failed_of, "n_answers": len(keys)}} if scope is not None else {}),
               **_scores(lw, decided),
               "cost_usd": round(rec.spent, 6) if judge.priced else None,
               "judge_prompt_version": jp.PROMPT_VERSION, "utc": _utc()}
    write_json(rec.jdir / "summary.json", summary)
    return summary


# ------------------------------------------------------------------------------ comparing judges ---------

def _nan_none(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def combine(first: dict[tuple, dict[str, Any]], fallback: dict[tuple, dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """The registered FAILURE_POLICY across two records: the first judge's decisions, and for an answer it
    could not grade (judge_failed) the fallback's decision if that one is valid; else judge_failed stays."""
    out = dict(first)
    for k, r in first.items():
        f = fallback.get(k)
        if r.get("judge_failed") and f is not None and not f.get("judge_failed"):
            out[k] = {**f, "fallback_for": r.get("judge_id")}
    return out


def compare(dirs: list[Path], csv_path: Path | None = None,
            fallbacks: dict[str, str] | None = None) -> dict[str, Any]:
    """Every judge of each run, and every pair of them on the answers both decided (module docstring).
    fallbacks {first: fallback} adds "first -> fallback": the first judge with the fallback's decisions on
    the answers it could not grade (combine)."""
    from grcbench.stats import agreement as ag
    report: dict[str, Any] = {"runs": []}
    csv_rows: list[dict[str, Any]] = []
    for d in map(Path, dirs):
        try:
            lw = judge_run.load_work(d)
        except judge_run.JudgeRefused as exc:
            raise Refused(f"{d}: {exc}") from None
        found: dict[str, dict[tuple, dict[str, Any]]] = {}
        for f in sorted((d / JUDGES_DIR).glob("*/decisions.jsonl")):
            found[f.parent.name] = _current(lw, _last_rows(f))
        if (d / "judge_scores.jsonl").exists():
            found[REGISTERED] = _current(lw, _last_rows(d / "judge_scores.jsonl"))
        records = set(found)
        for first, fb in (fallbacks or {}).items():
            if first in found and fb in found:
                found[f"{first} -> {fb}"] = combine(found[first], found[fb])
        n_queue = len(lw["work"])
        judges = {}
        for name, rows in found.items():
            parts = [name] if name in records else name.split(" -> ")
            costs = [read_json(d / JUDGES_DIR / n / "summary.json").get("cost_usd")
                     if (d / JUDGES_DIR / n / "summary.json").exists() else None for n in parts]
            judges[name] = {"n_queue": n_queue, "n_decided": len(rows), "complete": len(rows) == n_queue,
                            "n_judge_failed": sum(1 for r in rows.values() if r.get("judge_failed")),
                            "cost_usd": sum(costs) if all(c is not None for c in costs) else None,
                            **_scores(lw, rows)}
            if name not in records:
                continue                                    # a combination: its rows are in its records
            for k, r in sorted(rows.items()):
                csv_rows.append({"run": str(d), "config_id": lw["manifest"].get("config_id"), "item_id": k[0],
                                 "sample": k[1], "judge": name, "score": r.get("score"), "reason": r.get("reason"),
                                 "judge_failed": bool(r.get("judge_failed")),
                                 "credits": json.dumps((r.get("explained") or {}).get("credit") or {}, sort_keys=True),
                                 "disqualified_by": json.dumps((r.get("explained") or {}).get("disqualified_by") or [])})
        pairs = {}
        for a, b in itertools.combinations(sorted(found), 2):
            common = sorted(set(found[a]) & set(found[b]))
            if not common:
                continue
            sa = [float(found[a][k]["score"]) for k in common]
            sb = [float(found[b][k]["score"]) for k in common]
            la, lb = [], []
            for k in common:
                ca = (found[a][k].get("explained") or {}).get("credit") or {}
                cb = (found[b][k].get("explained") or {}).get("credit") or {}
                for line in sorted(set(ca) & set(cb)):
                    la.append(float(ca[line]))
                    lb.append(float(cb[line]))
            bands_a, bands_b = [ag.score_band(x) for x in sa], [ag.score_band(x) for x in sb]
            pairs[f"{a} | {b}"] = {
                "n_answers": len(common),
                "share_equal_score": fmean(1.0 if abs(x - y) < 1e-9 else 0.0 for x, y in zip(sa, sb)),
                "mean_difference": fmean(x - y for x, y in zip(sa, sb)),
                "kappa_bands_linear": _nan_none(ag.cohen_kappa(bands_a, bands_b, categories=[0, 1, 2, 3],
                                                               weights="linear")),
                "n_lines": len(la), "kappa_lines": _nan_none(ag.cohen_kappa(la, lb)) if la else None}
        report["runs"].append({"run": str(d), "config_id": lw["manifest"].get("config_id"), "judges": judges,
                               "pairs": pairs})
    if csv_path is not None:
        fields = ["run", "config_id", "item_id", "sample", "judge", "score", "reason", "judge_failed", "credits",
                  "disqualified_by"]
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)
    return report


def _fmt(x: Any, nd: int = 3) -> str:
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def print_report(report: dict[str, Any]) -> None:
    for run in report["runs"]:
        print(f"{run['config_id']}  ({run['run']})")
        w = max([len("judge")] + [len(n) for n in run["judges"]])
        print(f"  {'judge':{w}s} {'decided':>11s} {'failed':>6s} {'cost USD':>9s} {'score (items)':>13s}")
        for name, j in sorted(run["judges"].items()):
            print(f"  {name:{w}s} {j['n_decided']:>5d}/{j['n_queue']:<5d} {j['n_judge_failed']:>6d} "
                  f"{_fmt(j['cost_usd'], 2):>9s} {_fmt(j['score_mean_items']):>13s}")
        for pair, p in sorted(run["pairs"].items()):
            print(f"  {pair}: {p['n_answers']} answers, equal {_fmt(p['share_equal_score'])}, mean difference "
                  f"{_fmt(p['mean_difference'])}, kappa bands {_fmt(p['kappa_bands_linear'])}, "
                  f"kappa lines {_fmt(p['kappa_lines'])} ({p['n_lines']} lines)")


# ------------------------------------------------------------------------------ command line ------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gb tier-k judge-x", description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--judge", required=True, help="BACKEND:MODEL, e.g. anthropic:claude-opus-5-5 or openai:MiniMax-M3")
    ap.add_argument("--judge-id", default=None)
    ap.add_argument("--effort", default=DEFAULT_EFFORT, help="anthropic: low | medium | high | xhigh | max | none")
    ap.add_argument("--thinking", default=None, help="anthropic: the thinking setting to send (JSON)")
    ap.add_argument("--base-url", default=None, help="openai: the OpenAI-compatible base URL")
    ap.add_argument("--reasoning", default="{}", help="openai: body fields that set the reasoning mode (JSON)")
    ap.add_argument("--api-key-env", default=None, help="variable holding the key (anthropic: ANTHROPIC_API_KEY)")
    ap.add_argument("--env-file", type=Path, default=None, help="a KEY=VALUE file to read that one variable from")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--batch", action="store_true", help="the Message Batches API (anthropic; the default)")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--timeout", type=float, default=judge_run.TIMEOUT_S)
    ap.add_argument("--only-failed-of", default=None, metavar="JUDGE_ID",
                    help="a fallback: judge only the answers this judge's record scores judge_failed")
    a = ap.parse_args(argv)
    backend, _, model = a.judge.partition(":")
    try:
        if backend not in BACKENDS or not model:
            raise Refused(f"--judge is BACKEND:MODEL with BACKEND one of {', '.join(BACKENDS)}")
        if backend == "anthropic":
            client = make_anthropic_client(api_key(a.api_key_env or "ANTHROPIC_API_KEY", a.env_file))
            judge = claude_judge(model, effort=None if a.effort == "none" else a.effort,
                                 thinking=json.loads(a.thinking) if a.thinking else None, client=client,
                                 judge_id=a.judge_id, timeout=a.timeout)
            batch = not a.live
        else:
            if not a.base_url:
                raise Refused("the openai backend needs --base-url")
            if a.batch:
                raise Refused("the openai backend has no batch mode")
            if a.api_key_env and a.env_file:
                os.environ[a.api_key_env] = api_key(a.api_key_env, a.env_file)    # this process only
            judge = openai_judge(model, base_url=a.base_url, api_key_env=a.api_key_env,
                                 reasoning=json.loads(a.reasoning), judge_id=a.judge_id, timeout=a.timeout)
            batch = False
        summary = run_judge(a.dir, judge, allow_test=a.allow_test, limit=a.limit, max_usd=a.max_usd, batch=batch,
                            concurrency=a.concurrency, poll_s=a.poll_s, echo=lambda s: print(s, flush=True),
                            only_failed_of=a.only_failed_of)
    except Refused as exc:
        print(f"refused: {exc}")
        return 2
    keys = ("judge_id", "config_id", "n_queue", "n_decided", "n_judge_failed", "n_request_failed", "complete",
            "stopped_at_budget", "stopped_after_failed_requests", "score_mean_items", "score_mean_answers", "cost_usd")
    print(json.dumps({k: summary[k] for k in keys}, indent=2))
    return 0 if summary["complete"] else 1


def main_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="gb tier-k judges", description="compare the judges of routed Tier-K runs")
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--csv", type=Path, default=None, help="one row per answer and judge")
    ap.add_argument("--json", type=Path, default=None, help="the report as JSON")
    ap.add_argument("--fallback", action="append", default=[], metavar="FIRST=FALLBACK",
                    help="also report FIRST with FALLBACK's decisions where FIRST could not grade an answer")
    a = ap.parse_args(argv)
    try:
        if any("=" not in f for f in a.fallback):
            raise Refused("--fallback is FIRST=FALLBACK (two judge ids)")
        report = compare(a.dirs, csv_path=a.csv, fallbacks=dict(f.split("=", 1) for f in a.fallback))
    except Refused as exc:
        print(f"refused: {exc}")
        return 2
    print_report(report)
    if a.json is not None:
        write_json(a.json, report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
