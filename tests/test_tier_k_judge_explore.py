"""Tests for the exploratory Tier-K judges (`./gb tier-k judge-x`, `./gb tier-k judges`): toy items, toy
rubrics and stand-in clients only (no benchmark question reaches a judge here, nothing goes to an API)."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from grcbench.common.io import read_json, read_jsonl, write_json, write_jsonl
from grcbench.tier_k import judge_anthropic as ja
from grcbench.tier_k import judge_explore as jx
from grcbench.tier_k import judge_prompt as jp
from grcbench.tier_k import judge_run
from grcbench.tier_k import run as krun

APPROVED = {"status": "approved", "reviewers": ["a", "b"]}
POINT_RUBRIC = {"review": APPROVED, "required_points": ["Names red."], "disqualifying_errors": [],
                "numeric": None, "numeric_tolerance": None}
ITEMS = [{"id": f"q_toy_{c}", "question": f"Toy question {c.upper()}: name a primary colour of light.",
          "rubric": POINT_RUBRIC, "key": None} for c in "abcd"]
MET = json.dumps({"points": [{"id": "P1", "verdict": "met", "reason": "Red is named."}], "numbers": [],
                  "disqualifying_errors": [], "hallucinated_entities": []})
NOT_MET = MET.replace('"met"', '"not_met"')
SECRET_KEY = "sk-ant-test-judge-key-0123456789"


# ------------------------------------------------------------------ stand-in Anthropic client ----------

def _message(text, stop="end_turn", n_in=1000, n_out=200, cache_read=0, cache_write=0):
    usage = SimpleNamespace(input_tokens=n_in, output_tokens=n_out, cache_read_input_tokens=cache_read,
                            cache_creation_input_tokens=cache_write)
    return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           stop_reason=stop, usage=usage, model="claude-test", _request_id="req_test")


class _Client:
    """replies: a function (params, n) -> message, or a list (the last one repeats)."""

    def __init__(self, replies):
        self.replies, self.sent, self.batches_made = replies, [], []
        client = self

        class _Batches:
            def create(self, requests):
                client.batches_made.append([dict(r) for r in requests])
                return SimpleNamespace(id=f"batch_{len(client.batches_made)}", processing_status="in_progress")

            def retrieve(self, batch_id):
                return SimpleNamespace(id=batch_id, processing_status="ended",
                                       request_counts=SimpleNamespace(processing=0, succeeded=1, errored=0))

            def results(self, batch_id):
                reqs = client.batches_made[int(batch_id.split("_")[1]) - 1]
                for r in reqs:
                    msg = client._reply(r["params"])
                    if msg == "errored":
                        yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                            type="errored", error=SimpleNamespace(type="api_error")))
                    else:
                        yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=msg))

        class _Messages:
            batches = _Batches()

            def create(self, **params):
                return client._reply(params)

        self.messages = _Messages()

    def _reply(self, params):
        self.sent.append(params)
        n = len(self.sent) - 1
        if callable(self.replies):
            return self.replies(params, n)
        return self.replies[min(n, len(self.replies) - 1)]


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """A toy dev run scored by `./gb tier-k score`: four answers, all queued for the judge."""
    monkeypatch.setattr(krun, "load_split", lambda split: [dict(i) for i in ITEMS])
    out = tmp_path / "run"
    out.mkdir()
    write_json(out / "manifest.json", {"split": "dev", "model": "toy", "config_id": "dev-smoke", "n_items": 4, "n": 1})
    write_jsonl(out / "answers.jsonl", [{"item_id": i["id"], "sample": 0, "text": "Red is one.", "reasoning": None,
                                         "finish_reason": "stop", "truncated": False} for i in ITEMS])
    krun.score(out)
    assert len(read_jsonl(out / "judge_queue.jsonl")) == 4
    return out


def _claude(client, effort="low", model="claude-opus-5-5", **kw):
    return jx.claude_judge(model, effort=effort, client=client, **kw)


def _judge(run_dir, judge, **kw):
    kw.setdefault("retry_wait", 0)
    return jx.run_judge(run_dir, judge, **kw)


def _decisions(run_dir, judge_id):
    return read_jsonl(run_dir / "judges" / judge_id / "decisions.jsonl")


# ------------------------------------------------------------------ the Claude request ----------------

def test_the_claude_request_carries_the_judge_messages_and_no_sampling_settings():
    messages = jp.build_messages("Toy question: name a colour.", POINT_RUBRIC, "Red.")
    params = ja.Claude("claude-opus-5-5", effort="low", client=None).params(messages)
    assert params["model"] == "claude-opus-5-5"
    assert params["max_tokens"] == jp.JUDGE_REQUEST["max_tokens"]
    assert params["system"] == [{"type": "text", "text": messages[0]["content"], "cache_control": {"type": "ephemeral"}}]
    assert params["messages"] == [{"role": "user", "content": messages[1]["content"]}]
    assert params["output_config"] == {"effort": "low"}
    for k in ("temperature", "top_p", "top_k", "seed", "response_format", "thinking", "fallbacks"):
        assert k not in params


def test_a_thinking_setting_is_sent_as_given():
    messages = jp.build_messages("Toy question: name a colour.", POINT_RUBRIC, "Red.")
    params = ja.Claude("claude-sonnet-5-5", effort="high", thinking={"type": "between_tools"}, client=None).params(messages)
    assert params["thinking"] == {"type": "between_tools"}


def test_the_cost_counts_cache_writes_reads_and_the_batch_discount():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000,
             "cache_read_input_tokens": 1_000_000}
    p = ja.PRICES["claude-opus-5-5"]
    live = p["input"] + p["output"] + 1.25 * p["input"] + p["cache_read"]
    assert ja.cost_usd(usage, "claude-opus-5-5") == pytest.approx(live)
    assert ja.cost_usd(usage, "claude-opus-5-5", batch=True) == pytest.approx(live / 2)
    assert ja.cost_usd(usage, "a-model-without-a-price") is None


# ------------------------------------------------------------------ the record --------------------------

def test_a_verdict_goes_to_the_judges_record_not_to_the_registered_files(run_dir):
    before = (run_dir / "summary.json").read_bytes()
    summary = _judge(run_dir, _claude(_Client([_message(MET)])))
    jid = "claude-opus-5-5_effort-low"
    rows = _decisions(run_dir, jid)
    assert len(rows) == 4 and all(r["score"] == 1.0 and r["judge_id"] == jid for r in rows)
    assert all(r["exploratory"] is True and r["calibrated"] is False for r in rows)
    assert all(r["request_sha256"] and r["judge_prompt_version"] == jp.PROMPT_VERSION for r in rows)
    assert read_json(run_dir / "judges" / jid / "judge.json")["model"] == "claude-opus-5-5"
    assert summary["complete"] is True and summary["n_decided"] == 4 and summary["score_mean_items"] == 1.0
    assert summary["exploratory"] is True and summary["calibrated"] is False
    assert (run_dir / "summary.json").read_bytes() == before
    assert not (run_dir / "judge_scores.jsonl").exists() and not (run_dir / "judge_requests.jsonl").exists()


def test_decided_answers_are_not_sent_again(run_dir):
    client = _Client([_message(MET)])
    _judge(run_dir, _claude(client))
    _judge(run_dir, _claude(client))
    assert len(client.sent) == 4


def test_a_malformed_reply_is_asked_again_then_the_answer_scores_0(run_dir):
    client = _Client([_message("not json")])
    _judge(run_dir, _claude(client), limit=1)
    row = _decisions(run_dir, "claude-opus-5-5_effort-low")[0]
    assert len(client.sent) == jp.MAX_ATTEMPTS
    assert row["judge_failed"] is True and row["score"] == 0.0 and row["attempts"] == jp.MAX_ATTEMPTS


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_a_reply_cut_at_max_tokens_or_a_refusal_is_malformed(run_dir, stop):
    client = _Client([_message(MET, stop=stop), _message(MET)])
    _judge(run_dir, _claude(client), limit=1)
    row = _decisions(run_dir, "claude-opus-5-5_effort-low")[0]
    assert row["score"] == 1.0 and row["attempts"] == 2
    reqs = read_jsonl(run_dir / "judges" / "claude-opus-5-5_effort-low" / "requests.jsonl")
    assert reqs[0]["valid"] is False and reqs[0]["finish_reason"] == {"max_tokens": "length"}.get(stop, stop)
    assert reqs[0]["text"] == MET and "text" not in reqs[1]           # a malformed reply is kept, a valid one not


def test_a_failed_request_is_not_scored_and_is_sent_again_later(run_dir):
    def replies(params, n):
        raise krun.ChatError("HTTPError: 529 overloaded")
    _judge(run_dir, _claude(_Client(replies)), limit=1)
    row = _decisions(run_dir, "claude-opus-5-5_effort-low")[0]
    assert row["request_failed"] is True and row["score"] is None
    client = _Client([_message(MET)])
    summary = _judge(run_dir, _claude(client), limit=1)
    assert len(client.sent) == 1 and summary["n_request_failed"] == 0


def test_a_misconfigured_judge_stops_at_once(run_dir):
    def replies(params, n):
        raise ja.JudgeConfigError("400 invalid_request_error: model not found")
    with pytest.raises(jx.Refused, match="model not found"):
        _judge(run_dir, _claude(_Client(replies)))


def test_one_judge_id_names_one_setting(run_dir):
    _judge(run_dir, _claude(_Client([_message(MET)]), judge_id="mine"), limit=1)
    with pytest.raises(jx.Refused, match="another setting"):
        _judge(run_dir, _claude(_Client([_message(MET)]), effort="medium", judge_id="mine"), limit=1)


def test_the_limit_spreads_a_pilot_over_the_queue(run_dir):
    _judge(run_dir, _claude(_Client([_message(MET)])), limit=2)
    got = sorted(r["item_id"] for r in _decisions(run_dir, "claude-opus-5-5_effort-low"))
    assert got == ["q_toy_a", "q_toy_c"]


def test_the_budget_stops_new_requests_and_a_later_command_continues(run_dir):
    usage_cost = ja.cost_usd({"input_tokens": 1000, "output_tokens": 200}, "claude-opus-5-5")
    summary = _judge(run_dir, _claude(_Client([_message(MET)])), max_usd=usage_cost * 1.5)
    assert summary["n_decided"] == 2 and summary["stopped_at_budget"] is True and summary["complete"] is False
    summary = _judge(run_dir, _claude(_Client([_message(MET)])), max_usd=1.0)
    assert summary["n_decided"] == 4 and summary["complete"] is True
    assert summary["cost_usd"] == pytest.approx(4 * usage_cost)


def test_the_test_split_needs_allow_test(run_dir):
    m = read_json(run_dir / "manifest.json")
    write_json(run_dir / "manifest.json", {**m, "split": "test"})
    with pytest.raises(jx.Refused, match="allow-test"):
        _judge(run_dir, _claude(_Client([_message(MET)])))


def test_a_queue_that_does_not_match_the_run_is_refused(run_dir):
    q = read_jsonl(run_dir / "judge_queue.jsonl")
    q[0]["messages"][1]["content"] += " "
    write_jsonl(run_dir / "judge_queue.jsonl", q)
    with pytest.raises(jx.Refused, match="score the run again"):
        _judge(run_dir, _claude(_Client([_message(MET)])))


# ------------------------------------------------------------------ batches --------------------------

def test_a_batch_judges_every_answer_and_asks_malformed_ones_again_in_the_next_batch(run_dir):
    def replies(params, n):
        return _message("not json" if n == 0 else MET)            # the first request of the first batch
    client = _Client(replies)
    summary = _judge(run_dir, _claude(client), batch=True, poll_s=0)
    assert [len(b) for b in client.batches_made] == [4, 1]
    assert summary["complete"] is True and summary["n_decided"] == 4
    rows = {r["item_id"]: r for r in _decisions(run_dir, "claude-opus-5-5_effort-low")}
    assert rows["q_toy_a"]["attempts"] == 2 and all(r["mode"] == "batch" for r in rows.values())
    reqs = read_jsonl(run_dir / "judges" / "claude-opus-5-5_effort-low" / "requests.jsonl")
    assert all(r["cost_usd"] == pytest.approx(ja.cost_usd(r["usage"], "claude-opus-5-5", batch=True)) for r in reqs)
    for b in client.batches_made:
        for r in b:
            assert set(r) == {"custom_id", "params"} and len(r["custom_id"]) <= 64


def test_a_stopped_batch_command_reattaches_instead_of_sending_again(run_dir, monkeypatch):
    client = _Client([_message(MET)])
    judge = _claude(client)

    def stop_while_waiting(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(jx, "_wait_for_batch", stop_while_waiting)
    with pytest.raises(KeyboardInterrupt):
        _judge(run_dir, judge, batch=True, poll_s=0)
    state = read_json(run_dir / "judges" / "claude-opus-5-5_effort-low" / "batch_state.json")
    assert state["inflight"]["batch_id"] == "batch_1"
    monkeypatch.undo()
    monkeypatch.setattr(krun, "load_split", lambda split: [dict(i) for i in ITEMS])
    summary = _judge(run_dir, judge, batch=True, poll_s=0)
    assert len(client.batches_made) == 1 and summary["complete"] is True


def test_a_request_that_errors_in_a_batch_is_sent_again(run_dir):
    def replies(params, n):
        return "errored" if n == 0 else _message(MET)
    client = _Client(replies)
    summary = _judge(run_dir, _claude(client), batch=True, poll_s=0)
    assert [len(b) for b in client.batches_made] == [4, 1] and summary["complete"] is True
    row = {r["item_id"]: r for r in _decisions(run_dir, "claude-opus-5-5_effort-low")}["q_toy_a"]
    assert row["attempts"] == 1                       # a failed request is not an attempt


# ------------------------------------------------------------------ an OpenAI-compatible judge ---------

def test_an_openai_compatible_judge_uses_the_registered_request_and_seeds(run_dir, monkeypatch):
    sent = []

    def fake_request(ep, messages, seed, timeout):
        sent.append((ep.model, seed))
        return {"text": "not json" if len(sent) == 1 else MET, "finish_reason": "stop", "usage": {}, "seconds": 0.1}
    monkeypatch.setattr(judge_run, "_request", fake_request)
    judge = jx.openai_judge("MiniMax-M3", base_url="http://127.0.0.1:1/v1", reasoning={"thinking": {"type": "disabled"}})
    summary = _judge(run_dir, judge, limit=1)
    assert sent == [("MiniMax-M3", jp.JUDGE_REQUEST["seed"]), ("MiniMax-M3", jp.JUDGE_REQUEST["seed"] + 1)]
    assert summary["cost_usd"] is None and summary["n_decided"] == 1
    assert (run_dir / "judges" / judge.judge_id / "decisions.jsonl").exists()


# ------------------------------------------------------------------ comparing judges ------------------

def test_two_judges_are_compared_answer_by_answer(run_dir, tmp_path):
    def half(params, n):
        return _message(MET if "Toy question A" in params["messages"][0]["content"]
                        or "Toy question B" in params["messages"][0]["content"] else NOT_MET)
    _judge(run_dir, _claude(_Client([_message(MET)])))
    _judge(run_dir, _claude(_Client(half), model="claude-sonnet-5-5"))
    out = tmp_path / "decisions.csv"
    report = jx.compare([run_dir], csv_path=out)
    run = report["runs"][0]
    assert run["judges"]["claude-opus-5-5_effort-low"]["score_mean_items"] == 1.0
    assert run["judges"]["claude-sonnet-5-5_effort-low"]["score_mean_items"] == 0.5
    pair = run["pairs"]["claude-opus-5-5_effort-low | claude-sonnet-5-5_effort-low"]
    assert pair["n_answers"] == 4 and pair["share_equal_score"] == 0.5 and pair["mean_difference"] == 0.5
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 8 and {r["judge"] for r in rows} == {"claude-opus-5-5_effort-low", "claude-sonnet-5-5_effort-low"}
    assert {"config_id", "item_id", "sample", "score", "reason", "credits"} <= set(rows[0])


def test_the_registered_judges_scores_are_compared_too(run_dir):
    _judge(run_dir, _claude(_Client([_message(MET)])))
    rows = [dict(r, judge="primary") for r in _decisions(run_dir, "claude-opus-5-5_effort-low")]
    write_jsonl(run_dir / "judge_scores.jsonl", rows)
    report = jx.compare([run_dir])
    assert "registered" in report["runs"][0]["judges"]
    assert report["runs"][0]["pairs"]["claude-opus-5-5_effort-low | registered"]["share_equal_score"] == 1.0


# ------------------------------------------------------------------ a fallback judge ------------------

def _fails_on_a(params, n):
    return _message("not json" if "Toy question A" in params["messages"][0]["content"] else MET)


def test_a_fallback_judges_only_the_answers_the_first_judge_could_not_grade(run_dir):
    _judge(run_dir, _claude(_Client(_fails_on_a)))
    fb_client = _Client([_message(MET)])
    summary = _judge(run_dir, _claude(fb_client, effort="high", model="claude-sonnet-5-5"),
                     only_failed_of="claude-opus-5-5_effort-low")
    assert len(fb_client.sent) == 1 and "Toy question A" in fb_client.sent[0]["messages"][0]["content"]
    assert summary["scope"] == {"only_failed_of": "claude-opus-5-5_effort-low", "n_answers": 1}
    assert summary["complete"] is True and summary["n_decided"] == 1
    report = jx.compare([run_dir], fallbacks={"claude-opus-5-5_effort-low": "claude-sonnet-5-5_effort-high"})
    judges = report["runs"][0]["judges"]
    assert judges["claude-opus-5-5_effort-low"]["score_mean_items"] == 0.75
    combined = judges["claude-opus-5-5_effort-low -> claude-sonnet-5-5_effort-high"]
    assert combined["score_mean_items"] == 1.0 and combined["n_judge_failed"] == 0 and combined["n_decided"] == 4


def test_an_answer_both_judges_fail_still_scores_0(run_dir):
    _judge(run_dir, _claude(_Client(_fails_on_a)))
    _judge(run_dir, _claude(_Client([_message("not json")]), effort="high"), only_failed_of="claude-opus-5-5_effort-low")
    report = jx.compare([run_dir], fallbacks={"claude-opus-5-5_effort-low": "claude-opus-5-5_effort-high"})
    combined = report["runs"][0]["judges"]["claude-opus-5-5_effort-low -> claude-opus-5-5_effort-high"]
    assert combined["score_mean_items"] == 0.75 and combined["n_judge_failed"] == 1


def test_a_fallback_needs_the_first_judges_record(run_dir):
    with pytest.raises(jx.Refused, match="no decisions"):
        _judge(run_dir, _claude(_Client([_message(MET)])), only_failed_of="nobody")


# ------------------------------------------------------------------ keys and the command line -----------

def test_the_api_key_comes_from_the_environment_or_one_line_of_an_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_KEY_TEST", raising=False)
    with pytest.raises(jx.Refused, match="JUDGE_KEY_TEST"):
        jx.api_key("JUDGE_KEY_TEST")
    env = tmp_path / ".env"
    env.write_text(f"OTHER=1\nexport JUDGE_KEY_TEST='{SECRET_KEY}'\n", encoding="utf-8")
    assert jx.api_key("JUDGE_KEY_TEST", env) == SECRET_KEY
    env.write_bytes(f"﻿JUDGE_KEY_TEST={SECRET_KEY}\r\n".encode("utf-8"))     # Windows: BOM and CRLF
    assert jx.api_key("JUDGE_KEY_TEST", env) == SECRET_KEY
    monkeypatch.setenv("JUDGE_KEY_TEST", "from-env")
    assert jx.api_key("JUDGE_KEY_TEST", env) == "from-env"


def test_gb_tier_k_judge_x_and_judges(run_dir, monkeypatch, capsys):
    made = []
    monkeypatch.setattr(jx, "make_anthropic_client", lambda key: made.append(key) or _Client([_message(MET)]))
    monkeypatch.setenv("JUDGE_KEY_TEST", SECRET_KEY)
    rc = krun.main(["judge-x", str(run_dir), "--judge", "anthropic:claude-opus-5-5", "--api-key-env", "JUDGE_KEY_TEST",
                    "--live", "--limit", "2"])
    assert rc == 1 and made == [SECRET_KEY]                     # incomplete: 2 of 4
    assert '"n_decided": 2' in capsys.readouterr().out
    assert krun.main(["judges", str(run_dir)]) == 0
    assert "claude-opus-5-5_effort-low" in capsys.readouterr().out
    for f in (run_dir / "judges").rglob("*"):
        if f.is_file():
            assert SECRET_KEY not in f.read_text(encoding="utf-8")
