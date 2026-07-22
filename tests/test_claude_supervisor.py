import json
import subprocess
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

import stylized_papers.classification.supervisor as supervisor_module
from stylized_papers.classification.supervisor import (
    Account,
    ClaudeSupervisor,
    FailureKind,
    classify_failure,
    fetch_claude_subscription_usage,
    parse_reset_at,
)


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}


def test_usage_probe_derives_account_specific_keychain_service():
    assert supervisor_module._keychain_service(None) == "Claude Code-credentials"
    assert supervisor_module._keychain_service("/alt") == (
        "Claude Code-credentials-fd0c15a1"
    )


def test_usage_probe_returns_only_validated_windows(monkeypatch):
    seen = {}

    def credential_reader(service):
        seen["service"] = service
        return {"accessToken": "super-secret-token"}

    def requester(token, timeout):
        seen["token"] = token
        seen["timeout"] = timeout
        return {
            "five_hour": {
                "utilization": 61.25,
                "resets_at": "2026-07-16T10:10:00+00:00",
                "ignored": "value",
            },
            "seven_day": {
                "utilization": 8.0,
                "resets_at": "2026-07-19T15:00:00+00:00",
            },
            "seven_day_sonnet": None,
            "unrelated": {"secret": "not persisted"},
        }

    monkeypatch.setattr(supervisor_module, "_read_oauth_credential", credential_reader)
    monkeypatch.setattr(supervisor_module, "_request_usage", requester)

    payload = fetch_claude_subscription_usage(
        Account("secondary", {"CLAUDE_CONFIG_DIR": "/alt"})
    )

    assert seen == {
        "service": "Claude Code-credentials-fd0c15a1",
        "token": "super-secret-token",
        "timeout": 5,
    }
    assert payload == {
        "five_hour": {
            "utilization": 61.25,
            "resets_at": "2026-07-16T10:10:00+00:00",
        },
        "seven_day": {
            "utilization": 8.0,
            "resets_at": "2026-07-19T15:00:00+00:00",
        },
    }
    assert "super-secret-token" not in repr(payload)


def test_usage_probe_rejects_invalid_window_without_leaking_token(monkeypatch):
    monkeypatch.setattr(
        supervisor_module,
        "_read_oauth_credential",
        lambda _service: {"accessToken": "super-secret-token"},
    )
    monkeypatch.setattr(
        supervisor_module,
        "_request_usage",
        lambda _token, _timeout: {
            "five_hour": {
                "utilization": "invalid",
                "resets_at": "2026-07-16T10:10:00+00:00",
            },
            "seven_day": {
                "utilization": 8.0,
                "resets_at": "2026-07-19T15:00:00+00:00",
            },
        },
    )

    with pytest.raises(RuntimeError, match="invalid five_hour usage window") as exc:
        fetch_claude_subscription_usage(
            Account("secondary", {"CLAUDE_CONFIG_DIR": "/alt"})
        )

    assert "super-secret-token" not in str(exc.value)


def test_usage_probe_refreshes_oauth_once_after_unauthorized(monkeypatch):
    credentials = iter(
        [{"accessToken": "expired-token"}, {"accessToken": "fresh-token"}]
    )
    requests = []
    refreshes = []

    monkeypatch.setattr(
        supervisor_module,
        "_read_oauth_credential",
        lambda _service: next(credentials),
    )

    def requester(token, _timeout):
        requests.append(token)
        if token == "expired-token":
            raise supervisor_module._UsageUnauthorized()
        return {
            "five_hour": {
                "utilization": 1.0,
                "resets_at": "2026-07-16T10:10:00+00:00",
            },
            "seven_day": {
                "utilization": 8.0,
                "resets_at": "2026-07-19T15:00:00+00:00",
            },
        }

    monkeypatch.setattr(supervisor_module, "_request_usage", requester)
    monkeypatch.setattr(
        supervisor_module,
        "_refresh_oauth",
        lambda account, claude_bin: refreshes.append((account.name, claude_bin)),
    )

    payload = fetch_claude_subscription_usage(
        Account("secondary", {"CLAUDE_CONFIG_DIR": "/alt"}),
        claude_bin="/usr/local/bin/claude",
    )

    assert payload["five_hour"]["utilization"] == 1.0
    assert requests == ["expired-token", "fresh-token"]
    assert refreshes == [("secondary", "/usr/local/bin/claude")]


def completed(
    result='{"ok": true}',
    *,
    usage=None,
    model_usage=None,
    total_cost_usd=None,
):
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": result,
    }
    if usage is not None:
        payload["usage"] = usage
    if model_usage is not None:
        payload["modelUsage"] = model_usage
    if total_cost_usd is not None:
        payload["total_cost_usd"] = total_cost_usd
    return subprocess.CompletedProcess(
        [],
        0,
        json.dumps(payload),
        "",
    )


def failed(message):
    return subprocess.CompletedProcess([], 1, "", message)


def outer_quota():
    return subprocess.CompletedProcess(
        [],
        0,
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "api_error_status": 429,
                "result": (
                    "You've hit your session limit · resets 1:50am "
                    "(Asia/Shanghai)"
                ),
            }
        ),
        "",
    )


def outer_midresponse_server_error():
    return subprocess.CompletedProcess(
        [],
        0,
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "api_error_status": None,
                "result": (
                    "API Error: Server error mid-response. "
                    "The response above may be incomplete."
                ),
            }
        ),
        "",
    )


def outer_midresponse_connection_error():
    return subprocess.CompletedProcess(
        [],
        0,
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": True,
                "api_error_status": None,
                "result": (
                    "API Error: Connection closed mid-response. "
                    "The response above may be incomplete."
                ),
            }
        ),
        "",
    )


def subscription_usage(
    *,
    five_hour=10.0,
    seven_day=10.0,
    five_hour_reset="2026-07-16T13:00:00+00:00",
    seven_day_reset="2026-07-19T15:00:00+00:00",
    seven_day_sonnet=None,
):
    payload = {
        "five_hour": {
            "utilization": five_hour,
            "resets_at": five_hour_reset,
        },
        "seven_day": {
            "utilization": seven_day,
            "resets_at": seven_day_reset,
        },
    }
    if seven_day_sonnet is not None:
        payload["seven_day_sonnet"] = {
            "utilization": seven_day_sonnet,
            "resets_at": seven_day_reset,
        }
    return payload


class UsageSequence:
    def __init__(self, *payloads):
        self.payloads = iter(payloads)
        self.calls = []

    def __call__(self, account):
        self.calls.append(account.name)
        payload = next(self.payloads)
        if isinstance(payload, Exception):
            raise payload
        return payload


class StopAfterFirstSleep(list):
    def append(self, seconds):
        super().append(seconds)
        raise StopIteration


def test_default_supervisor_configures_only_primary():
    instance = ClaudeSupervisor(claude_bin="/usr/bin/true")

    assert instance.accounts == [Account("primary", {})]
    assert set(instance.status["accounts"]) == {"primary"}


def test_empty_account_sequence_is_rejected():
    with pytest.raises(ValueError, match="at least one Claude account"):
        ClaudeSupervisor(accounts=[], claude_bin="/usr/bin/true")


def test_primary_only_resume_discards_secondary_state_and_events(tmp_path):
    state_path = tmp_path / "accounts.json"
    state_path.write_text(
        json.dumps(
            {
                "state": "permanent_error",
                "current_account": "secondary",
                "last_account": "secondary",
                "accounts": {
                    "primary": {"state": "available", "attempts": 7},
                    "secondary": {"state": "available", "attempts": 11},
                },
                "recent_events": [
                    {"state": "running", "account": "primary"},
                    {"state": "permanent_error", "account": "secondary"},
                    {
                        "state": "paused_quota",
                        "account_names": ["primary", "secondary"],
                    },
                ],
            }
        )
    )

    instance = ClaudeSupervisor(
        accounts=(Account("primary", {}),),
        state_path=state_path,
        claude_bin="/usr/bin/true",
    )

    status = instance.status
    assert set(status["accounts"]) == {"primary"}
    assert status["current_account"] is None
    assert status["last_account"] is None
    assert status["accounts"]["primary"]["attempts"] == 7
    assert status["recent_events"] == [
        {"state": "running", "account": "primary"},
        {"state": "paused_quota", "account_names": ["primary"]},
    ]
    assert "secondary" not in state_path.read_text()


def supervisor(
    sequence,
    *,
    sleeps=None,
    events=None,
    now=None,
    state_path=None,
    accounts=None,
    usage_provider=None,
    secondary_hold_path=None,
):
    calls = []
    queue = iter(sequence)

    def runner(command, env, timeout):
        calls.append((command, env, timeout))
        return next(queue)

    kwargs = {}
    if now is not None:
        kwargs["now"] = now
    if state_path is not None:
        kwargs["state_path"] = state_path
    if secondary_hold_path is not None:
        kwargs["secondary_hold_path"] = secondary_hold_path
    instance = ClaudeSupervisor(
        accounts=accounts or [
            Account("primary", {}),
            Account("secondary", {"CLAUDE_CONFIG_DIR": "/alt"}),
        ],
        runner=runner,
        sleeper=(sleeps if sleeps is not None else []).append,
        status_callback=(events if events is not None else []).append,
        poll_seconds=7,
        max_transient_retries=1,
        usage_provider=usage_provider,
        **kwargs,
    )
    return instance, calls


def test_primary_success_uses_pinned_sonnet_and_structured_output():
    instance, calls = supervisor([completed()])

    result = instance.run("classify", SCHEMA)

    assert json.loads(result) == {"ok": True}
    command, env, timeout = calls[0]
    assert env.get("CLAUDE_CONFIG_DIR") is None
    assert command[command.index("--model") + 1] == "claude-sonnet-5"
    assert command[command.index("--effort") + 1] == "medium"
    assert "--json-schema" in command
    assert timeout == 180


def test_primary_success_does_not_query_secondary_reserve_usage():
    usage = UsageSequence(AssertionError("secondary must not be queried"))
    instance, _ = supervisor([completed()], usage_provider=usage)

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert usage.calls == []


def test_secondary_manual_hold_blocks_before_usage_probe_or_subprocess(tmp_path):
    hold_path = tmp_path / "secondary-hold.json"
    hold_path.write_text(
        json.dumps(
            {
                "disabled_until": "2026-07-17T00:00:00+00:00",
                "reason": "manual_hold",
            }
        )
    )
    usage = UsageSequence(AssertionError("manual hold must skip usage probe"))
    sleeps = StopAfterFirstSleep()
    instance, calls = supervisor(
        [failed("usage limit reached")],
        usage_provider=usage,
        secondary_hold_path=hold_path,
        sleeps=sleeps,
        now=lambda: datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc),
    )

    with pytest.raises(StopIteration):
        instance.run("classify", SCHEMA)

    assert len(calls) == 1
    assert usage.calls == []
    secondary = instance.status["accounts"]["secondary"]
    assert secondary["state"] == "policy_paused"
    assert secondary["blocked_until"] == "2026-07-17T00:00:00+00:00"
    assert secondary["reserve_policy"]["triggered_windows"] == ["manual_hold"]


def test_secondary_manual_hold_expiry_restores_reserve_policy(tmp_path):
    hold_path = tmp_path / "secondary-hold.json"
    hold_path.write_text(
        json.dumps(
            {
                "disabled_until": "2026-07-16T11:59:00+00:00",
                "reason": "manual_hold",
            }
        )
    )
    usage = UsageSequence(
        subscription_usage(five_hour=40.0),
        subscription_usage(five_hour=41.0),
    )
    instance, calls = supervisor(
        [failed("usage limit reached"), completed()],
        usage_provider=usage,
        secondary_hold_path=hold_path,
        now=lambda: datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc),
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert len(calls) == 2
    assert usage.calls == ["secondary", "secondary"]


def test_secondary_manual_hold_is_reread_without_restarting_supervisor(tmp_path):
    hold_path = tmp_path / "secondary-hold.json"
    hold_path.write_text(
        json.dumps({"disabled_until": "2026-07-17T00:00:00+00:00"})
    )
    usage = UsageSequence(subscription_usage(five_hour=40.0))
    instance, _ = supervisor(
        [],
        usage_provider=usage,
        secondary_hold_path=hold_path,
        now=lambda: datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc),
    )
    secondary = instance.accounts[1]

    allowed, baseline = instance._secondary_preflight(secondary)
    assert (allowed, baseline) == (False, None)
    assert usage.calls == []

    hold_path.write_text(
        json.dumps({"disabled_until": "2026-07-16T11:59:00+00:00"})
    )
    allowed, baseline = instance._secondary_preflight(secondary)
    assert allowed is True
    assert baseline["five_hour"]["utilization"] == 40.0
    assert usage.calls == ["secondary"]


def test_secondary_reserve_preflight_at_65_percent_starts_no_subprocess():
    usage = UsageSequence(subscription_usage(five_hour=65.0))
    sleeps = StopAfterFirstSleep()
    now = datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc)
    instance, calls = supervisor(
        [failed("usage limit reached")],
        usage_provider=usage,
        sleeps=sleeps,
        now=lambda: now,
    )

    with pytest.raises(StopIteration):
        instance.run("classify", SCHEMA)

    assert len(calls) == 1
    assert usage.calls == ["secondary"]
    secondary = instance.status["accounts"]["secondary"]
    assert secondary["state"] == "policy_paused"
    assert secondary["blocked_until"] == "2026-07-16T13:00:00+00:00"
    assert secondary["reserve_policy"]["triggered_windows"] == ["five_hour"]


def test_secondary_reserve_records_post_call_delta_and_margin():
    usage = UsageSequence(
        subscription_usage(five_hour=50.0),
        subscription_usage(five_hour=56.0),
    )
    instance, calls = supervisor(
        [failed("usage limit reached"), completed()],
        usage_provider=usage,
        now=lambda: datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc),
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}

    assert len(calls) == 2
    assert usage.calls == ["secondary", "secondary"]
    policy = instance.status["accounts"]["secondary"]["reserve_policy"]
    assert policy["max_observed_delta"]["five_hour"] == pytest.approx(6.0)
    assert policy["safety_margin"]["five_hour"] == pytest.approx(7.0)
    assert policy["preflight_cap"]["five_hour"] == pytest.approx(63.0)


def test_secondary_reserve_weekly_guard_uses_weekly_reset():
    usage = UsageSequence(subscription_usage(seven_day=65.0))
    sleeps = StopAfterFirstSleep()
    instance, calls = supervisor(
        [failed("usage limit reached")],
        usage_provider=usage,
        sleeps=sleeps,
        now=lambda: datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc),
    )

    with pytest.raises(StopIteration):
        instance.run("classify", SCHEMA)

    assert len(calls) == 1
    secondary = instance.status["accounts"]["secondary"]
    assert secondary["blocked_until"] == "2026-07-19T15:00:00+00:00"
    assert secondary["reserve_policy"]["triggered_windows"] == ["seven_day"]


def test_secondary_reserve_probe_failure_is_secret_safe_and_fail_closed(tmp_path):
    state_path = tmp_path / "accounts.json"
    usage = UsageSequence(RuntimeError("probe failed with super-secret-token"))
    sleeps = StopAfterFirstSleep()
    now = datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc)
    instance, calls = supervisor(
        [failed("usage limit reached")],
        usage_provider=usage,
        sleeps=sleeps,
        now=lambda: now,
        state_path=state_path,
    )

    with pytest.raises(StopIteration):
        instance.run("classify", SCHEMA)

    assert len(calls) == 1
    secondary = instance.status["accounts"]["secondary"]
    assert secondary["state"] == "policy_paused"
    assert secondary["blocked_until"] == "2026-07-16T12:05:00+00:00"
    assert secondary["reserve_policy"]["error"] == "usage_probe_failed"
    assert "super-secret-token" not in state_path.read_text()


def test_secondary_reserve_policy_survives_resume_without_false_reset_delta(tmp_path):
    state_path = tmp_path / "accounts.json"
    usage = UsageSequence(
        subscription_usage(five_hour=60.0),
        subscription_usage(
            five_hour=1.0,
            five_hour_reset="2026-07-16T18:00:00+00:00",
        ),
    )
    first, _ = supervisor(
        [failed("usage limit reached"), completed()],
        usage_provider=usage,
        now=lambda: datetime(2026, 7, 16, 12, 0, tzinfo=timezone.utc),
        state_path=state_path,
    )

    first.run("classify", SCHEMA)
    first_policy = first.status["accounts"]["secondary"]["reserve_policy"]
    assert first_policy["max_observed_delta"]["five_hour"] == 0.0

    rebuilt, _ = supervisor(
        [],
        usage_provider=UsageSequence(),
        now=lambda: datetime(2026, 7, 16, 12, 1, tzinfo=timezone.utc),
        state_path=state_path,
    )
    rebuilt_policy = rebuilt.status["accounts"]["secondary"]["reserve_policy"]
    assert rebuilt_policy["max_observed_delta"]["five_hour"] == 0.0
    assert "super-secret-token" not in state_path.read_text()


def test_primary_quota_switches_to_secondary_account():
    instance, calls = supervisor(
        [failed("Claude AI usage limit reached; resets at 11:00 PM"), completed()]
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert calls[0][1].get("CLAUDE_CONFIG_DIR") is None
    assert calls[1][1]["CLAUDE_CONFIG_DIR"] == "/alt"


def test_rc_zero_outer_session_quota_switches_and_blocks_primary():
    now = datetime(2026, 7, 14, 0, 30)
    instance, calls = supervisor(
        [outer_quota(), completed()], now=lambda: now
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [None, "/alt"]
    assert instance.status["current_account"] == "secondary"
    assert instance.status["last_account"] == "primary"
    primary = instance.status["accounts"]["primary"]
    assert primary["state"] == "quota"
    assert primary["blocked_until"] == "2026-07-14T01:50:00+08:00"
    assert primary["attempts"] == primary["quota"] == 1


def test_later_run_skips_primary_until_its_reset():
    now = datetime(2026, 7, 14, 0, 30)
    instance, calls = supervisor(
        [outer_quota(), completed(), completed()], now=lambda: now
    )

    instance.run("first", SCHEMA)
    instance.run("second", SCHEMA)

    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [
        None,
        "/alt",
        "/alt",
    ]


def test_quota_without_reset_uses_poll_cooldown_across_calls():
    now = datetime(2026, 7, 14, 0, 30)
    instance, calls = supervisor(
        [failed("usage limit reached"), completed(), completed()],
        now=lambda: now,
    )

    instance.run("first", SCHEMA)
    instance.run("second", SCHEMA)

    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [
        None,
        "/alt",
        "/alt",
    ]


def test_primary_first_resumes_after_reset():
    clock = [datetime(2026, 7, 14, 0, 30)]
    instance, calls = supervisor(
        [outer_quota(), completed(), completed()], now=lambda: clock[0]
    )

    instance.run("first", SCHEMA)
    clock[0] = datetime(2026, 7, 14, 1, 51)
    instance.run("second", SCHEMA)

    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [
        None,
        "/alt",
        None,
    ]
    assert instance.status["accounts"]["primary"]["blocked_until"] is None


def test_both_accounts_limited_waits_then_probes_primary_again():
    clock = [datetime(2026, 7, 14, 0, 30)]

    class AdvancingSleeps(list):
        def append(self, seconds):
            super().append(seconds)
            clock[0] += timedelta(seconds=seconds)

    sleeps = AdvancingSleeps()
    events = []
    instance, calls = supervisor(
        [
            failed("usage limit reached"),
            failed("5-hour limit reached"),
            completed(),
        ],
        sleeps=sleeps,
        events=events,
        now=lambda: clock[0],
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert sleeps == [7]
    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [None, "/alt", None]
    assert any(event["state"] == "paused_quota" for event in events)


def test_temporary_server_limit_retries_same_account_without_switching():
    instance, calls = supervisor(
        [failed("Server is temporarily limiting requests"), completed()]
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [None, None]
    primary = instance.status["accounts"]["primary"]
    assert primary["attempts"] == 2
    assert primary["transient"] == 1
    assert primary["success"] == 1


def test_rc_zero_midresponse_server_error_retries_same_account():
    instance, calls = supervisor(
        [outer_midresponse_server_error(), completed()]
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [None, None]
    primary = instance.status["accounts"]["primary"]
    assert primary["attempts"] == 2
    assert primary["transient"] == 1
    assert primary["success"] == 1


def test_rc_zero_midresponse_connection_error_retries_same_account():
    instance, calls = supervisor(
        [outer_midresponse_connection_error(), completed()]
    )

    assert json.loads(instance.run("classify", SCHEMA)) == {"ok": True}
    assert [call[1].get("CLAUDE_CONFIG_DIR") for call in calls] == [None, None]
    primary = instance.status["accounts"]["primary"]
    assert primary["attempts"] == 2
    assert primary["transient"] == 1
    assert primary["success"] == 1


def test_authentication_failure_is_visible_and_does_not_switch_accounts():
    instance, calls = supervisor([failed("Not logged in. Run claude auth login")])

    with pytest.raises(RuntimeError, match="authentication"):
        instance.run("classify", SCHEMA)

    assert len(calls) == 1
    assert instance.status["accounts"]["primary"]["auth"] == 1


def test_failure_classifier_distinguishes_quota_transient_and_auth():
    assert classify_failure("usage limit reached", "") is FailureKind.QUOTA
    assert classify_failure("", "rate limited by server") is FailureKind.TRANSIENT
    assert classify_failure("not logged in", "") is FailureKind.AUTH
    assert classify_failure("bad request", "") is FailureKind.PERMANENT
    assert classify_failure(outer_quota().stdout, "") is FailureKind.QUOTA
    generic_429 = json.dumps(
        {
            "is_error": True,
            "api_error_status": 429,
            "result": "Rate limit reached · resets shortly",
        }
    )
    assert classify_failure(generic_429, "") is FailureKind.TRANSIENT


def test_reset_time_is_parsed_in_local_day():
    now = datetime(2026, 7, 14, 22, 30)

    assert parse_reset_at("resets at 11:15 PM", now) == datetime(2026, 7, 14, 23, 15)
    assert parse_reset_at("resets at 8:00 AM", now) == datetime(2026, 7, 15, 8, 0)
    assert parse_reset_at("resets 1:50am (Asia/Shanghai)", now) == datetime(
        2026, 7, 15, 1, 50, tzinfo=ZoneInfo("Asia/Shanghai")
    )


def test_reset_timezone_is_respected_from_an_aware_reference():
    now = datetime(2026, 7, 14, 14, 30, tzinfo=timezone.utc)

    assert parse_reset_at("resets 1:50am (Asia/Shanghai)", now) == datetime(
        2026, 7, 15, 1, 50, tzinfo=ZoneInfo("Asia/Shanghai")
    )


def test_success_usage_and_model_usage_accumulate_per_account():
    instance, _ = supervisor(
        [
            completed(
                usage={"input_tokens": 2, "output_tokens": 3},
                model_usage={
                    "sonnet": {
                        "inputTokens": 2,
                        "costUSD": 0.1,
                        "contextWindow": 200_000,
                        "maxOutputTokens": 32_000,
                    }
                },
                total_cost_usd=0.1,
            ),
            completed(
                usage={"input_tokens": 5, "output_tokens": 7},
                model_usage={
                    "sonnet": {
                        "inputTokens": 5,
                        "costUSD": 0.2,
                        "contextWindow": 1_000_000,
                        "maxOutputTokens": 64_000,
                    }
                },
                total_cost_usd=0.2,
            ),
        ]
    )

    instance.run("first", SCHEMA)
    instance.run("second", SCHEMA)

    usage = instance.status["accounts"]["primary"]["usage"]
    assert usage["usage"] == {"input_tokens": 7, "output_tokens": 10}
    assert usage["modelUsage"]["sonnet"]["inputTokens"] == 7
    assert usage["modelUsage"]["sonnet"]["costUSD"] == pytest.approx(0.3)
    assert usage["modelUsage"]["sonnet"]["contextWindow"] == 1_000_000
    assert usage["modelUsage"]["sonnet"]["maxOutputTokens"] == 64_000
    assert usage["total_cost_usd"] == pytest.approx(0.3)


def test_state_persists_cooldown_telemetry_and_safe_status(tmp_path):
    state_path = tmp_path / "accounts.json"
    now = datetime(2026, 7, 14, 0, 30)
    accounts = [
        Account("primary", {"SECRET": "must-not-be-persisted"}),
        Account("secondary", {"CLAUDE_CONFIG_DIR": "/alt"}),
    ]
    first, _ = supervisor(
        [outer_quota(), completed()],
        now=lambda: now,
        state_path=state_path,
        accounts=accounts,
    )
    first.run("first", SCHEMA)

    payload = json.loads(state_path.read_text())
    assert set(payload) == {
        "state",
        "current_account",
        "last_account",
        "accounts",
        "recent_events",
    }
    assert {
        "state",
        "blocked_until",
        "attempts",
        "success",
        "quota",
        "transient",
        "auth",
        "permanent",
        "usage",
    } <= set(payload["accounts"]["primary"])
    persisted = state_path.read_text()
    assert "SECRET" not in persisted
    assert "must-not-be-persisted" not in persisted
    assert payload["recent_events"]

    rebuilt, calls = supervisor(
        [completed()],
        now=lambda: now,
        state_path=state_path,
        accounts=accounts,
    )
    assert json.loads(rebuilt.run("second", SCHEMA)) == {"ok": True}
    assert calls[0][1]["CLAUDE_CONFIG_DIR"] == "/alt"
    assert rebuilt.status["accounts"]["primary"]["quota"] == 1
    assert rebuilt.status["accounts"]["secondary"]["success"] == 2


def test_parent_auth_environment_cannot_collapse_both_accounts(
    monkeypatch,
):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/wrong-account")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-be-used")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "must-not-be-used")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "must-not-be-used")
    instance, calls = supervisor([outer_quota(), completed()])

    instance.run("classify", SCHEMA)

    primary_env = calls[0][1]
    secondary_env = calls[1][1]
    assert "CLAUDE_CONFIG_DIR" not in primary_env
    assert secondary_env["CLAUDE_CONFIG_DIR"] == "/alt"
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        assert key not in primary_env
        assert key not in secondary_env


def test_attempt_is_persisted_before_runner_starts(tmp_path):
    state_path = tmp_path / "accounts.json"
    observed = []

    def runner(_command, _env, _timeout):
        observed.append(json.loads(state_path.read_text()))
        return completed()

    instance = ClaudeSupervisor(
        accounts=[Account("primary", {})],
        runner=runner,
        state_path=state_path,
    )

    instance.run("classify", SCHEMA)

    assert observed[0]["current_account"] == "primary"
    assert observed[0]["accounts"]["primary"]["state"] == "in_use"
    assert observed[0]["accounts"]["primary"]["attempts"] == 1


def test_aware_persisted_reset_loads_with_naive_clock_without_crashing(tmp_path):
    state_path = tmp_path / "accounts.json"
    shanghai = ZoneInfo("Asia/Shanghai")
    first, _ = supervisor(
        [outer_quota(), completed()],
        now=lambda: datetime(2026, 7, 14, 22, 30, tzinfo=shanghai),
        state_path=state_path,
    )
    first.run("first", SCHEMA)

    rebuilt, calls = supervisor(
        [completed()],
        now=lambda: datetime(2026, 7, 14, 22, 40),
        state_path=state_path,
    )

    rebuilt.run("second", SCHEMA)
    assert calls[0][1]["CLAUDE_CONFIG_DIR"] == "/alt"


def test_loaded_partial_usage_schema_is_repaired_before_accumulation(tmp_path):
    state_path = tmp_path / "accounts.json"
    state_path.write_text(
        json.dumps(
            {
                "state": "idle",
                "current_account": None,
                "last_account": None,
                "accounts": {
                    "primary": {
                        "state": "available",
                        "blocked_until": None,
                        "usage": {},
                    }
                },
                "recent_events": [],
            }
        )
    )
    instance, _ = supervisor(
        [completed(usage={"input_tokens": 3}, total_cost_usd=0.2)],
        accounts=[Account("primary", {})],
        state_path=state_path,
    )

    instance.run("classify", SCHEMA)

    assert instance.status["accounts"]["primary"]["usage"]["usage"] == {
        "input_tokens": 3
    }
