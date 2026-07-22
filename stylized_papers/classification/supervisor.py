"""Subscription-aware Claude CLI supervisor for durable classification jobs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


OPERATIONAL_TIMEZONE = ZoneInfo("Asia/Shanghai")


def _system_now() -> datetime:
    return datetime.now().astimezone()


AUTH_ENV_KEYS = (
    "CLAUDE_CONFIG_DIR",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
MODEL_CAPACITY_FIELDS = {"contextWindow", "maxOutputTokens"}
GUARDED_USAGE_WINDOWS = ("five_hour", "seven_day", "seven_day_sonnet")
SECONDARY_RESERVE_CAP = 70.0
SECONDARY_MIN_MARGIN = 5.0
SECONDARY_USAGE_RETRY_SECONDS = 300


class FailureKind(str, Enum):
    QUOTA = "quota"
    TRANSIENT = "transient"
    AUTH = "auth"
    PERMANENT = "permanent"


@dataclass(frozen=True)
class Account:
    name: str
    env: dict[str, str]


Runner = Callable[[list[str], dict[str, str], int], subprocess.CompletedProcess[str]]
StatusCallback = Callable[[dict], None]
UsageProvider = Callable[[Account], dict]


class _UsageUnauthorized(RuntimeError):
    pass


def _keychain_service(config_dir: str | None) -> str:
    if not config_dir:
        return "Claude Code-credentials"
    expanded = os.path.expanduser(config_dir)
    suffix = hashlib.sha256(expanded.encode("utf-8")).hexdigest()[:8]
    return f"Claude Code-credentials-{suffix}"


def _read_oauth_credential(service: str) -> dict:
    proc = subprocess.run(
        ["security", "find-generic-password", "-s", service, "-w"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if proc.returncode != 0:
        raise RuntimeError("Claude OAuth credential is unavailable")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Claude OAuth credential is invalid") from exc
    oauth = payload.get("claudeAiOauth") if isinstance(payload, dict) else None
    token = oauth.get("accessToken") if isinstance(oauth, dict) else None
    if not isinstance(token, str) or not token:
        raise RuntimeError("Claude OAuth access token is unavailable")
    return {"accessToken": token}


def _request_usage(token: str, timeout: int) -> dict:
    request = Request(
        "https://api.anthropic.com/api/oauth/usage",
        headers={
            "Authorization": f"Bearer {token}",
            "anthropic-beta": "oauth-2025-04-20",
            "accept": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 401:
            raise _UsageUnauthorized() from exc
        raise RuntimeError(
            f"Claude usage endpoint returned HTTP {exc.code}"
        ) from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError("Claude usage endpoint is unavailable") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Claude usage endpoint returned invalid data")
    return payload


def _validated_usage_window(payload: dict, name: str) -> dict | None:
    raw = payload.get(name)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise RuntimeError(f"invalid {name} usage window")
    utilization = raw.get("utilization")
    resets_at = raw.get("resets_at")
    if (
        not isinstance(utilization, (int, float))
        or isinstance(utilization, bool)
        or not 0 <= float(utilization) <= 100
        or not isinstance(resets_at, str)
    ):
        raise RuntimeError(f"invalid {name} usage window")
    try:
        reset = datetime.fromisoformat(resets_at)
    except ValueError as exc:
        raise RuntimeError(f"invalid {name} usage window") from exc
    if reset.tzinfo is None or reset.utcoffset() is None:
        raise RuntimeError(f"invalid {name} usage window")
    return {"utilization": float(utilization), "resets_at": resets_at}


def _refresh_oauth(account: Account, claude_bin: str | None) -> None:
    executable = claude_bin or os.environ.get("STYLIZED_CLAUDE_BIN") or shutil.which(
        "claude"
    )
    if not executable:
        raise RuntimeError("Claude CLI is unavailable for OAuth refresh")
    env = os.environ.copy()
    for key in AUTH_ENV_KEYS:
        env.pop(key, None)
    env.update(account.env)
    proc = subprocess.run(
        [
            executable,
            "-p",
            "/usage",
            "--safe-mode",
            "--tools",
            "",
            "--no-session-persistence",
            "--output-format",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError("Claude OAuth refresh failed")


def fetch_claude_subscription_usage(
    account: Account,
    *,
    claude_bin: str | None = None,
) -> dict:
    """Fetch validated subscription usage without issuing a model request."""
    service = _keychain_service(account.env.get("CLAUDE_CONFIG_DIR"))
    credential = _read_oauth_credential(service)
    try:
        payload = _request_usage(credential["accessToken"], 5)
    except _UsageUnauthorized:
        _refresh_oauth(account, claude_bin)
        credential = _read_oauth_credential(service)
        try:
            payload = _request_usage(credential["accessToken"], 5)
        except _UsageUnauthorized as exc:
            raise RuntimeError("Claude usage authorization failed") from exc
    windows = {}
    for name in ("five_hour", "seven_day", "seven_day_sonnet"):
        window = _validated_usage_window(payload, name)
        if window is not None:
            windows[name] = window
    if "five_hour" not in windows or "seven_day" not in windows:
        raise RuntimeError("Claude usage endpoint omitted required windows")
    return windows


def classify_failure(stdout: str, stderr: str) -> FailureKind:
    try:
        outer = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        outer = None
    if isinstance(outer, dict):
        result = outer.get("result")
        if outer.get("is_error") is True and outer.get("api_error_status") == 429:
            if (
                isinstance(result, str)
                and "you've hit your session limit" in result.casefold()
                and "resets" in result.casefold()
            ):
                return FailureKind.QUOTA
            return FailureKind.TRANSIENT

    text = f"{stdout}\n{stderr}".casefold()
    quota_patterns = (
        "usage limit reached",
        "5-hour limit reached",
        "5 hour limit reached",
        "weekly limit reached",
        "you've hit your session limit",
    )
    if any(pattern in text for pattern in quota_patterns):
        return FailureKind.QUOTA
    if any(
        pattern in text
        for pattern in (
            "not logged in",
            "auth login",
            "authentication failed",
            "invalid api key",
            "oauth token",
        )
    ):
        return FailureKind.AUTH
    if any(
        pattern in text
        for pattern in (
            "temporarily limiting",
            "rate limited by server",
            "overloaded",
            "service unavailable",
            "mid-response",
            "timed out",
            "timeout",
            "http 529",
        )
    ):
        return FailureKind.TRANSIENT
    return FailureKind.PERMANENT


def parse_reset_at(text: str, now: datetime | None = None) -> datetime | None:
    reference = now or datetime.now().astimezone()
    match = re.search(
        r"resets?\s+(?:at\s+)?(\d{1,2}):(\d{2})\s*([ap]m)"
        r"(?:\s*\(([^)]+)\))?",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    hour = int(match.group(1)) % 12
    if match.group(3).casefold() == "pm":
        hour += 12
    reset_reference = reference
    timezone_name = match.group(4)
    if timezone_name:
        try:
            reset_zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            reset_zone = None
        if reset_zone is not None:
            if reference.tzinfo is None or reference.utcoffset() is None:
                reset_reference = reference.replace(tzinfo=reset_zone)
            else:
                reset_reference = reference.astimezone(reset_zone)
    candidate = reset_reference.replace(
        hour=hour,
        minute=int(match.group(2)),
        second=0,
        microsecond=0,
    )
    if candidate <= reset_reference:
        candidate += timedelta(days=1)
    return candidate


def _default_runner(
    command: list[str], env: dict[str, str], timeout: int
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


class ClaudeSupervisor:
    def __init__(
        self,
        *,
        accounts: Sequence[Account] | None = None,
        runner: Runner = _default_runner,
        sleeper: Callable[[float], None] = time.sleep,
        status_callback: StatusCallback | None = None,
        poll_seconds: int = 900,
        max_transient_retries: int = 2,
        timeout: int = 180,
        claude_bin: str | None = None,
        state_path: str | os.PathLike[str] | None = None,
        secondary_hold_path: str | os.PathLike[str] | None = None,
        now: Callable[[], datetime] = _system_now,
        usage_provider: UsageProvider | None = None,
    ) -> None:
        self.accounts = list(
            accounts if accounts is not None else (Account("primary", {}),)
        )
        if not self.accounts:
            raise ValueError("at least one Claude account is required")
        self.runner = runner
        self.sleeper = sleeper
        self.status_callback = status_callback or (lambda event: None)
        self.poll_seconds = poll_seconds
        self.max_transient_retries = max_transient_retries
        self.timeout = timeout
        self.state_path = Path(state_path) if state_path is not None else None
        self.secondary_hold_path = (
            Path(secondary_hold_path) if secondary_hold_path is not None else None
        )
        self.now = now
        self.usage_provider = usage_provider
        self.claude_bin = (
            claude_bin
            or os.environ.get("STYLIZED_CLAUDE_BIN")
            or shutil.which("claude")
        )
        if not self.claude_bin:
            raise RuntimeError("Claude CLI is not available")
        self._status = {
            "state": "idle",
            "current_account": None,
            "last_account": None,
            "accounts": {
                account.name: self._new_account_status() for account in self.accounts
            },
            "recent_events": [],
        }
        if (
            self.usage_provider is not None or self.secondary_hold_path is not None
        ) and "secondary" in self._status["accounts"]:
            self._status["accounts"]["secondary"]["reserve_policy"] = (
                self._new_reserve_policy()
            )
        self._load_state()
        self._expire_cooldowns()
        self._persist()

    @staticmethod
    def _new_account_status() -> dict:
        return {
            "state": "available",
            "blocked_until": None,
            "attempts": 0,
            "success": 0,
            "quota": 0,
            "transient": 0,
            "auth": 0,
            "permanent": 0,
            "usage": {
                "usage": {},
                "modelUsage": {},
                "total_cost_usd": 0.0,
            },
        }

    @staticmethod
    def _new_reserve_policy() -> dict:
        return {
            "reserve_cap": SECONDARY_RESERVE_CAP,
            "min_margin": SECONDARY_MIN_MARGIN,
            "max_observed_delta": {
                name: 0.0 for name in GUARDED_USAGE_WINDOWS
            },
            "safety_margin": {
                name: SECONDARY_MIN_MARGIN for name in GUARDED_USAGE_WINDOWS
            },
            "preflight_cap": {
                name: SECONDARY_RESERVE_CAP - SECONDARY_MIN_MARGIN
                for name in GUARDED_USAGE_WINDOWS
            },
            "windows": {},
            "triggered_windows": [],
            "last_checked_at": None,
            "error": None,
        }

    @staticmethod
    def _recompute_reserve_thresholds(policy: dict) -> None:
        for name in GUARDED_USAGE_WINDOWS:
            observed = policy["max_observed_delta"].get(name, 0.0)
            margin = max(SECONDARY_MIN_MARGIN, float(observed) + 1.0)
            policy["safety_margin"][name] = margin
            policy["preflight_cap"][name] = SECONDARY_RESERVE_CAP - margin

    def _load_reserve_policy(self, target: dict, source: dict) -> None:
        target_policy = target.get("reserve_policy")
        source_policy = source.get("reserve_policy")
        if not isinstance(target_policy, dict) or not isinstance(source_policy, dict):
            return
        observed = source_policy.get("max_observed_delta")
        if isinstance(observed, dict):
            for name in GUARDED_USAGE_WINDOWS:
                value = observed.get(name)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value >= 0
                ):
                    target_policy["max_observed_delta"][name] = float(value)
        windows = source_policy.get("windows")
        if isinstance(windows, dict):
            for name in GUARDED_USAGE_WINDOWS:
                try:
                    window = _validated_usage_window(windows, name)
                except RuntimeError:
                    window = None
                if window is not None:
                    target_policy["windows"][name] = window
        triggered = source_policy.get("triggered_windows")
        if isinstance(triggered, list):
            target_policy["triggered_windows"] = [
                name for name in triggered if name in GUARDED_USAGE_WINDOWS
            ]
        checked_at = source_policy.get("last_checked_at")
        if isinstance(checked_at, str):
            target_policy["last_checked_at"] = checked_at
        if source_policy.get("error") == "usage_probe_failed":
            target_policy["error"] = "usage_probe_failed"
        self._recompute_reserve_thresholds(target_policy)

    @property
    def status(self) -> dict:
        return json.loads(json.dumps(self._status, ensure_ascii=False))

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"invalid Claude supervisor state: {self.state_path}")
        account_names = set(self._status["accounts"])
        for key in ("current_account", "last_account"):
            value = loaded.get(key)
            if value in account_names:
                self._status[key] = value
        if isinstance(loaded.get("state"), str):
            self._status["state"] = loaded["state"]
        if isinstance(loaded.get("recent_events"), list):
            retained_events = []
            for value in loaded["recent_events"][-50:]:
                if not isinstance(value, dict):
                    continue
                event = json.loads(json.dumps(value))
                account = event.get("account")
                if isinstance(account, str) and account not in account_names:
                    continue
                names = event.get("account_names")
                if isinstance(names, list):
                    event["account_names"] = [
                        name for name in names if name in account_names
                    ]
                    if not event["account_names"]:
                        continue
                retained_events.append(event)
            self._status["recent_events"] = retained_events
        loaded_accounts = loaded.get("accounts")
        if not isinstance(loaded_accounts, dict):
            return
        for name, target in self._status["accounts"].items():
            source = loaded_accounts.get(name)
            if not isinstance(source, dict):
                continue
            if source.get("state") in {
                "available",
                "in_use",
                "quota",
                "policy_paused",
            }:
                target["state"] = source["state"]
            if isinstance(source.get("blocked_until"), str):
                target["blocked_until"] = source["blocked_until"]
            for key in (
                "attempts",
                "success",
                "quota",
                "transient",
                "auth",
                "permanent",
            ):
                if isinstance(source.get(key), int):
                    target[key] = source[key]
            source_usage = source.get("usage")
            if isinstance(source_usage, dict):
                for key in ("usage", "modelUsage"):
                    value = source_usage.get(key)
                    if isinstance(value, dict):
                        target["usage"][key] = json.loads(json.dumps(value))
                cost = source_usage.get("total_cost_usd")
                if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                    target["usage"]["total_cost_usd"] = cost
            self._load_reserve_policy(target, source)

    def _current_time(self) -> datetime:
        current = self.now()
        if current.tzinfo is None or current.utcoffset() is None:
            return current.replace(tzinfo=OPERATIONAL_TIMEZONE)
        return current

    @staticmethod
    def _aware(value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=OPERATIONAL_TIMEZONE)
        return value

    def _persist(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.state_path.parent,
                prefix=f".{self.state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(self._status, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.state_path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _blocked_until(self, account_name: str) -> datetime | None:
        value = self._status["accounts"][account_name]["blocked_until"]
        if not isinstance(value, str):
            return None
        try:
            return self._aware(datetime.fromisoformat(value))
        except ValueError:
            return None

    def _expire_cooldowns(self) -> None:
        changed = False
        current = self._current_time()
        for record in self._status["accounts"].values():
            value = record["blocked_until"]
            if not isinstance(value, str):
                continue
            try:
                blocked_until = self._aware(datetime.fromisoformat(value))
            except ValueError:
                blocked_until = current
            if blocked_until <= current:
                record["blocked_until"] = None
                if record["state"] in {"quota", "policy_paused"}:
                    record["state"] = "available"
                changed = True
        if changed:
            self._persist()

    def _emit(self, state: str, **details) -> None:
        self._status["state"] = state
        event = {"at": self._current_time().isoformat(), "state": state, **details}
        self._status["recent_events"].append(event)
        self._status["recent_events"] = self._status["recent_events"][-50:]
        self._persist()
        payload = self.status
        payload.update(details)
        self.status_callback(payload)

    def _probe_secondary_usage(self, account: Account) -> dict:
        if self.usage_provider is None:
            raise RuntimeError("secondary usage provider is not configured")
        payload = self.usage_provider(account)
        if not isinstance(payload, dict):
            raise RuntimeError("secondary usage provider returned invalid data")
        windows = {}
        for name in GUARDED_USAGE_WINDOWS:
            window = _validated_usage_window(payload, name)
            if window is not None:
                windows[name] = window
        if "five_hour" not in windows or "seven_day" not in windows:
            raise RuntimeError("secondary usage provider omitted required windows")
        return windows

    def _apply_reserve_snapshot(
        self,
        account: Account,
        windows: dict,
        baseline: dict | None = None,
    ) -> list[str]:
        policy = self._status["accounts"][account.name]["reserve_policy"]
        if baseline is not None:
            for name, current in windows.items():
                previous = baseline.get(name)
                if not isinstance(previous, dict):
                    continue
                if current["resets_at"] != previous.get("resets_at"):
                    continue
                delta = current["utilization"] - previous.get("utilization", 0.0)
                if delta >= 0:
                    policy["max_observed_delta"][name] = max(
                        policy["max_observed_delta"].get(name, 0.0),
                        float(delta),
                    )
        self._recompute_reserve_thresholds(policy)
        policy["windows"] = json.loads(json.dumps(windows))
        policy["last_checked_at"] = self._current_time().isoformat()
        policy["error"] = None
        triggered = [
            name
            for name, window in windows.items()
            if window["utilization"] >= policy["preflight_cap"][name]
        ]
        policy["triggered_windows"] = triggered
        return triggered

    def _pause_secondary_policy(
        self,
        account: Account,
        *,
        blocked_until: datetime,
        triggered_windows: list[str],
        error: str | None = None,
    ) -> None:
        record = self._status["accounts"][account.name]
        record["state"] = "policy_paused"
        record["blocked_until"] = blocked_until.isoformat()
        self._status["current_account"] = None
        policy = record["reserve_policy"]
        policy["triggered_windows"] = triggered_windows
        policy["error"] = error
        if error is not None:
            self._emit(
                error,
                account=account.name,
                retry_at=blocked_until.isoformat(),
            )
        else:
            self._emit(
                "account_policy_paused",
                account=account.name,
                triggered_windows=triggered_windows,
                reset_at=blocked_until.isoformat(),
            )

    def _active_secondary_hold(self) -> datetime | None:
        if self.secondary_hold_path is None:
            return None
        try:
            payload = json.loads(
                self.secondary_hold_path.read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            return None
        if not isinstance(payload, dict):
            raise ValueError("secondary hold must be a JSON object")
        disabled_until = payload.get("disabled_until")
        if not isinstance(disabled_until, str):
            raise ValueError("secondary hold requires disabled_until")
        parsed = datetime.fromisoformat(disabled_until)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("secondary hold timestamp must include a timezone")
        hold_until = self._aware(parsed)
        return hold_until if hold_until > self._current_time() else None

    def _secondary_preflight(self, account: Account) -> tuple[bool, dict | None]:
        if account.name != "secondary":
            return True, None
        try:
            hold_until = self._active_secondary_hold()
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            retry_at = self._current_time() + timedelta(
                seconds=SECONDARY_USAGE_RETRY_SECONDS
            )
            self._pause_secondary_policy(
                account,
                blocked_until=retry_at,
                triggered_windows=["manual_hold_invalid"],
                error="secondary_hold_invalid",
            )
            return False, None
        if hold_until is not None:
            self._pause_secondary_policy(
                account,
                blocked_until=hold_until,
                triggered_windows=["manual_hold"],
            )
            return False, None
        if self.usage_provider is None:
            return True, None
        try:
            windows = self._probe_secondary_usage(account)
        except Exception:
            retry_at = self._current_time() + timedelta(
                seconds=SECONDARY_USAGE_RETRY_SECONDS
            )
            self._pause_secondary_policy(
                account,
                blocked_until=retry_at,
                triggered_windows=[],
                error="usage_probe_failed",
            )
            return False, None
        triggered = self._apply_reserve_snapshot(account, windows)
        if not triggered:
            return True, windows
        reset_at = max(
            self._aware(datetime.fromisoformat(windows[name]["resets_at"]))
            for name in triggered
        )
        self._pause_secondary_policy(
            account,
            blocked_until=reset_at,
            triggered_windows=triggered,
        )
        return False, None

    def _secondary_postflight(self, account: Account, baseline: dict | None) -> bool:
        if self.usage_provider is None or account.name != "secondary":
            return False
        try:
            windows = self._probe_secondary_usage(account)
        except Exception:
            retry_at = self._current_time() + timedelta(
                seconds=SECONDARY_USAGE_RETRY_SECONDS
            )
            self._pause_secondary_policy(
                account,
                blocked_until=retry_at,
                triggered_windows=[],
                error="usage_probe_failed",
            )
            return True
        triggered = self._apply_reserve_snapshot(account, windows, baseline)
        if not triggered:
            return False
        reset_at = max(
            self._aware(datetime.fromisoformat(windows[name]["resets_at"]))
            for name in triggered
        )
        self._pause_secondary_policy(
            account,
            blocked_until=reset_at,
            triggered_windows=triggered,
        )
        return True

    def _begin_attempt(self, account: Account) -> None:
        previous = self._status["current_account"]
        if previous is not None and previous != account.name:
            self._status["last_account"] = previous
        for name, record in self._status["accounts"].items():
            if name != account.name and record["state"] == "in_use":
                record["state"] = "available"
        self._status["current_account"] = account.name
        record = self._status["accounts"][account.name]
        record["state"] = "in_use"
        record["attempts"] += 1
        self._persist()

    @staticmethod
    def _accumulate(target: dict, addition: dict) -> None:
        for key, value in addition.items():
            if isinstance(value, dict):
                nested = target.setdefault(key, {})
                if isinstance(nested, dict):
                    ClaudeSupervisor._accumulate(nested, value)
                else:
                    target[key] = value
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                previous = target.get(key, 0)
                if not isinstance(previous, (int, float)) or isinstance(previous, bool):
                    previous = 0
                target[key] = previous + value
            else:
                target[key] = value

    @staticmethod
    def _accumulate_model_usage(target: dict, addition: dict) -> None:
        for model, metrics in addition.items():
            if not isinstance(metrics, dict):
                target[model] = metrics
                continue
            accumulated = target.setdefault(model, {})
            if not isinstance(accumulated, dict):
                accumulated = {}
                target[model] = accumulated
            for key, value in metrics.items():
                if key in MODEL_CAPACITY_FIELDS:
                    accumulated[key] = value
                else:
                    ClaudeSupervisor._accumulate(accumulated, {key: value})

    def _record_usage(self, account: Account, outer: dict | None) -> None:
        if not isinstance(outer, dict):
            return
        accumulated = self._status["accounts"][account.name]["usage"]
        usage = outer.get("usage")
        if isinstance(usage, dict):
            self._accumulate(accumulated["usage"], usage)
        model_usage = outer.get("modelUsage")
        if isinstance(model_usage, dict):
            self._accumulate_model_usage(accumulated["modelUsage"], model_usage)
        cost = outer.get("total_cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            accumulated["total_cost_usd"] += cost

    @staticmethod
    def _outer_result(proc: subprocess.CompletedProcess[str]) -> dict | None:
        if proc.returncode != 0:
            return None
        try:
            outer = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return None
        return outer if isinstance(outer, dict) else None

    def _command(self, prompt: str, schema: dict) -> list[str]:
        return [
            self.claude_bin,
            "-p",
            "--safe-mode",
            "--model",
            "claude-sonnet-5",
            "--effort",
            "medium",
            "--tools",
            "",
            "--system-prompt",
            "Classify only from supplied evidence. Return only the required JSON.",
            "--no-session-persistence",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
            prompt,
        ]

    @staticmethod
    def _semantic_result(proc: subprocess.CompletedProcess[str]) -> str | None:
        outer = ClaudeSupervisor._outer_result(proc)
        if outer is None:
            return None
        if outer.get("is_error") or outer.get("subtype") != "success":
            return None
        structured = outer.get("structured_output")
        if structured is not None:
            return json.dumps(structured, ensure_ascii=False)
        result = outer.get("result")
        return result if isinstance(result, str) and result.strip() else None

    def run(self, prompt: str, schema: dict) -> str:
        command = self._command(prompt, schema)
        while True:
            self._expire_cooldowns()
            for account in self.accounts:
                blocked_until = self._blocked_until(account.name)
                if blocked_until is not None and blocked_until > self._current_time():
                    continue
                transient_attempts = 0
                while True:
                    allowed, reserve_baseline = self._secondary_preflight(account)
                    if not allowed:
                        break
                    self._begin_attempt(account)
                    env = os.environ.copy()
                    for key in AUTH_ENV_KEYS:
                        env.pop(key, None)
                    env.update(account.env)
                    try:
                        proc = self.runner(command, env, self.timeout)
                    except subprocess.TimeoutExpired:
                        proc = subprocess.CompletedProcess(
                            command, 1, "", "Claude CLI timed out"
                        )

                    semantic = self._semantic_result(proc)
                    if semantic is not None:
                        record = self._status["accounts"][account.name]
                        record["success"] += 1
                        record["state"] = "in_use"
                        record["blocked_until"] = None
                        self._status["current_account"] = account.name
                        self._record_usage(account, self._outer_result(proc))
                        policy_paused = self._secondary_postflight(
                            account, reserve_baseline
                        )
                        if not policy_paused:
                            self._emit("running", account=account.name)
                        return semantic

                    kind = classify_failure(proc.stdout, proc.stderr)
                    record = self._status["accounts"][account.name]
                    record[kind.value] += 1
                    self._status["last_account"] = account.name
                    if kind is FailureKind.TRANSIENT:
                        if transient_attempts < self.max_transient_retries:
                            transient_attempts += 1
                            self._emit(
                                "retrying_transient",
                                account=account.name,
                                attempt=transient_attempts,
                            )
                            continue
                        record["state"] = "available"
                        self._status["current_account"] = None
                        self._emit("transient_error", account=account.name)
                        raise RuntimeError(
                            f"Claude transient failure persisted on {account.name}: "
                            f"{(proc.stderr or proc.stdout).strip()[:300]}"
                        )
                    if kind is FailureKind.AUTH:
                        record["state"] = "available"
                        self._status["current_account"] = None
                        self._emit("authentication_error", account=account.name)
                        raise RuntimeError(
                            f"Claude authentication failure on {account.name}: "
                            f"{(proc.stderr or proc.stdout).strip()[:300]}"
                        )
                    if kind is FailureKind.PERMANENT:
                        record["state"] = "available"
                        self._status["current_account"] = None
                        self._emit("permanent_error", account=account.name)
                        raise RuntimeError(
                            f"Claude permanent failure on {account.name}: "
                            f"{(proc.stderr or proc.stdout).strip()[:300]}"
                        )

                    reset = parse_reset_at(
                        f"{proc.stdout}\n{proc.stderr}", now=self._current_time()
                    )
                    if reset is None:
                        reset = self._current_time() + timedelta(
                            seconds=self.poll_seconds
                        )
                    record["blocked_until"] = reset.isoformat()
                    record["state"] = "quota"
                    self._status["current_account"] = None
                    self._emit(
                        "account_quota",
                        account=account.name,
                        reset_at=reset.isoformat() if reset else None,
                    )
                    break

            wait_seconds = self.poll_seconds
            quota_resets = [
                reset
                for account in self.accounts
                if (reset := self._blocked_until(account.name)) is not None
                and reset > self._current_time()
            ]
            if quota_resets:
                until_reset = max(
                    1,
                    int(
                        (min(quota_resets) - self._current_time()).total_seconds()
                    )
                    + 1,
                )
                wait_seconds = min(wait_seconds, until_reset)
            pause_state = (
                "paused_policy"
                if any(
                    record["state"] == "policy_paused"
                    for record in self._status["accounts"].values()
                )
                else "paused_quota"
            )
            self._emit(
                pause_state,
                account_names=[account.name for account in self.accounts],
                sleep_seconds=wait_seconds,
            )
            self.sleeper(wait_seconds)
