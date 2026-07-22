"""Read-only localhost dashboard for the integrated stylized-paper pipeline."""

from __future__ import annotations

import argparse
import json
import os
import stat
import threading
import time
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, quote, urlsplit

from stylized_papers.classification.models import CLASSIFIER_VERSION
from stylized_papers.classification.supervisor import Account, fetch_claude_subscription_usage
from . import CatalogRepository
from .catalog import JOURNAL_KEY
from .views import render_page


LABELS = ("stylized_core", "hybrid", "not_stylized", "uncertain")
OVERVIEW_LABELS = (
    "stylized_core",
    "hybrid",
    "legacy_stylized",
    "not_stylized",
    "uncertain",
)
OVERVIEW_SCHEMA_VERSION = "overview-v1"
OVERVIEW_SIGNATURE_INTERVAL = 30.0
OVERVIEW_REBUILD_INTERVAL = 60.0
OVERVIEW_SAFETY_REFRESH_INTERVAL = 600.0
QUOTA_REFRESH_INTERVAL = 60.0
QUOTA_WINDOWS = ("five_hour", "seven_day")
QUOTA_ERROR = "quota usage temporarily unavailable"
ACTIVITY_MAX_SAFE_INTEGER = 2**53 - 1
ACTIVITY_STAGE_PRIORITY = {"download": 0, "classification": 1}
ORCHESTRATOR_STATUS_FIELDS = (
    "state",
    "pipeline_pid",
    "run_id",
    "updated_at",
)
DOWNLOAD_STATUS_FIELDS = (
    "state",
    "stage",
    "reason",
    "done",
    "total",
    "doi",
    "title",
    "year",
    "month",
    "success",
    "transient",
    "attempts",
    "updated_at",
)
CLASSIFICATION_STATUS_FIELDS = (
    "state",
    "year",
    "month",
    "completed_month",
    "total_month",
    "updated_at",
)
ACCOUNT_FIELDS = (
    "state",
    "status",
    "blocked_until",
    "attempts",
    "calls",
    "success",
    "quota",
    "transient",
    "auth",
    "permanent",
    "input_tokens",
    "output_tokens",
)
TOKEN_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
MODEL_USAGE_FIELDS = (
    "inputTokens",
    "outputTokens",
    "cacheCreationInputTokens",
    "cacheReadInputTokens",
    "costUSD",
)
EVENT_FIELDS = (
    "at",
    "state",
    "event",
    "account",
    "attempt",
    "reset_at",
    "sleep_seconds",
)
FAILURE_FIELDS = (
    "doi",
    "title",
    "year",
    "month",
    "reason",
    "transient",
    "attempts",
    "route",
    "recovered",
)


def _safe_scalar(value):
    return value if value is None or isinstance(value, (str, int, float, bool)) else None


def _project_fields(payload: object, fields: tuple[str, ...]) -> dict:
    if not isinstance(payload, dict):
        return {}
    projected = {}
    for key in fields:
        if key not in payload:
            continue
        value = _safe_scalar(payload[key])
        if value is not None or payload[key] is None:
            projected[key] = value
    return projected


def _project_usage(payload: object) -> dict:
    if not isinstance(payload, dict):
        return {}
    projected = {}
    token_usage = _project_fields(payload.get("usage"), TOKEN_USAGE_FIELDS)
    if token_usage:
        projected["usage"] = token_usage
    models = payload.get("modelUsage")
    if isinstance(models, dict):
        projected_models = {
            name: _project_fields(value, MODEL_USAGE_FIELDS)
            for name, value in models.items()
            if isinstance(name, str)
            and 0 < len(name) <= 80
            and all(character.isalnum() or character in "._:-" for character in name)
            and isinstance(value, dict)
        }
        if projected_models:
            projected["modelUsage"] = projected_models
    total_cost = _safe_scalar(payload.get("total_cost_usd"))
    if total_cost is not None:
        projected["total_cost_usd"] = total_cost
    return projected


def _project_accounts(payload: object) -> dict:
    default = {
        "state": "unknown",
        "current_account": None,
        "last_account": None,
        "accounts": {},
        "recent_events": [],
    }
    if not isinstance(payload, dict):
        return default
    projected = dict(default)
    if "state" in payload:
        projected["state"] = _safe_scalar(payload["state"])
    for key in ("current_account", "last_account"):
        if payload.get(key) == "primary":
            projected[key] = "primary"

    accounts = payload.get("accounts")
    if isinstance(accounts, dict):
        for name, value in accounts.items():
            if name != "primary" or not isinstance(value, dict):
                continue
            account = _project_fields(value, ACCOUNT_FIELDS)
            usage = _project_usage(value.get("usage"))
            if usage:
                account["usage"] = usage
            projected["accounts"][name] = account

    events = payload.get("recent_events")
    if isinstance(events, list):
        for value in events:
            if not isinstance(value, dict):
                continue
            if value.get("account") not in (None, "primary"):
                continue
            event = _project_fields(value, EVENT_FIELDS)
            if isinstance(value.get("account_names"), list):
                event["account_names"] = [
                    item for item in value["account_names"] if item == "primary"
                ]
                if not event["account_names"]:
                    continue
            if event:
                projected["recent_events"].append(event)
    return projected


def _project_failures(payload: object) -> list[dict]:
    if not isinstance(payload, list):
        return []
    return [
        projected
        for value in payload
        if (projected := _project_fields(value, FAILURE_FIELDS))
    ]


def _load_json(path: Path, default):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return default
    return payload if isinstance(payload, type(default)) else default


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def _session_limit_record(record: dict) -> bool:
    decision = record.get("decision")
    nested = decision.get("attempt_errors") if isinstance(decision, dict) else None
    errors = nested if isinstance(nested, dict) else record.get("attempt_errors")
    if not isinstance(errors, dict):
        return False
    return any(
        isinstance(error, str) and "session limit" in error.casefold()
        for error in errors.values()
    )


def summarize_result_payload(payload: dict) -> dict:
    """Return the compact fields needed by the live status snapshot."""
    rows = payload.get("all", [])
    if not isinstance(rows, list):
        return {
            "valid": False,
            "counts": dict.fromkeys(LABELS, 0),
            "total_classified": 0,
            "metadata_total": 0,
            "contaminated_count": 0,
        }

    counts = Counter()
    contaminated = 0
    for record in rows:
        if not isinstance(record, dict):
            continue
        label = record.get("label")
        if label in LABELS:
            counts[label] += 1
        contaminated += int(_session_limit_record(record))
    metadata_total = payload.get("total_metadata", 0)
    return {
        "valid": True,
        "counts": {label: counts.get(label, 0) for label in LABELS},
        "total_classified": len(rows),
        "metadata_total": metadata_total if isinstance(metadata_total, int) else 0,
        "contaminated_count": contaminated,
    }


class ResultSummaryCache:
    """Thread-safe per-result summary cache keyed by path and file identity."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[int, int, int, int, dict]] = {}

    def summarize(self, path: Path) -> dict:
        summary = summarize_result_payload({})
        for _attempt in range(2):
            try:
                before = path.stat()
            except OSError:
                return summarize_result_payload({})
            signature = (
                before.st_dev,
                before.st_ino,
                before.st_mtime_ns,
                before.st_size,
            )
            with self._lock:
                cached = self._cache.get(path)
                if cached is not None and cached[:4] == signature:
                    return cached[4]
                summary = summarize_result_payload(_load_json(path, {}))
                try:
                    after = path.stat()
                except OSError:
                    continue
                after_signature = (
                    after.st_dev,
                    after.st_ino,
                    after.st_mtime_ns,
                    after.st_size,
                )
                if after_signature == signature:
                    self._cache[path] = (*signature, summary)
                    return summary
        return summarize_result_payload({})


class OverviewSummaryCache:
    """Serve cheap corpus summaries while one strict refresh runs off-thread."""

    def __init__(
        self,
        repository,
        *,
        clock=time.monotonic,
        wall_clock=lambda: datetime.now(timezone.utc).isoformat(),
        submit=None,
    ):
        self._repository = repository
        self._clock = clock
        self._wall_clock = wall_clock
        self._submit = submit or self._start_daemon
        self._lock = threading.Lock()
        self._seed_condition = threading.Condition(self._lock)
        self._seeding = False
        self._seed = None
        self._ready = None
        self._refreshing = False
        self._last_signature = None
        self._observed_signature = None
        self._last_signature_check = float("-inf")
        self._last_rebuild = float("-inf")
        self._last_error = None
        self._dirty = True

    @staticmethod
    def _start_daemon(target):
        threading.Thread(target=target, daemon=True).start()

    def _ensure_seed(self) -> None:
        with self._seed_condition:
            while self._seed is None and self._seeding:
                self._seed_condition.wait()
            if self._seed is not None:
                return
            self._seeding = True

        candidate = None
        try:
            try:
                projection = self._repository.overview_projection(
                    include_full_text=False
                )
                candidate = self._envelope(projection, self._wall_clock())
            except Exception:
                candidate = self._envelope(
                    self._unknown_projection(),
                    self._wall_clock(),
                )
        finally:
            with self._seed_condition:
                if candidate is not None and self._seed is None:
                    self._seed = candidate
                self._seeding = False
                self._seed_condition.notify_all()

    def snapshot(self) -> dict:
        self._ensure_seed()

        now = self._clock()
        with self._lock:
            should_check = (
                now - self._last_signature_check
                >= OVERVIEW_SIGNATURE_INTERVAL
            )
            if should_check:
                self._last_signature_check = now

        signature = None
        if should_check:
            try:
                signature = self._repository.overview_signature()
            except (OSError, RuntimeError):
                with self._lock:
                    self._last_error = "overview input scan failed"
                    self._dirty = True
            else:
                with self._lock:
                    self._observed_signature = signature
                    if self._last_signature != signature:
                        self._dirty = True

        target = None
        with self._lock:
            safety_due = (
                self._ready is not None
                and now - self._last_rebuild
                >= OVERVIEW_SAFETY_REFRESH_INTERVAL
            )
            interval_ready = (
                self._ready is None
                or now - self._last_rebuild >= OVERVIEW_REBUILD_INTERVAL
            )
            refresh_signature = signature
            if refresh_signature is None and safety_due:
                refresh_signature = (
                    self._observed_signature or self._last_signature
                )
            if (
                refresh_signature is not None
                and not self._refreshing
                and interval_ready
                and (self._ready is None or self._dirty or safety_due)
            ):
                self._refreshing = True
                self._last_rebuild = now
                target = lambda: self._refresh(refresh_signature, now)

        if target is not None:
            try:
                self._submit(target)
            except Exception:
                with self._lock:
                    self._refreshing = False
                    self._last_error = "overview refresh could not start"
                    self._dirty = True

        with self._lock:
            base = deepcopy(self._ready or self._seed)
            if self._ready is None:
                state = "computing"
            elif self._refreshing or self._dirty or self._last_error:
                state = "stale"
            else:
                state = "ready"
            error = self._last_error
        base["summary_state"] = state
        if error and error not in base["data_warnings"]:
            base["data_warnings"].append(error)
        return base

    def _refresh(self, signature, started_at) -> None:
        try:
            projection = self._repository.overview_projection(
                include_full_text=True
            )
            envelope = self._envelope(projection, self._wall_clock())
        except Exception:
            with self._lock:
                self._refreshing = False
                self._last_error = "overview refresh failed"
                self._dirty = True
            return

        with self._lock:
            changed_during_refresh = (
                self._observed_signature is not None
                and self._observed_signature != signature
            )
            self._ready = envelope
            self._seed = envelope
            self._last_signature = signature
            self._last_rebuild = started_at
            self._last_error = None
            self._dirty = changed_during_refresh
            self._refreshing = False

    @staticmethod
    def _unknown_projection() -> dict:
        return {
            "aggregate": {
                "papers": None,
                "full_text": None,
                "classified": None,
                "pending": None,
                "labels": dict.fromkeys(OVERVIEW_LABELS),
                "download_unresolved": None,
            },
            "journals": [],
            "data_warnings": ["overview seed failed"],
        }

    @staticmethod
    def _envelope(projection: dict, generated_at: str) -> dict:
        return {
            "schema_version": OVERVIEW_SCHEMA_VERSION,
            "generated_at": generated_at,
            "summary_state": "ready",
            "aggregate": deepcopy(projection["aggregate"]),
            "journals": deepcopy(projection["journals"]),
            "activity": [],
            "data_warnings": list(projection.get("data_warnings", [])),
        }


def _empty_quota_snapshot() -> dict:
    return {
        "account": "primary",
        "display_name": "Claude1",
        "state": "unavailable",
        "last_attempt_at": None,
        "last_success_at": None,
        "windows": {},
        "error": QUOTA_ERROR,
    }


def _primary_quota_usage() -> dict:
    return fetch_claude_subscription_usage(Account("primary", {}))


class PrimaryQuotaCache:
    """Refresh primary subscription quota off-thread and retain last-good data."""

    def __init__(
        self,
        fetcher: Callable[[], dict] = _primary_quota_usage,
        *,
        clock=time.monotonic,
        wall_clock=lambda: datetime.now(timezone.utc).isoformat(),
        submit=None,
    ) -> None:
        self._fetcher = fetcher
        self._clock = clock
        self._wall_clock = wall_clock
        self._submit = submit or self._start_daemon
        self._lock = threading.Lock()
        self._refreshing = False
        self._last_attempt = float("-inf")
        self._last_attempt_at = None
        self._last_success_at = None
        self._last_good = None
        self._last_error = None

    @staticmethod
    def _start_daemon(target) -> None:
        threading.Thread(target=target, daemon=True).start()

    @staticmethod
    def _project_windows(payload: object) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("quota payload must be an object")
        projected = {}
        for name in QUOTA_WINDOWS:
            window = payload.get(name)
            if not isinstance(window, dict):
                raise ValueError(f"missing quota window: {name}")
            utilization = window.get("utilization")
            resets_at = window.get("resets_at")
            if (
                not isinstance(utilization, (int, float))
                or isinstance(utilization, bool)
                or not 0 <= float(utilization) <= 100
                or not isinstance(resets_at, str)
            ):
                raise ValueError(f"invalid quota window: {name}")
            reset = datetime.fromisoformat(resets_at)
            if reset.tzinfo is None or reset.utcoffset() is None:
                raise ValueError(f"invalid quota reset: {name}")
            used = float(utilization)
            projected[name] = {
                "used_percent": used,
                "remaining_percent": max(0.0, 100.0 - used),
                "resets_at": resets_at,
            }
        return projected

    def snapshot(self) -> dict:
        now = self._clock()
        target = None
        with self._lock:
            if (
                not self._refreshing
                and now - self._last_attempt >= QUOTA_REFRESH_INTERVAL
            ):
                self._refreshing = True
                self._last_attempt = now
                self._last_attempt_at = self._wall_clock()
                target = self._refresh

        if target is not None:
            try:
                self._submit(target)
            except Exception:
                with self._lock:
                    self._refreshing = False
                    self._last_error = QUOTA_ERROR

        with self._lock:
            has_good = self._last_good is not None
            if self._refreshing:
                state = "stale" if has_good else "loading"
            elif self._last_error is not None:
                state = "stale" if has_good else "unavailable"
            elif has_good:
                state = "ready"
            else:
                state = "unavailable"
            return {
                "account": "primary",
                "display_name": "Claude1",
                "state": state,
                "last_attempt_at": self._last_attempt_at,
                "last_success_at": self._last_success_at,
                "windows": deepcopy(self._last_good or {}),
                "error": self._last_error,
            }

    def _refresh(self) -> None:
        try:
            windows = self._project_windows(self._fetcher())
        except Exception:
            with self._lock:
                self._refreshing = False
                self._last_error = QUOTA_ERROR
            return
        completed_at = self._wall_clock()
        with self._lock:
            self._last_good = windows
            self._last_success_at = completed_at
            self._last_error = None
            self._refreshing = False


def _load_activity_file(path: Path) -> tuple[dict, str | None]:
    warning = f"{path.name}: activity status is unreadable"
    no_follow = getattr(os, "O_NOFOLLOW", None)
    if no_follow is None:
        return {}, warning
    directory_fd = None
    file_fd = None
    try:
        directory_fd = os.open(
            path.parent,
            os.O_RDONLY
            | no_follow
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_DIRECTORY", 0),
        )
        if not stat.S_ISDIR(os.fstat(directory_fd).st_mode):
            return {}, warning
        file_fd = os.open(
            path.name,
            os.O_RDONLY
            | no_follow
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0),
            dir_fd=directory_fd,
        )
        if not stat.S_ISREG(os.fstat(file_fd).st_mode):
            return {}, warning
        with os.fdopen(file_fd, "r", encoding="utf-8") as handle:
            file_fd = None
            payload = json.load(handle)
    except FileNotFoundError:
        return {}, None
    except (OSError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
        return {}, warning
    finally:
        if file_fd is not None:
            try:
                os.close(file_fd)
            except OSError:
                pass
        if directory_fd is not None:
            try:
                os.close(directory_fd)
            except OSError:
                pass
    if not isinstance(payload, dict):
        return {}, f"{path.name}: activity status is not an object"
    return payload, None


def _activity_datetime(value) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _reported_at(path: Path, payload: dict) -> str | None:
    value = payload.get("updated_at")
    if _activity_datetime(value) is not None:
        return value.strip()
    try:
        return datetime.fromtimestamp(
            path.lstat().st_mtime,
            timezone.utc,
        ).isoformat()
    except OSError:
        return None


def _activity_sort_key(item: dict) -> float:
    parsed = _activity_datetime(item.get("reported_at"))
    return parsed.timestamp() if parsed is not None else float("-inf")


def _activity_token(value, *, maximum: int = 80) -> str | None:
    if not isinstance(value, str):
        return None
    token = value.strip()
    if not 0 < len(token) <= maximum:
        return None
    if not all(character.isalnum() or character in "._:-" for character in token):
        return None
    return token


def _activity_integer(
    value,
    *,
    minimum: int = 0,
    maximum: int = ACTIVITY_MAX_SAFE_INTEGER,
) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if minimum <= value <= maximum else None


def _activity_number(value) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if 0 <= value <= ACTIVITY_MAX_SAFE_INTEGER else None


def _activity_usage(payload: object) -> dict:
    if not isinstance(payload, dict):
        return {}
    projected = {}
    token_usage = payload.get("usage")
    if isinstance(token_usage, dict):
        clean_tokens = {
            field: clean
            for field in TOKEN_USAGE_FIELDS
            if (clean := _activity_integer(token_usage.get(field))) is not None
        }
        if clean_tokens:
            projected["usage"] = clean_tokens

    models = payload.get("modelUsage")
    if isinstance(models, dict):
        clean_models = {}
        for name, values in models.items():
            clean_name = _activity_token(name)
            if clean_name is None or not isinstance(values, dict):
                continue
            clean_values = {}
            for field in MODEL_USAGE_FIELDS:
                value = values.get(field)
                clean = (
                    _activity_number(value)
                    if field == "costUSD"
                    else _activity_integer(value)
                )
                if clean is not None:
                    clean_values[field] = clean
            if clean_values:
                clean_models[clean_name] = clean_values
        if clean_models:
            projected["modelUsage"] = clean_models

    total_cost = _activity_number(payload.get("total_cost_usd"))
    if total_cost is not None:
        projected["total_cost_usd"] = total_cost
    return projected


def _activity_accounts(payload: object) -> dict:
    projected = _project_accounts(payload)
    clean_accounts = {}
    for name, account in projected.get("accounts", {}).items():
        clean_name = _activity_token(name)
        if clean_name is None or not isinstance(account, dict):
            continue
        clean_account = {}
        for field in ("state", "status"):
            clean = _activity_token(account.get(field))
            if clean is not None:
                clean_account[field] = clean
        if "blocked_until" in account:
            blocked_until = account.get("blocked_until")
            if blocked_until is None:
                clean_account["blocked_until"] = None
            elif _activity_datetime(blocked_until) is not None:
                clean_account["blocked_until"] = blocked_until.strip()
        for field in (
            "attempts",
            "calls",
            "success",
            "quota",
            "transient",
            "auth",
            "permanent",
            "input_tokens",
            "output_tokens",
        ):
            clean = _activity_integer(account.get(field))
            if clean is not None:
                clean_account[field] = clean
        usage = _activity_usage(account.get("usage"))
        if usage:
            clean_account["usage"] = usage
        clean_accounts[clean_name] = clean_account

    current = _activity_token(projected.get("current_account"))
    last = _activity_token(projected.get("last_account"))
    return {
        "current_account": current,
        "last_account": last,
        "accounts": clean_accounts,
    }


def _activity_candidate(
    *,
    journal: str,
    stage: str,
    path: Path,
    raw: dict,
    projected: dict,
    done_field: str,
    total_field: str,
    running: bool = False,
    account: str | None = None,
    accounts: dict | None = None,
) -> dict:
    total = _activity_integer(projected.get(total_field))
    done = _activity_integer(projected.get(done_field))
    if done is not None and total is not None and done > total:
        done = None
    return {
        "journal": journal,
        "stage": stage,
        "state": "running" if running else "last_reported",
        "reported_state": (
            _activity_token(projected.get("state"))
            or _activity_token(projected.get("reason"))
        ),
        "done": done,
        "total": total,
        "year": _activity_integer(
            projected.get("year"), minimum=1900, maximum=2100
        ),
        "month": _activity_integer(
            projected.get("month"), minimum=1, maximum=12
        ),
        "account": account,
        "accounts": accounts or {},
        "reported_at": _reported_at(path, raw),
    }


def build_activity(
    root: str | Path = ".",
    journals: tuple[str, ...] = (),
    *,
    pid_checker: Callable[[int], bool] = _pid_alive,
) -> tuple[list[dict], list[str]]:
    status_root = Path(root) / "status"
    valid_journals = tuple(
        dict.fromkeys(
            journal
            for journal in journals
            if isinstance(journal, str)
            and JOURNAL_KEY.fullmatch(journal) is not None
        )
    )
    candidates: dict[str, list[dict]] = {
        journal: [] for journal in valid_journals
    }
    warnings = []

    for journal in valid_journals:
        path = status_root / f"{journal}_full_v2_download.json"
        raw, warning = _load_activity_file(path)
        if warning:
            warnings.append(warning)
        download = _project_fields(raw, DOWNLOAD_STATUS_FIELDS)
        if any(
            field in download
            for field in (
                "state",
                "reason",
                "done",
                "total",
                "year",
                "month",
                "updated_at",
            )
        ):
            candidates[journal].append(
                _activity_candidate(
                    journal=journal,
                    stage="download",
                    path=path,
                    raw=raw,
                    projected=download,
                    done_field="done",
                    total_field="total",
                )
            )

    if "ms" in candidates:
        classification_path = status_root / "ms_full_v2_classification.json"
        orchestrator_path = status_root / "ms_full_v2_orchestrator.json"
        accounts_path = status_root / "ms_full_v2_accounts.json"
        classification_raw, classification_warning = _load_activity_file(
            classification_path
        )
        orchestrator_raw, orchestrator_warning = _load_activity_file(
            orchestrator_path
        )
        accounts_raw, accounts_warning = _load_activity_file(accounts_path)
        warnings.extend(
            warning
            for warning in (
                classification_warning,
                orchestrator_warning,
                accounts_warning,
            )
            if warning
        )
        classification = _project_fields(
            classification_raw,
            CLASSIFICATION_STATUS_FIELDS,
        )
        orchestrator = _project_fields(
            orchestrator_raw,
            ORCHESTRATOR_STATUS_FIELDS,
        )
        account_projection = _activity_accounts(accounts_raw)
        account = (
            account_projection["current_account"]
            or account_projection["last_account"]
        )
        raw_pid = orchestrator.get("pipeline_pid")
        pid = _activity_integer(raw_pid, minimum=1)
        orchestrator_running = (
            _activity_token(orchestrator.get("state")) == "running"
        )
        alive = (
            bool(pid_checker(pid))
            if orchestrator_running and pid is not None
            else False
        )
        for candidate in candidates["ms"]:
            candidate["state"] = "running" if alive else "last_reported"
            candidate["account"] = account
            candidate["accounts"] = account_projection["accounts"]

        if any(
            field in classification
            for field in (
                "state",
                "completed_month",
                "total_month",
                "year",
                "month",
                "updated_at",
            )
        ):
            candidates["ms"].append(
                _activity_candidate(
                    journal="ms",
                    stage="classification",
                    path=classification_path,
                    raw=classification_raw,
                    projected=classification,
                    done_field="completed_month",
                    total_field="total_month",
                    running=alive,
                    account=account,
                    accounts=account_projection["accounts"],
                )
            )

    activity = []
    for journal in valid_journals:
        journal_candidates = candidates[journal]
        if not journal_candidates:
            continue
        activity.append(
            max(
                journal_candidates,
                key=lambda item: (
                    _activity_sort_key(item),
                    ACTIVITY_STAGE_PRIORITY[item["stage"]],
                ),
            )
        )
    activity.sort(key=lambda item: item["journal"])
    activity.sort(key=_activity_sort_key, reverse=True)
    return activity, warnings


def build_overview_payload(
    cache: OverviewSummaryCache,
    root: str | Path,
    *,
    quota_cache: PrimaryQuotaCache | None = None,
) -> dict:
    payload = deepcopy(cache.snapshot())
    journals = tuple(
        row["key"]
        for row in payload.get("journals", [])
        if isinstance(row, dict) and isinstance(row.get("key"), str)
    )
    activity, warnings = build_activity(root, journals)
    payload["activity"] = activity
    payload["activity_state"] = "unavailable" if warnings else "ready"
    payload["quota"] = deepcopy(
        quota_cache.snapshot() if quota_cache is not None else _empty_quota_snapshot()
    )
    cached_warnings = payload.get("data_warnings", [])
    if not isinstance(cached_warnings, list):
        cached_warnings = []
    payload["data_warnings"] = list(
        dict.fromkeys(
            warning
            for warning in [*cached_warnings, *warnings]
            if isinstance(warning, str)
        )
    )
    return payload


def build_snapshot(
    root: str | Path = ".",
    *,
    pid_checker: Callable[[int], bool] = _pid_alive,
    _result_cache: ResultSummaryCache | None = None,
) -> dict:
    project = Path(root)
    status = project / "status"
    orchestrator_default = {"state": "unknown"}
    orchestrator = {
        **orchestrator_default,
        **_project_fields(
            _load_json(
                status / "ms_full_v2_orchestrator.json",
                orchestrator_default,
            ),
            ORCHESTRATOR_STATUS_FIELDS,
        ),
    }
    download_default = {"state": "unknown", "done": 0, "total": 0}
    download = {
        **download_default,
        **_project_fields(
            _load_json(
                status / "ms_full_v2_download.json",
                download_default,
            ),
            DOWNLOAD_STATUS_FIELDS,
        ),
    }
    classification_status = _project_fields(
        _load_json(
            status / "ms_full_v2_classification.json", {"state": "unknown"}
        ),
        CLASSIFICATION_STATUS_FIELDS,
    )
    account_default = {
        "state": "unknown",
        "current_account": None,
        "last_account": None,
        "accounts": {},
        "recent_events": [],
    }
    accounts = _project_accounts(
        _load_json(status / "ms_full_v2_accounts.json", account_default)
    )
    failure_payload = _load_json(
        status / "ms_full_v2_download_failures.json", {"failed": []}
    )
    failures = _project_failures(failure_payload.get("failed", []))

    raw_pipeline_pid = orchestrator.get("pipeline_pid")
    pipeline_pid = (
        raw_pipeline_pid
        if isinstance(raw_pipeline_pid, int)
        and not isinstance(raw_pipeline_pid, bool)
        else None
    )
    alive = (
        bool(pid_checker(pipeline_pid))
        if isinstance(pipeline_pid, int) and pipeline_pid > 0
        else False
    )
    reported_state = str(orchestrator.get("state") or "unknown")
    effective_state = (
        "stale" if reported_state == "running" and not alive else reported_state
    )
    run = {
        "state": effective_state,
        "reported_state": reported_state,
        "pipeline_pid": pipeline_pid,
        "pipeline_alive": alive,
        "is_running": reported_state == "running" and alive,
        "run_id": orchestrator.get("run_id"),
        "updated_at": orchestrator.get("updated_at"),
    }

    counts = Counter()
    total_classified = 0
    result_files = 0
    metadata_total = 0
    contaminated = 0
    result_cache = _result_cache or ResultSummaryCache()
    result_dir = project / "results_v2" / CLASSIFIER_VERSION / "ms"
    for path in sorted(result_dir.glob("*.json")):
        summary = result_cache.summarize(path)
        if not summary["valid"]:
            continue
        result_files += 1
        total_classified += summary["total_classified"]
        metadata_total += summary["metadata_total"]
        contaminated += summary["contaminated_count"]
        counts.update(summary["counts"])

    classification = dict(classification_status)
    classification.update(
        {
            "counts": {label: counts.get(label, 0) for label in LABELS},
            "total_classified": total_classified,
            "result_files": result_files,
            "target_total": (
                download.get("total")
                if isinstance(download.get("total"), int) and download.get("total")
                else metadata_total
            ),
            "contaminated_count": contaminated,
        }
    )

    warnings = []
    if contaminated:
        noun = "record contains" if contaminated == 1 else "records contain"
        warnings.append(
            {
                "code": "session_limit_contamination",
                "count": contaminated,
                "message": (
                    f"{contaminated} classified {noun} a session-limit "
                    "transport error."
                ),
            }
        )

    return {
        "server_time": datetime.now(timezone.utc).isoformat(),
        "run": run,
        "download": download,
        "classification": classification,
        "accounts": accounts,
        "failures": failures,
        "warnings": warnings,
    }


def _query(raw_query: str, allowed: set[str]) -> dict[str, list[str]]:
    query = parse_qs(raw_query, keep_blank_values=True)
    unknown = sorted(set(query) - allowed)
    if unknown:
        raise ValueError(f"unknown parameter: {unknown[0]}")
    for key, values in query.items():
        if len(values) > 1:
            raise ValueError(f"duplicate parameter: {key}")
    return query


def _one(query: dict[str, list[str]], key: str) -> str | None:
    values = query.get(key, [])
    if len(values) > 1:
        raise ValueError(f"duplicate parameter: {key}")
    return values[0] if values else None


def _required(query: dict[str, list[str]], key: str) -> str:
    value = _one(query, key)
    if value is None or not value.strip():
        raise ValueError(f"{key} is required")
    return value


def _period(
    query: dict[str, list[str]], *, required: bool
) -> tuple[int | None, int | None]:
    year_raw = _one(query, "year")
    month_raw = _one(query, "month")
    if (year_raw is None) != (month_raw is None):
        raise ValueError("year and month must be supplied together")
    if year_raw is None:
        if required:
            raise ValueError("year and month are required")
        return None, None
    if not year_raw.strip() or not month_raw or not month_raw.strip():
        raise ValueError("year and month must not be empty")
    try:
        year, month = int(year_raw), int(month_raw)
    except ValueError as error:
        raise ValueError("year and month must be integers") from error
    if not 1900 <= year <= 2100 or not 1 <= month <= 12:
        raise ValueError("year or month is outside the supported range")
    return year, month


def _journal(
    query: dict[str, list[str]], repository: CatalogRepository
) -> str:
    journal = _required(query, "journal")
    if not repository.has_journal(journal):
        raise ValueError("unknown journal")
    return journal


def _content_disposition(filename: str) -> str:
    clean = "".join(
        character
        for character in Path(filename).name
        if character not in "\r\n" and 32 <= ord(character) != 127
    ) or "paper.pdf"
    fallback = clean.encode("ascii", "ignore").decode("ascii") or "paper.pdf"
    fallback = fallback.replace("\\", "_").replace('"', "'")
    encoded = quote(clean, safe="")
    return f'inline; filename="{fallback}"; filename*=UTF-8\'\'{encoded}'


def _stream_pdf_body(writer, handle) -> bool:
    """Write one PDF in fixed chunks; disconnects are expected and quiet."""
    try:
        while chunk := handle.read(65_536):
            writer.write(chunk)
    except (BrokenPipeError, ConnectionResetError):
        return False
    return True


def create_server(
    *,
    root: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8765,
    quota_cache: PrimaryQuotaCache | None = None,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("monitor host must be exactly 127.0.0.1")
    project = Path(root).resolve()
    repository = CatalogRepository(project)
    result_cache = ResultSummaryCache()
    overview_cache = OverviewSummaryCache(repository)
    active_quota_cache = quota_cache or PrimaryQuotaCache()

    class Handler(BaseHTTPRequestHandler):
        def _send_headers(
            self,
            status: int,
            headers: tuple[tuple[str, str], ...],
        ) -> bool:
            try:
                self.send_response(status)
                for key, value in headers:
                    self.send_header(key, value)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                return False
            return True

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            if not self._send_headers(
                status,
                (
                    ("Content-Type", content_type),
                    ("Content-Length", str(len(body))),
                    ("Cache-Control", "no-store"),
                ),
            ):
                return
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _send_pdf(self, path: Path, journal: str, record_id: str) -> None:
            handle = repository.open_validated_pdf(journal, path)
            if handle is None:
                self._send_json(404, {"error": "PDF not found"})
                return
            with handle:
                try:
                    size = os.fstat(handle.fileno()).st_size
                except OSError:
                    self._send_json(404, {"error": "PDF not found"})
                    return
                if not self._send_headers(
                    200,
                    (
                        ("Content-Type", "application/pdf"),
                        (
                            "Content-Disposition",
                            _content_disposition(f"paper-{record_id}.pdf"),
                        ),
                        ("Content-Length", str(size)),
                        ("Cache-Control", "no-store"),
                    ),
                ):
                    return
                try:
                    _stream_pdf_body(self.wfile, handle)
                except OSError:
                    return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            try:
                if path == "/":
                    self._send(
                        200,
                        render_page("overview").encode("utf-8"),
                        "text/html; charset=utf-8",
                    )
                    return
                if path == "/papers":
                    self._send(
                        200,
                        render_page("papers").encode("utf-8"),
                        "text/html; charset=utf-8",
                    )
                    return
                if path == "/downloads":
                    self._send(
                        200,
                        render_page("downloads").encode("utf-8"),
                        "text/html; charset=utf-8",
                    )
                    return
                if path == "/api/status":
                    _query(parsed.query, set())
                    self._send_json(
                        200,
                        build_snapshot(project, _result_cache=result_cache),
                    )
                    return
                if path == "/api/overview":
                    _query(parsed.query, set())
                    self._send_json(
                        200,
                        build_overview_payload(
                            self.server.overview_summary_cache,
                            project,
                            quota_cache=self.server.primary_quota_cache,
                        ),
                    )
                    return
                if path == "/api/catalog":
                    _query(parsed.query, set())
                    self._send_json(200, repository.catalog())
                    return
                if path == "/api/papers":
                    query = _query(parsed.query, {"journal", "year", "month"})
                    journal = _journal(query, repository)
                    year, month = _period(query, required=True)
                    self._send_json(
                        200, repository.paper_rows(journal, year, month)
                    )
                    return
                if path == "/api/paper":
                    query = _query(
                        parsed.query, {"journal", "year", "month", "id"}
                    )
                    journal = _journal(query, repository)
                    year, month = _period(query, required=True)
                    record_id = _required(query, "id")
                    detail = repository.paper_detail(
                        journal, year, month, record_id
                    )
                    if detail is None:
                        self._send_json(404, {"error": "paper not found"})
                    else:
                        self._send_json(200, detail)
                    return
                if path == "/api/downloads":
                    query = _query(
                        parsed.query,
                        {"journal", "year", "month", "state"},
                    )
                    journal = _journal(query, repository)
                    year, month = _period(query, required=False)
                    state = _one(query, "state")
                    if state is not None and not state.strip():
                        raise ValueError("state must not be empty")
                    self._send_json(
                        200,
                        repository.download_rows(journal, year, month, state),
                    )
                    return
                if path == "/pdf":
                    query = _query(
                        parsed.query, {"journal", "year", "month", "id"}
                    )
                    journal = _journal(query, repository)
                    year, month = _period(query, required=True)
                    record_id = _required(query, "id")
                    resolved = repository.resolve_pdf(
                        journal, year, month, record_id
                    )
                    if resolved is None:
                        self._send_json(404, {"error": "PDF not found"})
                    else:
                        self._send_pdf(resolved, journal, record_id)
                    return
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
                return
            self._send(404, b"Not found\n", "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            self._send_headers(
                405,
                (
                    ("Allow", "GET"),
                    ("Cache-Control", "no-store"),
                    ("Content-Length", "0"),
                ),
            )

        do_PUT = do_POST
        do_PATCH = do_POST
        do_DELETE = do_POST
        do_OPTIONS = do_POST

        def log_message(self, _format: str, *_args) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.catalog_repository = repository
    server.result_summary_cache = result_cache
    server.overview_summary_cache = overview_cache
    server.primary_quota_cache = active_quota_cache
    return server


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--host",
        choices=("127.0.0.1",),
        default="127.0.0.1",
    )
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main() -> int:
    args = _parser().parse_args()
    server = create_server(root=args.root, host=args.host, port=args.port)
    print(f"Stylized Paper monitor: {args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
