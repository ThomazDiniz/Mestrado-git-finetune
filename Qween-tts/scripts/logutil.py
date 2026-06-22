"""Timestamped logging + optional pipeline error file (PIPELINE_ERROR_LOG)."""

from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime, timezone


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def phase(title: str) -> None:
    log(f"{'=' * 8} {title} {'=' * 8}")


def _pipeline_error_log_path() -> str | None:
    p = os.environ.get("PIPELINE_ERROR_LOG", "").strip()
    return p or None


def log_exception_to_pipeline(exc: BaseException, script_id: str) -> None:
    """Log traceback to stderr and append to PIPELINE_ERROR_LOG if set."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    block = f"\n[{ts}] === EXCEPTION script={script_id} ===\n{body}\n"
    sys.stderr.write(block)
    sys.stderr.flush()
    log_path = _pipeline_error_log_path()
    if not log_path:
        return
    try:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(block)
    except OSError as e:
        sys.stderr.write(f"[{ts}] WARN: could not write PIPELINE_ERROR_LOG={log_path!r}: {e}\n")


def main_guard(main_fn, script_id: str) -> int:
    """
    Run main_fn(); uncaught exceptions go to stderr + PIPELINE_ERROR_LOG.
    SystemExit propagates unchanged. Return code: main return, or 0 if None, or 1 on exception.
    """
    try:
        rc = main_fn()
        return 0 if rc is None else int(rc)
    except SystemExit:
        raise
    except BaseException as e:
        log_exception_to_pipeline(e, script_id)
        return 1


def log_script_start(script_id: str) -> None:
    log(f"script_start id={script_id} argv={sys.argv!r}")
    log_path = _pipeline_error_log_path()
    if log_path:
        log(f"PIPELINE_ERROR_LOG={log_path}")
