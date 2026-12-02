"""Diagnose the Gemini calls with the real API, one step at a time.

Usage:
    python scripts/diagnose_gemini.py

Loads .env and runs four calls on GEMINI_MODEL. For each one it prints the
exception type, the HTTP status code and the complete error message. The API
key is never printed: it is removed from every message before display.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from briefpilot.config import DEMO_REFERENCE_DATE, Settings  # noqa: E402
from briefpilot.data import load_demo_requests  # noqa: E402
from briefpilot.llm import gemini  # noqa: E402
from briefpilot.vocab import ACTIVITIES, REGIONS  # noqa: E402

TINY_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def scrub(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def describe_error(exc: BaseException, secret: str) -> str:
    """Everything the SDK knows about a failed call, without the key."""
    lines = [f"exception type : {type(exc).__module__}.{type(exc).__name__}"]
    lines.append(f"HTTP status    : {getattr(exc, 'code', None)}")
    lines.append(f"API status     : {getattr(exc, 'status', None)}")
    lines.append(f"message        : {getattr(exc, 'message', None) or str(exc)}")
    details = getattr(exc, "details", None)
    if details:
        lines.append("details        : " + json.dumps(details, ensure_ascii=False, indent=2, default=str))
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        lines.append(f"caused by      : {type(cause).__name__}: {cause}")
    return scrub("\n".join(lines), secret)


def run_step(label: str, call: Callable[[], Any], secret: str) -> bool:
    print(f"\n=== {label} ===")
    started = time.monotonic()
    try:
        response = call()
    except Exception as exc:  # diagnostic tool: every failure is reported
        print(f"FAILED after {(time.monotonic() - started) * 1000:.0f} ms")
        print(describe_error(exc, secret))
        return False
    text = (getattr(response, "text", None) or "").strip()
    print(f"OK in {(time.monotonic() - started) * 1000:.0f} ms")
    print(scrub("answer         : " + (text[:600] or "(empty text)"), secret))
    return True


def main() -> int:
    settings = Settings.from_env()
    if not settings.use_gemini:
        print("GEMINI_API_KEY is not set. Add it to .env first.", file=sys.stderr)
        return 2
    secret = settings.gemini_api_key or ""

    from google import genai
    from google.genai import types

    print(f"model   : {settings.gemini_model}")
    print(f"timeout : {settings.llm_timeout_seconds:.0f}s")
    print(f"sdk     : google-genai {genai.__version__}")
    client = genai.Client(
        api_key=secret, http_options=types.HttpOptions(timeout=int(settings.llm_timeout_seconds * 1000))
    )
    model = settings.gemini_model

    first = load_demo_requests(settings.requests_path)[0]
    today = settings.today or DEMO_REFERENCE_DATE
    prompt = gemini.EXTRACT_PROMPT.format(
        today=today.isoformat(), regions=", ".join(REGIONS), activities=", ".join(ACTIVITIES), text=first.text
    )
    app_config = gemini.request_config(gemini.RawBrief)
    no_schema = {key: value for key, value in app_config.items() if key != "response_json_schema"}

    steps: list[tuple[str, Callable[[], Any]]] = [
        ("a. plain call: Reply with OK",
         lambda: client.models.generate_content(model=model, contents="Reply with OK")),
        ("b. tiny structured JSON output",
         lambda: client.models.generate_content(
             model=model, contents='Reply with the word OK in the "answer" field.',
             config={"response_mime_type": "application/json", "response_json_schema": TINY_SCHEMA})),
        ("c. the extraction call of the app, request 1",
         lambda: client.models.generate_content(model=model, contents=prompt, config=app_config)),
        ("d. the same extraction call without the schema",
         lambda: client.models.generate_content(model=model, contents=prompt, config=no_schema)),
    ]
    print("\nSchema sent in step c:")
    print(json.dumps(app_config.get("response_json_schema"), ensure_ascii=False, indent=2))

    results = [(label, run_step(label, call, secret)) for label, call in steps]

    print("\n=== Summary ===")
    for label, ok in results:
        print(f"{'OK    ' if ok else 'FAILED'} {label}")
    failed = [label for label, ok in results if not ok]
    if failed:
        print(f"\nFirst failing step: {failed[0]}")
    return 1 if any(not ok for label, ok in results[:3]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
