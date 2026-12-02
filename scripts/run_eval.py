"""Run the 15 demo requests through the flow and write docs/eval_report.md.

Usage:
    python scripts/run_eval.py --fake     offline, deterministic FakeLLM
    python scripts/run_eval.py            real Gemini API (needs GEMINI_API_KEY)
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from briefpilot.config import BASE_DIR, DEMO_REFERENCE_DATE, Settings  # noqa: E402
from briefpilot.data import load_demo_requests  # noqa: E402
from briefpilot.evaluation import render_report, run_evaluation  # noqa: E402
from briefpilot.knowledge.local import LocalKnowledge  # noqa: E402
from briefpilot.llm.fake import FakeLLM  # noqa: E402
from briefpilot.outbox.file import FileOutbox  # noqa: E402
from briefpilot.service import Pipeline, build_llm  # noqa: E402
from briefpilot.store.local import LocalStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate BriefPilot on the demo requests.")
    parser.add_argument("--fake", action="store_true", help="use the offline FakeLLM instead of Gemini")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "docs" / "eval_report.md")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if not args.fake and not settings.use_gemini:
        print("GEMINI_API_KEY is not set. Add it to .env, or run with --fake.", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="briefpilot-eval-") as workdir:
        # The evaluation always works on local files in a scratch folder, so it
        # never touches Airtable, Gmail or the requests already processed.
        settings = dataclasses.replace(
            settings, runtime_dir=Path(workdir) / "runtime", outbox_dir=Path(workdir) / "outbox",
            today=settings.today or DEMO_REFERENCE_DATE,
        )
        llm = FakeLLM() if args.fake else build_llm(settings)
        pipeline = Pipeline(
            settings,
            LocalStore(settings.runtime_path, settings.venues_path),
            FileOutbox(settings.outbox_path, settings.sender),
            llm,
            LocalKnowledge(settings.knowledge_dir),
        )
        mode = "FakeLLM (offline, rule based)" if args.fake else "Gemini API"
        throttle = 0.0 if args.fake else settings.eval_throttle_seconds
        if throttle:
            print(f"Throttling: {throttle:.0f}s between requests to respect free tier limits.")
        result = run_evaluation(pipeline, load_demo_requests(settings.requests_path), mode, throttle, progress=print)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(result), encoding="utf-8")
    good, total = result.status_accuracy
    print(f"Status accuracy: {good}/{total}. Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
