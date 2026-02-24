from __future__ import annotations

import argparse
import json
from pathlib import Path

from processmap_agent.application.pipeline import analyze
from processmap_agent.domain.models import ProcessInput


def main() -> None:
    p = argparse.ArgumentParser(description="ProcessMap Agent CLI")
    p.add_argument("--text", help="Process text (RU). If omitted, read from stdin.", default=None)
    p.add_argument("--infile", help="Read process text from file", default=None)
    p.add_argument("--out", help="Write result JSON to file", default=None)
    args = p.parse_args()

    if args.infile:
        text = Path(args.infile).read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    else:
        import sys

        text = sys.stdin.read()

    res = analyze(ProcessInput(process_text=text, desired_formats=["mermaid", "bpmn_io"]))
    payload = res.model_dump(mode="json")

    if args.out:
        Path(args.out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
