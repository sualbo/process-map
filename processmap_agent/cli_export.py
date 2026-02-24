from __future__ import annotations

import argparse
from pathlib import Path

from processmap_agent.application.runner import run_export


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export one process analysis run into artifact files.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="Process text (RU)")
    src.add_argument("--input", help="Path to .txt/.md input file")
    p.add_argument("--process-name", default=None, help="Optional process name")
    p.add_argument("--goal", default=None, help="Optional process goal")
    p.add_argument(
        "--out", default=".data/artifacts", help="Output root dir (default: .data/artifacts)"
    )
    args = p.parse_args(argv)

    text = Path(args.input).read_text(encoding="utf-8") if args.input else args.text or ""

    exported = run_export(
        process_text=text,
        process_name=args.process_name,
        goal=args.goal,
        out_dir=args.out,
    )
    print(f"run_id={exported.run_id}")
    print(f"run_dir={exported.run_dir}")
    for name, path in exported.files.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
