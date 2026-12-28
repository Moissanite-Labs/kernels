"""Generate one greedy reply from a local SphereMap v4 checkpoint."""

import argparse
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=ROOT, help="Full local v4 LUT4 snapshot"
    )
    parser.add_argument("--mode", choices=("turbo", "suffix-pld"), default="turbo")
    parser.add_argument("--prompt", required=True, help="One user message")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Stop at EOS or this many tokens",
    )
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Compare both token streams and final cache contents",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1 or not args.prompt.strip():
        parser.error("Supply a non-empty prompt and a positive token budget")
    sys.path.insert(0, str(ROOT))
    from v4_turbo.decode import run

    text, report = run(
        args.model_dir, args.prompt, args.max_new_tokens, args.mode, args.verify_parity
    )
    for name, row in report["runs"].items():
        print(
            f"{name} {row['tokens']} tokens, {row['tok_s']:.3f} tok/s, "
            f"{row['blocks']} proposed blocks",
            file=sys.stderr,
        )
    if args.verify_parity:
        print(
            f"Parity PASS, {report['matched_tokens']} matching IDs, identical cache",
            file=sys.stderr,
        )
    print(text)
    gc.collect()


if __name__ == "__main__":
    main()
