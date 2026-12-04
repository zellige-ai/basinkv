#!/usr/bin/env python3
"""Apply the Inkling 2 BasinKV wiring patch onto a PolyStrata checkout."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH_FILE = HERE / "polystrata_wiring.patch"
PINNED_COMMIT = "df2c3ff3002cd8af4c914c7fe4ee21379a5210d3"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("polystrata_dir", type=Path, help="Path to local PolyStrata git checkout")
    ap.add_argument("--check-only", action="store_true", help="Verify patch applies cleanly without modifying files")
    ap.add_argument("--force", action="store_true", help="Apply even if HEAD does not match PINNED_COMMIT")
    args = ap.parse_args()

    repo = args.polystrata_dir.resolve()
    poly_dir = repo / "engine" / "src" / "poly"
    if not poly_dir.is_dir():
        print(f"error: {poly_dir} does not exist (expected a PolyStrata checkout)", file=sys.stderr)
        return 2

    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head.returncode == 0:
        cur = head.stdout.strip()
        if cur != PINNED_COMMIT and not args.force:
            print(
                f"error: PolyStrata HEAD is {cur}, expected {PINNED_COMMIT} (pass --force to override)",
                file=sys.stderr,
            )
            return 1

    check_cmd = ["git", "-C", str(repo), "apply", "--check", str(PATCH_FILE)]
    res = subprocess.run(check_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"error: patch check failed:\n{res.stderr}", file=sys.stderr)
        return 1

    if args.check_only:
        print("OK: polystrata_wiring.patch applies cleanly.")
        return 0

    subprocess.run(["git", "-C", str(repo), "apply", str(PATCH_FILE)], check=True)
    print("BasinKV Inkling 2 wiring applied to PolyStrata successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
