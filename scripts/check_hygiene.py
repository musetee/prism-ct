#!/usr/bin/env python3
"""Look for local paths, credentials, e-mail addresses and medical image files in the tracked files.

    python scripts/check_hygiene.py [--patterns FILE]

``--patterns`` adds regular expressions from a file outside the repository, one per line.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

RULES = {
    "home path": r"/(?:home|Users)/[A-Za-z0-9._-]+/",
    "drive path": r"(?<![A-Za-z])[A-Z]:\\[\w .-]{2,}\\",
    "e-mail address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|edu|de|cn|io)\b",
    "secret": r"sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY",
}
MEDICAL_SUFFIXES = (".dcm", ".ima", ".nii", ".nii.gz", ".mha", ".mhd", ".nrrd", ".h5")


def tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return [root / p for p in out.decode("utf-8").split("\0") if p]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--patterns", type=Path)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    rules = {name: re.compile(p) for name, p in RULES.items()}
    if args.patterns:
        lines = [line.strip() for line in args.patterns.read_text(encoding="utf-8").splitlines()]
        rules |= {f"extra pattern {i}": re.compile(p, re.IGNORECASE) for i, p in enumerate(lines, 1) if p}

    found, scanned = [], 0
    for path in tracked_files(root):
        name = path.relative_to(root).as_posix()
        if name.lower().endswith(MEDICAL_SUFFIXES):
            found.append(f"{name}: medical image file")
        if not path.is_file() or path == Path(__file__).resolve():
            continue
        scanned += 1
        # Latin-1 maps every byte, so text inside binary files is searched too.
        for number, line in enumerate(path.read_bytes().decode("latin-1").splitlines(), 1):
            found += [f"{name}:{number}: {rule}" for rule, pattern in rules.items() if pattern.search(line)]
    print(f"[hygiene] {scanned} tracked files scanned, {len(found)} findings")
    for item in found:
        print(f"  {item}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
