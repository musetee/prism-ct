#!/usr/bin/env python3
"""Download the FORBILD head phantom definition and verify its SHA-256.

The file is not part of this repository because no redistribution licence is stated at its sources. It comes
from a fixed commit of the RTK Consortium copy, which translates some German keywords of the original
FORBILD file by G. Lauritsch and H. Bruder (https://www.dkfz.de/en/x-ray-imaging-and-computed-tomography/head-phantom).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/RTKConsortium/Forbild/8f42a30072939e87b76f57831b15ce65a5d0be6f/HeadPhantom.pha"
SHA256 = "9ab48f726db9a9a8aaf128e86f0e11724bf0a942b974271c6ca87668c425822d"
TARGET = Path(__file__).resolve().parents[1] / "configs" / "phantoms" / "forbild" / "HeadPhantom.pha"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str, attempts: int = 5) -> bytes:
    """Fetch the file; wait 2, 4, 8 and 16 s after a network or server error."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https URL
                return response.read()
        except OSError as error:  # includes HTTPError and URLError
            if attempt == attempts:
                raise SystemExit(f"[forbild] download failed: {error}. Try again later or use --from-file.") from error
            print(f"[forbild] attempt {attempt} failed: {error}", file=sys.stderr)
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--from-file", type=Path, help="use a local copy instead of downloading")
    args = ap.parse_args()
    if TARGET.is_file() and digest(TARGET.read_bytes()) == SHA256:
        print(f"[forbild] {TARGET.name} is present and verified.")
        return 0
    data = args.from_file.read_bytes() if args.from_file else download(URL)
    if digest(data) != SHA256:
        print(f"[forbild] SHA-256 mismatch: got {digest(data)}, expected {SHA256}. Nothing was written.", file=sys.stderr)
        return 1
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)
    print(f"[forbild] wrote {TARGET} ({len(data)} bytes, SHA-256 verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
