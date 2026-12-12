"""Verify the shared experiment snapshot with Python's standard library."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (root / "research/run_manifest.json").read_text(encoding="utf-8")
    )
    failures = []
    for name, expected in manifest["sha256"].items():
        file = root / name
        if not file.is_file():
            failures.append(f"Missing: {name}")
        elif hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            failures.append(f"SHA-256 mismatch: {name}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"OK: {len(manifest['sha256'])} files")


if __name__ == "__main__":
    main()
