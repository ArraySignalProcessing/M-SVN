"""Check packaged file identities without importing numerical dependencies."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest["artifact_sha256"].items():
        path = root / name
        if not path.is_file():
            failures.append("Missing: " + name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append("Changed: " + name)
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Package hashes verified: {len(manifest['artifact_sha256'])} files")
    print("This checks packaging only; it does not rerun or validate estimators.")


if __name__ == "__main__":
    main()
