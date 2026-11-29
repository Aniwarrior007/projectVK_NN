"""Скачать оригинал ТОЛЬКО для сверки: python -m scripts.fetch_author_reference.

Требуется сеть и системный curl. Исходник не входит в код пакета и Git;
фиксированный commit и SHA256 берём из docs/author_reference.json.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "docs/author_reference.json").read_text())
    destination = root / "outputs/reference/author_losses.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        downloaded = Path(temporary) / "losses.py"
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--max-time", "60", metadata["url"], "--output", str(downloaded),
        ], check=True)
        digest = hashlib.sha256(downloaded.read_bytes()).hexdigest()
        if digest != metadata["sha256"]:
            raise RuntimeError("SHA256 mismatch: downloaded source does not match the reviewed snapshot")
        downloaded.replace(destination)
    print(f"Авторский loss: {destination}")
    print(f"Commit: {metadata['commit']}; SHA256: {digest}")


if __name__ == "__main__":
    main()
