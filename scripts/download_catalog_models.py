#!/usr/bin/env python3
"""
Cross-platform model weight fetcher & catalog inspector for Neural System Voice.

Reads catalog/models.json and either lists models by tier/platform or prints/downloads
direct weight artifacts into a local gitignored models directory (never committed to git).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = REPO_ROOT / "catalog" / "models.json"
DEFAULT_DEST = REPO_ROOT / "models"

# Direct downloadable artifact URLs for common ready-to-run CPU models
DIRECT_ARTIFACTS: dict[str, list[tuple[str, str]]] = {
    "kokoro-82m-onnx-int8": [
        (
            "kokoro-v1.0.int8.onnx",
            "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
        ),
        (
            "voices-v1.0.bin",
            "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        ),
    ],
    "kokoro-82m-onnx": [
        (
            "kokoro-v1.0.onnx",
            "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
        ),
        (
            "voices-v1.0.bin",
            "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        ),
    ],
    "piper-vits-en-medium": [
        (
            "en_US-lessac-medium.onnx",
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        ),
        (
            "en_US-lessac-medium.onnx.json",
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
        ),
    ],
}


def load_catalog(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Catalog not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def download_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    print(f"Downloading {url}\n  -> {dest_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "neural-system-voice/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = (downloaded / total) * 100
                print(f"\r  {downloaded / 1_048_576:.1f} / {total / 1_048_576:.1f} MB ({pct:.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest_path)


def cmd_list(catalog: dict[str, Any], tier: str | None, os_filter: str | None) -> int:
    models = catalog.get("models", [])
    print(f"{'ID':<26} {'TIER':<15} {'DISK MB':>7} {'RAM MB':>7} {'CPU RTF':>8} {'LICENSE'}")
    print("-" * 86)
    for m in models:
        if tier and m.get("tier") != tier:
            continue
        if os_filter and os_filter not in m.get("platforms", []):
            continue
        print(
            f"{m['id']:<26} {m['tier']:<15} {m['disk_mb']:>7} {m['ram_mb']:>7} "
            f"{m['cpu_rtf_est']:>8.2f} {m['license']}"
        )
    return 0


def cmd_download(catalog: dict[str, Any], model_id: str, dest_dir: Path, dry_run: bool) -> int:
    by_id = {m["id"]: m for m in catalog.get("models", [])}
    if model_id not in by_id:
        print(f"Error: model '{model_id}' not found in catalog. Use --list to inspect IDs.", file=sys.stderr)
        return 1

    model = by_id[model_id]
    target_dir = dest_dir / model_id
    artifacts = DIRECT_ARTIFACTS.get(model_id)

    if not artifacts:
        print(f"Model '{model_id}' ({model['name']}) uses repository download sources:")
        for key, url in model.get("download_sources", {}).items():
            print(f"  - {key}: {url}")
        print(f"Download or clone weights into: {target_dir}")
        return 0

    for filename, url in artifacts:
        dest_file = target_dir / filename
        if dry_run:
            print(f"[dry-run] {url} -> {dest_file}")
            continue
        if dest_file.exists() and dest_file.stat().st_size > 0:
            print(f"Already exists: {dest_file}")
            continue
        download_file(url, dest_file)

    print(f"Ready: {target_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List or download Neural System Voice catalog models")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--list", action="store_true", help="List available models from catalog/models.json")
    parser.add_argument("--tier", choices=["ultra-fast-cpu", "balanced", "studio"])
    parser.add_argument("--platform", choices=["macos", "windows", "android", "ipados"])
    parser.add_argument("--model", help="Model ID to download")
    parser.add_argument("--dry-run", action="store_true", help="Print URLs without downloading")

    args = parser.parse_args(argv)
    catalog = load_catalog(args.catalog)

    if args.list or not args.model:
        return cmd_list(catalog, args.tier, args.platform)
    return cmd_download(catalog, args.model, args.dest, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
