#!/usr/bin/env python3
"""
Cross-platform model weight fetcher & catalog inspector for Neural System Voice.

Reads catalog/models.json and lists TTS or STT models filtered by tier,
platform, target fleet device memory ceiling, or commercial license safety —
or downloads direct weight artifacts into a local gitignored models directory.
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
    req = urllib.request.Request(url, headers={"User-Agent": "neural-system-voice/2.0"})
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


def cmd_list(
    catalog: dict[str, Any],
    tier: str | None,
    os_filter: str | None,
    *,
    device_id: str | None = None,
    commercial_only: bool = False,
    safe_only: bool = False,
    show_stt: bool = False,
) -> int:
    fleet = catalog.get("hardware_fleet", {})
    device: dict[str, Any] | None = None
    if device_id:
        if device_id not in fleet:
            print(f"Error: unknown device '{device_id}'. Valid devices: {sorted(fleet)}", file=sys.stderr)
            return 1
        device = fleet[device_id]
        print(
            f"Device filter: {device['name']} "
            f"(prefer <= {device.get('prefer_ram_mb', device['safe_ram_mb'])} MB, "
            f"safe: {device['safe_ram_mb']} MB, hard cap: {device['hard_ram_mb']} MB)"
        )

    models = catalog.get("stt_models", []) if show_stt else catalog.get("models", [])
    metric_hdr = "WER %" if show_stt else "CPU RTF"
    fit_hdr = f" {'FIT':<7}" if device is not None else ""
    print(f"{'ID':<32} {'TIER':<15} {'PEAK MB':>8} {metric_hdr:>8}{fit_hdr} {'COMM':<5} {'STATUS':<8} {'LICENSE'}")
    print("-" * (116 if device is not None else 108))
    for m in models:
        if tier and m.get("tier") != tier:
            continue
        if os_filter and os_filter not in m.get("platforms", []):
            continue
        if commercial_only and (not m.get("commercial_safe", True) or m.get("status") == "retired"):
            continue
        peak_mb = float(m.get("peak_ram_mb") or m.get("ram_mb") or 0)
        fit_label = ""
        if device is not None:
            if peak_mb > float(device["hard_ram_mb"]):
                continue
            dev_platform = str(device.get("platform") or "")
            model_platforms = set(m.get("platforms", []))
            shared_runtimes = set(m.get("runtimes", [])) & set(device.get("primary_runtimes", []))
            if not shared_runtimes:
                continue
            if dev_platform and dev_platform not in model_platforms:
                allow_ios_from_ipados = (
                    dev_platform == "ios"
                    and "ipados" in model_platforms
                    and bool(shared_runtimes & {"sherpa-onnx", "onnx-cpu", "xn-ptts", "fluidaudio-coreml", "whisper-cpp-coreml"})
                )
                if not allow_ios_from_ipados:
                    continue
            if (
                m.get("architecture_category") in ("speech-llm", "omni-llm")
                and float(m.get("params_m") or 0) > float(device.get("max_audio_llm_params_m", 65000))
            ):
                continue
            prefer_mb = float(device.get("prefer_ram_mb") or device["safe_ram_mb"])
            safe_mb = float(device["safe_ram_mb"])
            is_borderline = peak_mb > safe_mb or (device_id == "iphone-12" and peak_mb > prefer_mb)
            if not show_stt and device_id in ("galaxy-s25-ultra", "iphone-12") and float(m.get("cpu_rtf_est") or 0) > 1.0:
                is_borderline = True
            if safe_only and is_borderline:
                continue
            fit_label = f" {'BORDER' if is_borderline else 'SMOOTH':<7}"
        metric_val = float(m.get("wer_pct_est") or 0.0) if show_stt else float(m.get("cpu_rtf_est") or 0.0)
        comm = "YES" if m.get("commercial_safe", True) else "NO"
        status = str(m.get("status", "active"))
        print(
            f"{m['id']:<32} {m['tier']:<15} {int(peak_mb):>8} {metric_val:>8.2f}{fit_label} "
            f"{comm:<5} {status:<8} {m['license']}"
        )
    return 0


def cmd_download(catalog: dict[str, Any], model_id: str, dest_dir: Path, dry_run: bool) -> int:
    by_id = {m["id"]: m for m in catalog.get("models", [])}
    by_id.update({m["id"]: m for m in catalog.get("stt_models", [])})
    if model_id not in by_id:
        print(f"Error: model '{model_id}' not found in catalog. Use --list to inspect IDs.", file=sys.stderr)
        return 1

    model = by_id[model_id]
    if model.get("status") == "retired":
        print(f"WARNING: Model '{model_id}' is marked RETIRED/UNMAINTAINED: {model.get('license_caveats', '')}", file=sys.stderr)
    if not model.get("commercial_safe", True):
        print(f"LICENSE NOTICE: '{model_id}' has commercial restrictions: {model.get('license', '')}", file=sys.stderr)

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
    parser = argparse.ArgumentParser(description="List or download Neural System Voice TTS/STT catalog models")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--list", action="store_true", help="List available models from catalog/models.json")
    parser.add_argument("--stt", action="store_true", help="List curated STT / ASR models instead of TTS models")
    parser.add_argument("--tier", choices=["ultra-fast-cpu", "balanced", "studio"])
    parser.add_argument("--platform", choices=["macos", "windows", "android", "ipados", "ios"])
    parser.add_argument("--device", help="Filter by target fleet device ID (e.g. iphone-12, laptop-rtx5090-mobile)")
    parser.add_argument("--safe-only", action="store_true", help="With --device, exclude borderline models and keep smooth fits only")
    parser.add_argument("--commercial-only", action="store_true", help="Exclude non-commercial, copyleft, capped, and retired models")
    parser.add_argument("--model", help="Model ID to download")
    parser.add_argument("--dry-run", action="store_true", help="Print URLs without downloading")

    args = parser.parse_args(argv)
    catalog = load_catalog(args.catalog)

    if args.list or not args.model:
        return cmd_list(
            catalog,
            args.tier,
            args.platform,
            device_id=args.device,
            commercial_only=args.commercial_only,
            safe_only=args.safe_only,
            show_stt=args.stt,
        )
    return cmd_download(catalog, args.model, args.dest, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
