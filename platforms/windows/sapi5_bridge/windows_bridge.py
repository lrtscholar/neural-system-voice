#!/usr/bin/env python3
"""
Windows SAPI 5 & OneCore Neural System Voice Bridge Controller.

Manages:
1. Shared runtime config (%LOCALAPPDATA%\\NeuralSystemVoice\\config.json) read
   in real time by the C# .NET 8 SAPI 5 COM engine (NeuralSystemVoice.Sapi5).
2. Windows Registry SAPI 5 & OneCore voice token registration/defaulting
   (supports --dry-run on macOS/Linux for CI verification).
3. Click-to-switch model & latency profile commands synced with catalog/models.json
   and the local Neural System Voice Hub (http://127.0.0.1:8765).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ENGINE_CLSID = "{8E4B2F91-6C3D-4A1E-9B7F-3D5C1A8E2F04}"
DEFAULT_HUB_URL = "http://127.0.0.1:8765"

DEFAULT_VOICES = [
    {
        "token_name": "NeuralSystemVoice_HeartNatural",
        "display_name": "Neural System Voice - Heart Natural",
        "voice_id": "af_heart",
        "secondary_voice": "af_bella",
        "blend_ratio": 0.72,
        "gender": "Female",
        "language_hex": "409",  # en-US
        "age": "Adult",
    },
    {
        "token_name": "NeuralSystemVoice_MichaelNatural",
        "display_name": "Neural System Voice - Michael Natural",
        "voice_id": "am_michael",
        "secondary_voice": "am_fenrir",
        "blend_ratio": 0.65,
        "gender": "Male",
        "language_hex": "409",  # en-US
        "age": "Adult",
    },
    {
        "token_name": "NeuralSystemVoice_EmmaUK",
        "display_name": "Neural System Voice - Emma (UK)",
        "voice_id": "bf_emma",
        "secondary_voice": "",
        "blend_ratio": 1.0,
        "gender": "Female",
        "language_hex": "809",  # en-GB
        "age": "Adult",
    },
    {
        "token_name": "NeuralSystemVoice_GeorgeUK",
        "display_name": "Neural System Voice - George (UK)",
        "voice_id": "bm_george",
        "secondary_voice": "",
        "blend_ratio": 1.0,
        "gender": "Male",
        "language_hex": "809",  # en-GB
        "age": "Adult",
    },
]

SAPI_TOKENS_PATH = r"SOFTWARE\Microsoft\Speech\Voices\Tokens"
ONECORE_TOKENS_PATH = r"SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens"
DEFAULT_VOICE_PATH = r"SOFTWARE\Microsoft\Speech\Voices"


def get_config_path() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "NeuralSystemVoice" / "config.json"


def load_catalog(catalog_path: Path | None = None) -> dict[str, Any]:
    if catalog_path is None:
        repo_root = Path(__file__).resolve().parents[3]
        catalog_path = repo_root / "catalog" / "models.json"
    if not catalog_path.exists():
        return {
            "latency_profiles": {
                "ultra-low": {"first_chunk_chars": 48, "max_chunk_chars": 160, "target_ttfa_ms": 120},
                "balanced": {"first_chunk_chars": 90, "max_chunk_chars": 240, "target_ttfa_ms": 220},
                "studio": {"first_chunk_chars": 180, "max_chunk_chars": 420, "target_ttfa_ms": 500},
            },
            "models": [],
        }
    return json.loads(catalog_path.read_text(encoding="utf-8"))


def load_config() -> dict[str, Any]:
    cfg_path = get_config_path()
    defaults = {
        "hubUrl": DEFAULT_HUB_URL,
        "activeModelId": "kokoro-82m-onnx-int8",
        "latencyProfile": "balanced",
        "primaryVoice": "af_heart",
        "secondaryVoice": "af_bella",
        "blendRatio": 0.72,
        "speakingRate": 1.0,
        "sampleRateHz": 24000,
    }
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            defaults.update(loaded)
        except json.JSONDecodeError:
            pass
    return defaults


def save_config(cfg: dict[str, Any]) -> Path:
    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(cfg_path)
    return cfg_path


def sync_hub_selection(cfg: dict[str, Any]) -> bool:
    """Push the active model/profile/voice selection to the running local Hub."""
    url = f"{cfg['hubUrl'].rstrip('/')}/api/select"
    secondary = str(cfg.get("secondaryVoice") or "").strip()
    primary_ratio = max(0.0, min(1.0, float(cfg.get("blendRatio", 1.0))))
    secondary_weight = round(1.0 - primary_ratio, 4) if secondary else 0.0
    body: dict[str, Any] = {
        "model_id": cfg["activeModelId"],
        "profile_id": cfg["latencyProfile"],
        "primary_voice": cfg["primaryVoice"],
        "blend_weight": secondary_weight,
        "speed": cfg["speakingRate"],
    }
    if secondary:
        body["secondary_voice"] = secondary
    else:
        body["clear_secondary_voice"] = True
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def build_registry_operations(
    scope: str = "user",
    mirror_onecore: bool = True,
    default_token: str = "NeuralSystemVoice_HeartNatural",
) -> list[dict[str, Any]]:
    hive = "HKCU" if scope == "user" else "HKLM"
    roots = [SAPI_TOKENS_PATH]
    if mirror_onecore:
        roots.append(ONECORE_TOKENS_PATH)

    ops: list[dict[str, Any]] = []
    for root in roots:
        for v in DEFAULT_VOICES:
            token_path = f"{root}\\{v['token_name']}"
            ops.append(
                {
                    "hive": hive,
                    "path": token_path,
                    "values": {
                        "": v["display_name"],
                        "CLSID": ENGINE_CLSID,
                        "NeuralVoiceId": v["voice_id"],
                        "SecondaryVoiceId": v["secondary_voice"],
                        "BlendRatio": str(v["blend_ratio"]),
                    },
                }
            )
            ops.append(
                {
                    "hive": hive,
                    "path": f"{token_path}\\Attributes",
                    "values": {
                        "Name": v["display_name"],
                        "Vendor": "Neural System Voice",
                        "Language": v["language_hex"],
                        "Gender": v["gender"],
                        "Age": v["age"],
                    },
                }
            )

    full_default_id = (
        f"{'HKEY_CURRENT_USER' if scope == 'user' else 'HKEY_LOCAL_MACHINE'}"
        f"\\{SAPI_TOKENS_PATH}\\{default_token}"
    )
    ops.append(
        {
            "hive": "HKCU",
            "path": DEFAULT_VOICE_PATH,
            "values": {"DefaultTokenId": full_default_id},
        }
    )
    return ops


def apply_registry_operations(ops: list[dict[str, Any]], dry_run: bool = False) -> None:
    if dry_run or platform.system() != "Windows":
        print(json.dumps({"dry_run": True, "platform": platform.system(), "operations": ops}, indent=2))
        return

    import winreg  # type: ignore[import-not-found]

    hive_map = {
        "HKCU": winreg.HKEY_CURRENT_USER,
        "HKLM": winreg.HKEY_LOCAL_MACHINE,
    }
    for op in ops:
        hkey = hive_map[op["hive"]]
        with winreg.CreateKeyEx(hkey, op["path"], 0, winreg.KEY_SET_VALUE) as key:
            for name, val in op["values"].items():
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, str(val))
    print(f"Applied {len(ops)} SAPI 5 / OneCore registry entries successfully.")


def cmd_select(args: argparse.Namespace) -> int:
    catalog = load_catalog(Path(args.catalog) if args.catalog else None)
    cfg = load_config()

    if args.model:
        prev_model = cfg.get("activeModelId")
        valid_ids = {m["id"] for m in catalog.get("models", [])}
        if valid_ids and args.model not in valid_ids:
            print(f"Warning: model '{args.model}' not found in catalog ({sorted(valid_ids)})", file=sys.stderr)
        cfg["activeModelId"] = args.model
        for m in catalog.get("models", []):
            if m.get("id") == args.model:
                if m.get("sample_rate_hz"):
                    cfg["sampleRateHz"] = int(m["sample_rate_hz"])
                # When switching to a different model, reset stale primary/secondary voices
                # that do not belong to the new model (matching HubStateStore).
                default_voices = [str(v) for v in m.get("default_voices", []) if str(v).strip()]
                if args.model != prev_model and default_voices:
                    primary_reset = False
                    if not args.voice and cfg.get("primaryVoice") not in default_voices:
                        cfg["primaryVoice"] = default_voices[0]
                        primary_reset = True
                    if args.secondary_voice is None:
                        cur_sec = str(cfg.get("secondaryVoice") or "").strip()
                        if primary_reset and len(default_voices) > 1 and "kokoro" in args.model.lower():
                            cfg["secondaryVoice"] = default_voices[1]
                            if args.blend is None:
                                cfg["blendRatio"] = (
                                    0.72
                                    if (default_voices[0] == "af_heart" and default_voices[1] == "af_bella")
                                    else 1.0
                                )
                        elif cur_sec and cur_sec not in default_voices:
                            cfg["secondaryVoice"] = ""
                            if args.blend is None:
                                cfg["blendRatio"] = 1.0
                break
    if args.profile:
        cfg["latencyProfile"] = args.profile
    if args.voice:
        cfg["primaryVoice"] = args.voice
    if args.secondary_voice is not None:
        cfg["secondaryVoice"] = args.secondary_voice
    if args.blend is not None:
        cfg["blendRatio"] = max(0.0, min(1.0, float(args.blend)))
    if args.rate is not None:
        cfg["speakingRate"] = max(0.65, min(1.40, float(args.rate)))
    if args.hub_url:
        cfg["hubUrl"] = args.hub_url

    path = save_config(cfg)
    synced = sync_hub_selection(cfg)
    print(json.dumps({"config_path": str(path), "hub_synced": synced, "config": cfg}, indent=2))
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    ops = build_registry_operations(
        scope=args.scope,
        mirror_onecore=not args.no_onecore,
        default_token=args.default_token,
    )
    apply_registry_operations(ops, dry_run=args.dry_run)
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    cfg = load_config()
    hub_ok = False
    try:
        with urllib.request.urlopen(f"{cfg['hubUrl'].rstrip('/')}/api/models", timeout=1.5) as resp:
            hub_ok = resp.status == 200
    except Exception:
        hub_ok = False
    print(json.dumps({"config": cfg, "hub_reachable": hub_ok, "clsid": ENGINE_CLSID}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Windows SAPI 5 Neural System Voice controller")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sel = sub.add_parser("select", help="Switch active model, latency profile, or voice blend")
    p_sel.add_argument("--model", help="Model ID from catalog/models.json")
    p_sel.add_argument("--profile", choices=["ultra-low", "balanced", "studio"])
    p_sel.add_argument("--voice", help="Primary voice ID (e.g. af_heart)")
    p_sel.add_argument("--secondary-voice", help="Secondary blend voice ID (empty to disable)")
    p_sel.add_argument("--blend", type=float, help="Primary voice weight [0.0..1.0]")
    p_sel.add_argument("--rate", type=float, help="Speaking rate multiplier [0.65..1.40]")
    p_sel.add_argument("--hub-url", help="Local Hub base URL")
    p_sel.add_argument("--catalog", help="Path to catalog/models.json")
    p_sel.set_defaults(func=cmd_select)

    p_reg = sub.add_parser("register", help="Register SAPI 5 / OneCore voice tokens in Windows Registry")
    p_reg.add_argument("--scope", choices=["user", "machine"], default="user")
    p_reg.add_argument("--no-onecore", action="store_true", help="Skip Speech_OneCore token mirroring")
    p_reg.add_argument("--default-token", default="NeuralSystemVoice_HeartNatural")
    p_reg.add_argument("--dry-run", action="store_true", help="Print registry operations without writing")
    p_reg.set_defaults(func=cmd_register)

    p_stat = sub.add_parser("status", help="Show active Windows SAPI 5 bridge config and Hub reachability")
    p_stat.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
