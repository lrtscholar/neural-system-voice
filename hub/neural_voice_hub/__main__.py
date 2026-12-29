"""CLI entrypoint: `uv run neural-voice-hub` or `python -m neural_voice_hub`."""

from __future__ import annotations

import argparse
import os

import uvicorn

from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="neural-voice-hub",
        description="Cross-platform Click-to-Switch Neural TTS Hub & CPU Inference Engine",
    )
    parser.add_argument("--host", default=os.environ.get("HUB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("HUB_PORT", "8765")))
    parser.add_argument("--catalog", default=os.environ.get("NEURAL_VOICE_CATALOG"))
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    args = parser.parse_args()

    if args.catalog:
        os.environ["NEURAL_VOICE_CATALOG"] = args.catalog

    if args.reload:
        uvicorn.run(
            "neural_voice_hub.server:app",
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        app = create_app(catalog_path=args.catalog)
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
