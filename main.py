import argparse
import logging
import threading
import uvicorn

for _noisy_logger in (
    "httpx",
    "httpcore",
    "urllib3",
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
    "numexpr",
    "gradio",
    "huggingface_hub",
):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)

from batch_drive_analyzer import run_batch
from core.proxy_server import create_proxy_app
from core.telemetry import shared_telemetry
from dashboard import create_dashboard, get_launch_kwargs, rotator


def main():
    parser = argparse.ArgumentParser(description="Hermes-FreeLLM Multi-Key Agent & Garment Analysis System")
    parser.add_argument("--mode", choices=["dashboard", "proxy", "both"], default="dashboard", help="Mode to run")
    parser.add_argument("--port", type=int, default=7860, help="Port to run dashboard on")
    parser.add_argument("--proxy-port", type=int, default=8000, help="Port to run OpenAI proxy server on")
    parser.add_argument("--share", action="store_true", help="Generate public Gradio link (ideal for Google Colab)")
    parser.add_argument("--auto-batch", type=str, default=None, help="Automatically start batch analysis on this folder while serving the dashboard")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers when using --auto-batch")
    parser.add_argument("--order", choices=["forward", "reverse", "random"], default="forward", help="Folder scan order (use 'reverse' on 2nd Colab)")
    parser.add_argument("--start-from", type=str, default=None, help="Optional folder/number prefix to jump from (natural numeric sort)")
    parser.add_argument("--from-start", action="store_true", help="Ignore Drive resume checkpoint and sweep from folder #1")
    parser.add_argument("--max-images", type=int, default=10, help="Skip folders with more than N reference images (0 = no limit)")
    args = parser.parse_args()

    stats = rotator.get_stats()
    print("=" * 60)
    print(" Hermes-FreeLLM Agent & Garment Analysis Engine")
    print(f" Loaded {stats['total_keys']} API keys ({stats['active_keys']} active)")
    print("=" * 60)

    if args.auto_batch:
        if stats["active_keys"] == 0:
            print("Warning: --auto-batch skipped because 0 active keys are loaded.")
        else:
            def _bg_batch():
                run_batch(
                    root_folder=args.auto_batch,
                    workers=args.workers,
                    skip_existing=True,
                    rotator=rotator,
                    telemetry=shared_telemetry,
                    scan_order=args.order,
                    start_from=args.start_from,
                    resume=not args.from_start,
                    max_images_per_folder=args.max_images,
                )

            bt = threading.Thread(target=_bg_batch, daemon=True)
            bt.start()
            print(f"Started background batch analysis on: {args.auto_batch} ({args.workers} workers)")

    if args.mode == "proxy":
        app = create_proxy_app(rotator)
        uvicorn.run(app, host="0.0.0.0", port=args.proxy_port, log_level="warning", access_log=False)
        return

    if args.mode == "both":
        proxy_app = create_proxy_app(rotator)
        t = threading.Thread(
            target=lambda: uvicorn.run(proxy_app, host="0.0.0.0", port=args.proxy_port, log_level="warning", access_log=False),
            daemon=True,
        )
        t.start()
        print(f"Proxy server running on http://127.0.0.1:{args.proxy_port}/v1")

    demo = create_dashboard()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, **get_launch_kwargs())


if __name__ == "__main__":
    main()
