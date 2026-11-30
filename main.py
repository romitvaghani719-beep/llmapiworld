import argparse
import sys
import uvicorn
from core.rotator import MultiKeyRotator
from core.proxy_server import create_proxy_app
from dashboard import create_dashboard

def main():
    parser = argparse.ArgumentParser(description="Hermes-FreeLLM Multi-Key Agent & Garment Analysis System")
    parser.add_argument("--mode", choices=["dashboard", "proxy", "both"], default="dashboard", help="Mode to run")
    parser.add_argument("--port", type=int, default=7860, help="Port to run dashboard on")
    parser.add_argument("--proxy-port", type=int, default=8000, help="Port to run OpenAI proxy server on")
    parser.add_argument("--share", action="store_true", help="Generate public Gradio link (ideal for Google Colab)")
    args = parser.parse_args()

    rotator = MultiKeyRotator(storage_path="data/keys.json")
    stats = rotator.get_stats()
    print("=" * 60)
    print(" Hermes-FreeLLM Agent & Garment Analysis Engine")
    print(f" Loaded {stats['total_keys']} API keys ({stats['active_keys']} active)")
    print("=" * 60)

    if args.mode == "dashboard":
        demo = create_dashboard()
        demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
    elif args.mode == "proxy":
        app = create_proxy_app(rotator)
        uvicorn.run(app, host="0.0.0.0", port=args.proxy_port)
    elif args.mode == "both":
        import threading
        proxy_app = create_proxy_app(rotator)
        t = threading.Thread(target=lambda: uvicorn.run(proxy_app, host="0.0.0.0", port=args.proxy_port), daemon=True)
        t.start()
        print(f"🚀 Proxy server running on http://127.0.0.1:{args.proxy_port}/v1")
        demo = create_dashboard()
        demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)

if __name__ == "__main__":
    main()
