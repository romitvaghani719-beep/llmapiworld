import time
import uuid
import logging
from typing import Dict, Any, Optional
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .rotator import MultiKeyRotator, PROVIDER_CONFIGS
from .telemetry import shared_telemetry

logger = logging.getLogger("HermesProxy")

def create_proxy_app(rotator: MultiKeyRotator) -> FastAPI:
    app = FastAPI(title="Hermes FreeLLM Proxy Gateway", version="1.0.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "timestamp": time.time()}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {"id": "auto-free", "object": "model", "owned_by": "freellm-rotator"},
                {"id": "vision-free", "object": "model", "owned_by": "freellm-rotator"},
                {"id": "gemini-2.5-flash", "object": "model", "owned_by": "google"},
                {"id": "llama-3.2-11b-vision-preview", "object": "model", "owned_by": "groq"},
                {"id": "llama-3.3-70b-versatile", "object": "model", "owned_by": "groq"},
                {"id": "qwen/qwen-2.5-vl-72b-instruct:free", "object": "model", "owned_by": "openrouter"}
            ]
        }

    @app.get("/stats")
    def get_stats():
        return rotator.get_stats()

    @app.get("/telemetry")
    def get_telemetry():
        return shared_telemetry.get_snapshot()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        messages = body.get("messages", [])
        if not messages:
            raise HTTPException(status_code=400, detail="Messages array cannot be empty")

        model = body.get("model", "auto-free")
        temperature = body.get("temperature", 0.2)
        max_tokens = body.get("max_tokens", 4096)
        response_format = body.get("response_format")

        # Determine if vision is required based on message content
        require_vision = False
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                        require_vision = True
                        break

        preferred_provider = None
        model_lower = model.lower()
        for pname in PROVIDER_CONFIGS:
            if pname in model_lower:
                preferred_provider = pname
                break
        if not preferred_provider and model_lower.startswith("@cf/"):
            preferred_provider = "cloudflare"

        try:
            result = rotator.execute_chat_completion(
                messages=messages,
                require_vision=require_vision,
                preferred_provider=preferred_provider,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format
            )

            response_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            completion = {
                "id": response_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": result["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": result["content"]
                        },
                        "finish_reason": "stop"
                    }
                ],
                "usage": {
                    "prompt_tokens": len(str(messages)) // 4,
                    "completion_tokens": len(result["content"]) // 4,
                    "total_tokens": (len(str(messages)) + len(result["content"])) // 4
                },
                "_rotator_meta": {
                    "key_used": result["key_record"]["masked_key"],
                    "provider": result["key_record"]["provider"],
                    "attempts": result["attempts_used"]
                }
            }
            return JSONResponse(content=completion)

        except Exception as e:
            logger.error(f"Chat completion failure: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    return app
