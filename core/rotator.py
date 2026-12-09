import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .telemetry import LiveTelemetry, shared_telemetry

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

logger = logging.getLogger("HermesRotator")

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


def _summarize_http_error(status_code: int, error_body: str) -> str:
    raw = (error_body or "").strip()
    low = raw.lower()
    if "<html" in low or "<!doctype" in low:
        return f"HTTP {status_code}: Upstream HTML error page"
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            msg = err_obj.get("message") if isinstance(err_obj, dict) else parsed.get("message")
            if msg:
                clean_msg = re.sub(r"\s+", " ", str(msg)).strip()
                return f"HTTP {status_code}: {clean_msg[:110]}"
    except Exception:
        pass
    clean_raw = re.sub(r"\s+", " ", raw).strip()
    return f"HTTP {status_code}: {clean_raw[:110]}" if clean_raw else f"HTTP {status_code}"


def _extract_retry_after_seconds(headers: Any, error_body: str) -> Optional[float]:
    """Extracts server-suggested retry wait seconds from Retry-After header or JSON body."""
    if headers:
        try:
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra is not None:
                val = float(str(ra).strip())
                if val > 0:
                    return min(600.0, max(1.0, val))
        except (ValueError, TypeError):
            pass
    if error_body:
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', error_body)
        if not m:
            m = re.search(r'try again in (\d+(?:\.\d+)?)\s*(?:s|sec|seconds)\b', error_body, re.I)
        if m:
            try:
                return min(600.0, max(1.0, float(m.group(1))))
            except ValueError:
                pass
    return None

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Standard provider configurations (all OpenAI-compatible endpoints)
PROVIDER_CONFIGS: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "display_name": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "vision_models": ["gemini-3.8-flash", "gemini-flash-latest", "gemini-3-flash-preview", "gemma-4-31b-it", "gemini-2.5-flash"],
        "text_models": ["gemini-3.8-flash", "gemini-2.5-flash", "gemma-4-31b-it"],
        "supports_vision": True,
        "rpm_limit": 14,
        "rpd_limit": 1500,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "groq": {
        "display_name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "vision_models": [
            "qwen/qwen3.8-27b",
        ],
        "text_models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        "supports_vision": True,
        "rpm_limit": 25,
        "rpd_limit": 1000,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "openrouter": {
        "display_name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "vision_models": [
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
            "nvidia/nemotron-nano-12b-v2-vl:free",
            "qwen/qwen2.5-vl-72b-instruct:free",
            "openrouter/free",
        ],
        "text_models": [
            "meta-llama/llama-3.3-70b-instruct:free",
            "qwen/qwen3-next-80b-a3b-instruct:free",
        ],
        "supports_vision": True,
        "rpm_limit": 18,
        "rpd_limit": 50,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "cloudflare": {
        "display_name": "Cloudflare Workers AI",
        "base_url_template": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "vision_models": [
            "@cf/meta/llama-4-scout-17b-16e-instruct",
            "@cf/meta/llama-3.2-11b-vision-instruct",
        ],
        "text_models": [
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            "@cf/zai-org/glm-4.7-flash",
        ],
        "supports_vision": True,
        "rpm_limit": 25,
        "rpd_limit": 150,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "coarena": {
        "display_name": "Coarena",
        "base_url": "https://coarena.ai/api/v1",
        "vision_models": [
            "gemini-3-8-flash",
            "gemini-4-argon",
            "claude-fable-5-2",
            "gpt-6-1-sol",
            "qwen3-8-2-4t-a95b",
        ],
        "text_models": ["claude-fable-5-2", "gemini-3-8-flash", "deepseek-v4-1-flash-1017"],
        "supports_vision": True,
        "rpm_limit": 25,
        "rpd_limit": 300,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "infron": {
        "display_name": "Infron AI",
        "base_url": "https://llm.onerouter.pro/v1",
        "vision_models": [
            "google/gemini-2.5-flash",
            "qwen/qwen2.5-vl-72b-instruct",
            "deepseek/deepseek-v4-flash:free",
        ],
        "text_models": [
            "deepseek/deepseek-v4-flash:free",
            "deepseek/deepseek-chat",
        ],
        "supports_vision": True,
        "rpm_limit": 20,
        "rpd_limit": 500,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "requesty": {
        "display_name": "Requesty",
        "base_url": "https://router.requesty.ai/v1",
        "vision_models": [
            "google/gemma-4-31b-it",
            "google/gemini-2.5-flash",
            "openai/gpt-4o-mini",
        ],
        "text_models": [
            "google/gemma-4-31b-it",
            "google/gemini-2.5-flash",
        ],
        "supports_vision": True,
        "rpm_limit": 18,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "numes": {
        "display_name": "Numes AI",
        "base_url": "https://api.numes.ai/api/v1",
        "vision_models": [
            "google/gemini-2.5-flash",
            "qwen/qwen2.5-vl-72b-instruct",
            "openai/gpt-4o-mini",
        ],
        "text_models": [
            "deepseek/deepseek-chat",
            "meta-llama/llama-3.3-70b-instruct",
        ],
        "supports_vision": True,
        "rpm_limit": 20,
        "rpd_limit": 500,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "tokenharbor": {
        "display_name": "Token Harbor",
        "base_url": "https://tokenharbor.ai/v1",
        "vision_models": [
            "claude-haiku-5.5:free",
            "mimo-v2.6-flash:free",
            "gemini-2.5-flash",
        ],
        "text_models": [
            "deepseek-v4.1-flash:free",
            "claude-haiku-5.5:free",
        ],
        "supports_vision": True,
        "rpm_limit": 55,
        "rpd_limit": 1000,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "cerebras": {
        "display_name": "Cerebras",
        "base_url": "https://api.cerebras.ai/v1",
        "vision_models": [],
        "text_models": ["llama3.1-70b", "llama-3.3-70b"],
        "supports_vision": False,
        "rpm_limit": 30,
        "rpd_limit": 1000,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "mistral": {
        "display_name": "Mistral",
        "base_url": "https://api.mistral.ai/v1",
        "vision_models": ["pixtral-12b-2409"],
        "text_models": ["mistral-small-latest"],
        "supports_vision": True,
        "rpm_limit": 20,
        "rpd_limit": 500,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "together": {
        "display_name": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "vision_models": ["meta-llama/Llama-Vision-Free"],
        "text_models": ["meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"],
        "supports_vision": True,
        "rpm_limit": 20,
        "rpd_limit": 500,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "nvidia": {
        "display_name": "NVIDIA NIM",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "vision_models": [
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "google/gemma-3-12b-it",
            "google/gemma-3-4b-it",
        ],
        "text_models": ["meta/llama-3.3-70b-instruct", "qwen/qwen2.5-coder-32b-instruct"],
        "supports_vision": True,
        "rpm_limit": 35,
        "rpd_limit": 1000,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "orcarouter": {
        "display_name": "OrcaRouter",
        "base_url": "https://api.orcarouter.ai/v1",
        "vision_models": ["orcarouter/free"],
        "text_models": ["orcarouter/free"],
        "supports_vision": True,
        "rpm_limit": 15,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "routeway": {
        "display_name": "Routeway",
        "base_url": "https://api.routeway.ai/v1",
        "vision_models": ["qwen/qwen2.5-vl-72b-instruct:free", "google/gemma-3-27b-it:free"],
        "text_models": ["meta-llama/llama-3.3-70b-instruct:free"],
        "supports_vision": True,
        "rpm_limit": 5,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "navy": {
        "display_name": "NavyAI",
        "base_url": "https://api.navy/v1",
        "vision_models": ["gemini-2.5-flash", "gpt-4o-mini"],
        "text_models": ["deepseek-chat", "gpt-4o-mini"],
        "supports_vision": True,
        "rpm_limit": 18,
        "rpd_limit": 250,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "llm7": {
        "display_name": "LLM7.io",
        "base_url": "https://api.llm7.io/v1",
        "vision_models": ["glm-4.6v-flash"],
        "text_models": ["deepseek-v3", "gpt-oss-120b"],
        "supports_vision": True,
        "rpm_limit": 10,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "zhipu": {
        "display_name": "Z.ai / Zhipu",
        "base_url": "https://api.z.ai/api/paas/v4",
        "vision_models": ["glm-4.6v-flash", "glm-5.3-flash"],
        "text_models": ["glm-5.3-flash", "glm-4.7-flash"],
        "supports_vision": True,
        "rpm_limit": 8,
        "rpd_limit": 300,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "electronhub": {
        "display_name": "ElectronHub",
        "base_url": "https://api.electronhub.ai/v1",
        "vision_models": ["gemini-2.5-flash", "gemma-4-31b-it:free", "gemma-4-26b-a4b-it:free", "gemini-3.8-flash"],
        "text_models": ["gpt-oss-120b:free", "deepseek-v4.1-flash:free"],
        "supports_vision": True,
        "rpm_limit": 15,
        "rpd_limit": 300,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "cohere": {
        "display_name": "Cohere",
        "base_url": "https://api.cohere.ai/compatibility/v1",
        "vision_models": ["command-a-vision-07-2025", "c4ai-aya-vision-32b"],
        "text_models": ["command-a-03-2025", "command-r-plus-08-2024"],
        "supports_vision": True,
        "rpm_limit": 18,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "siliconflow": {
        "display_name": "SiliconFlow",
        "base_url": "https://api.siliconflow.com/v1",
        "vision_models": ["deepseek-ai/DeepSeek-V4-Flash-Vision-Exp", "Qwen/Qwen3.8-27B"],
        "text_models": ["Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B"],
        "supports_vision": True,
        "rpm_limit": 15,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "airforce": {
        "display_name": "API.Airforce",
        "base_url": "https://api.airforce/v1",
        "vision_models": ["gpt-4o-mini", "gemini-2.5-flash"],
        "text_models": ["deepseek-v3", "llama-3.3-70b"],
        "supports_vision": True,
        "rpm_limit": 1,
        "rpd_limit": 500,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "pollinations": {
        "display_name": "Pollinations AI",
        "base_url": "https://gen.pollinations.ai/v1",
        "vision_models": ["openai", "gemini"],
        "text_models": ["openai", "deepseek"],
        "supports_vision": True,
        "rpm_limit": 10,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "huggingface": {
        "display_name": "HuggingFace Router",
        "base_url": "https://router.huggingface.co/v1",
        "vision_models": ["Qwen/Qwen2.5-VL-7B-Instruct", "meta-llama/Llama-3.2-11B-Vision-Instruct"],
        "text_models": ["meta-llama/Llama-3.3-70B-Instruct"],
        "supports_vision": True,
        "rpm_limit": 15,
        "rpd_limit": 150,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "unorouter": {
        "display_name": "UnoRouter",
        "base_url": "https://api.unorouter.com/v1",
        "vision_models": ["gemini-2.5-flash:free", "qwen/qwen2.5-vl-72b-instruct:free"],
        "text_models": ["deepseek/deepseek-chat:free"],
        "supports_vision": True,
        "rpm_limit": 1,
        "rpd_limit": 150,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "bazaarlink": {
        "display_name": "BazaarLink",
        "base_url": "https://bazaarlink.ai/api/v1",
        "vision_models": ["qwen/qwen3.7-flash:free", "deepseek-v4.1-flash-1017", "qwen3.8-max"],
        "text_models": ["auto:free", "qwen/qwen3.7-flash:free"],
        "supports_vision": True,
        "rpm_limit": 10,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "tokenreply": {
        "display_name": "TokenReply",
        "base_url": "https://api.tokenreply.com/v1",
        "vision_models": ["gemini-2.5-flash", "nemotron-3.5-super-vl-free", "gemini-3-flash", "gemini-3.8-flash"],
        "text_models": ["nemotron-3.5-lightning-free", "deepseek-v4.1-flash-free"],
        "supports_vision": True,
        "rpm_limit": 10,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "ollama": {
        "display_name": "Ollama Cloud",
        "base_url": "https://ollama.com/v1",
        "vision_models": ["qwen2.5vl:7b", "llama3.2-vision:11b"],
        "text_models": ["qwen3:8b", "gpt-oss:20b"],
        "supports_vision": True,
        "rpm_limit": 10,
        "rpd_limit": 200,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
}

# Context URL hints -> provider name
URL_PROVIDER_HINTS = {
    "coarena.ai": "coarena",
    "infron.ai": "infron",
    "onerouter.pro": "infron",
    "requesty.ai": "requesty",
    "groq.com": "groq",
    "numes.ai": "numes",
    "tokenharbor.ai": "tokenharbor",
    "cloudflare.com": "cloudflare",
    "openrouter.ai": "openrouter",
    "generativelanguage.googleapis.com": "gemini",
    "aistudio.google.com": "gemini",
    "cerebras.ai": "cerebras",
    "mistral.ai": "mistral",
    "together.xyz": "together",
    "integrate.api.nvidia.com": "nvidia",
    "build.nvidia.com": "nvidia",
    "orcarouter.ai": "orcarouter",
    "routeway.ai": "routeway",
    "api.navy": "navy",
    "llm7.io": "llm7",
    "z.ai": "zhipu",
    "bigmodel.cn": "zhipu",
    "electronhub.ai": "electronhub",
    "cohere.com": "cohere",
    "cohere.ai": "cohere",
    "siliconflow.com": "siliconflow",
    "api.airforce": "airforce",
    "pollinations.ai": "pollinations",
    "huggingface.co": "huggingface",
    "unorouter.com": "unorouter",
    "bazaarlink.ai": "bazaarlink",
    "tokenreply.com": "tokenreply",
    "ollama.com": "ollama",
}

VISION_NAME_KEYWORDS = (
    "vision",
    "-vl",
    "vl-",
    "gemini",
    "gpt-4o",
    "gpt-5",
    "gpt-6",
    "claude-3",
    "claude-4",
    "claude-fable",
    "llama-4",
    "gemma-3",
    "gemma-4",
    "pixtral",
    "qwen2.5-vl",
    "qwen2.5vl",
    "qwen3-vl",
    "qwen3.8",
    "qwen3.6",
    "qwen3.5",
    "glm-4.6v",
    "glm-4v",
    "aya-vision",
    "command-a-vision",
    "llama3.2-vision",
    "neva",
    "muse-spark",
    "omni",
    "multimodal",
)


class KeyRecord:
    def __init__(self, key_id: str, provider: str, api_key: str, supports_vision: bool = True):
        self.key_id = key_id
        self.provider = provider
        self.api_key = api_key.strip()
        self.supports_vision = supports_vision
        self.status = "active"  # "active", "cooldown", "exhausted", "disabled"
        self.cooldown_until: Optional[float] = None
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.tokens_used = 0
        self.in_flight = 0
        self.recent_timestamps: List[float] = []
        self.daily_requests = 0
        self.daily_reset_at: float = time.time() + 86400
        self.consecutive_429 = 0
        self.next_ready_at: float = 0.0
        self.ema_latency_sec: float = 0.0
        self.last_model: Optional[str] = None
        self.last_used: Optional[float] = None
        self.last_error: Optional[str] = None

    def maybe_recover(self, now: Optional[float] = None) -> None:
        """Auto-recovers expired cooldowns and 24h daily-quota exhaustions (keeps 402 credit-empty keys out)."""
        ts = now or time.time()
        if self.status == "cooldown" and self.cooldown_until and ts >= self.cooldown_until:
            self.status = "active"
            self.cooldown_until = None
            self.last_error = None
        if ts >= self.daily_reset_at:
            self.daily_requests = 0
            self.daily_reset_at = ts + 86400
            if self.status == "exhausted" and "402" not in (self.last_error or ""):
                self.status = "active"
                self.cooldown_until = None
                self.consecutive_429 = 0
                self.last_error = None

    def prune_and_check_limits(self, rpm_limit: int, rpd_limit: int) -> Tuple[bool, str]:
        """Enforces per-key sliding-window RPM and daily RPD limits."""
        now = time.time()
        self.maybe_recover(now)

        self.recent_timestamps = [t for t in self.recent_timestamps if (now - t) < 60.0]

        if rpd_limit > 0 and self.daily_requests >= rpd_limit:
            self.status = "exhausted"
            self.cooldown_until = self.daily_reset_at
            self.last_error = f"Daily limit reached ({self.daily_requests}/{rpd_limit} RPD)"
            return False, self.last_error

        if rpm_limit > 0 and len(self.recent_timestamps) >= rpm_limit:
            wait_sec = max(2, int(61.0 - (now - self.recent_timestamps[0])))
            self.status = "cooldown"
            self.cooldown_until = now + wait_sec
            self.last_error = f"RPM pacing ({len(self.recent_timestamps)}/{rpm_limit} RPM, {wait_sec}s)"
            return False, self.last_error

        return True, ""

    def record_dispatch(self, rpm_limit: int = 20) -> None:
        now = time.time()
        self.recent_timestamps.append(now)
        self.daily_requests += 1
        spacing = min(8.0, (60.0 / max(1, rpm_limit)) * 0.65)
        self.next_ready_at = now + spacing

    def is_available(self, require_vision: bool = False) -> bool:
        now = time.time()
        self.maybe_recover(now)
        if self.status in ("disabled", "exhausted"):
            return False
        if require_vision and not self.supports_vision:
            return False
        if self.status == "cooldown":
            return False
        return True

    def mark_cooldown(self, seconds: int, reason: str = "Rate Limit (RPM/TPM)", is_rate_limit: bool = False) -> None:
        now = time.time()
        if is_rate_limit:
            self.consecutive_429 += 1
            mult = min(4, 2 ** (self.consecutive_429 - 1))
            wait_sec = int(min(300.0, max(5.0, seconds * mult + random.uniform(1.0, 5.0))))
        else:
            wait_sec = max(1, int(seconds))
        self.status = "cooldown"
        self.cooldown_until = now + wait_sec
        self.next_ready_at = max(self.next_ready_at, self.cooldown_until)
        self.failed_requests += 1
        self.total_requests += 1
        self.last_used = now
        self.last_error = f"{reason} (cooldown {wait_sec}s)"
        logger.warning(f"Key [{self.provider}:{self.masked_key}] COOLDOWN {wait_sec}s: {reason}")

    def mark_exhausted(self, reason: str = "Daily Quota Depleted") -> None:
        self.status = "exhausted"
        self.cooldown_until = time.time() + 86400
        self.failed_requests += 1
        self.total_requests += 1
        self.last_used = time.time()
        self.last_error = reason
        logger.error(f"Key [{self.provider}:{self.masked_key}] EXHAUSTED: {reason}")

    def mark_success(self, model_name: Optional[str] = None, tokens: int = 0, latency_sec: float = 0.0) -> None:
        self.status = "active"
        self.cooldown_until = None
        self.consecutive_429 = 0
        self.total_requests += 1
        self.successful_requests += 1
        self.tokens_used += max(0, tokens)
        if latency_sec and latency_sec > 0:
            self.ema_latency_sec = latency_sec if self.ema_latency_sec <= 0 else (0.75 * self.ema_latency_sec + 0.25 * latency_sec)
        if model_name:
            self.last_model = model_name
        self.last_used = time.time()
        self.last_error = None

    def mark_failure(self, error_msg: str) -> None:
        self.total_requests += 1
        self.failed_requests += 1
        self.last_used = time.time()
        self.last_error = error_msg

    @property
    def masked_key(self) -> str:
        k = self.api_key
        # If Cloudflare account_id:token, mask the token part
        if self.provider == "cloudflare" and ":" in k:
            acct, tok = k.split(":", 1)
            tok_mask = f"{tok[:5]}...{tok[-4:]}" if len(tok) > 9 else "***"
            return f"{acct[:6]}..:{tok_mask}"
        if len(k) <= 10:
            return "***"
        return f"{k[:6]}...{k[-4:]}"

    def to_dict(self) -> Dict[str, Any]:
        cooldown_remaining = max(0, int(self.cooldown_until - time.time())) if self.cooldown_until else 0
        return {
            "key_id": self.key_id,
            "provider": self.provider,
            "masked_key": self.masked_key,
            "status": self.status,
            "supports_vision": self.supports_vision,
            "in_flight": self.in_flight,
            "cooldown_remaining_sec": cooldown_remaining,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "daily_requests": self.daily_requests,
            "rpm_current": len([t for t in self.recent_timestamps if (time.time() - t) < 60.0]),
            "tokens_used": self.tokens_used,
            "last_model": self.last_model or "-",
            "last_used": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.last_used)) if self.last_used else "Never",
            "last_error": self.last_error or "",
        }


class MultiKeyRotator:
    def __init__(
        self,
        storage_path: str = "data/keys.json",
        telemetry: Optional[LiveTelemetry] = None,
    ):
        self.storage_path = storage_path
        self.telemetry = telemetry or shared_telemetry
        self._lock = threading.Lock()
        self.keys: List[KeyRecord] = []
        self.discovered_models: Dict[str, Dict[str, List[str]]] = {}
        self.provider_settings: Dict[str, Dict[str, Any]] = {}
        self.provider_perf: Dict[str, Dict[str, Any]] = {}
        self.model_health: Dict[str, Dict[str, Any]] = {}
        self._probed_providers: set = set()
        self.default_cloudflare_account_id: str = ""
        self._http_client = (
            httpx.Client(timeout=55.0, limits=httpx.Limits(max_connections=80, max_keepalive_connections=40))
            if HAS_HTTPX
            else None
        )
        self._load_keys()

    def get_provider_limits(self, provider: str) -> Tuple[int, int]:
        cfg = PROVIDER_CONFIGS.get(provider, {})
        ps = self.provider_settings.get(provider, {})
        rpm = int(ps.get("rpm_limit") or cfg.get("rpm_limit") or 20)
        rpd = int(ps.get("rpd_limit") or cfg.get("rpd_limit") or 500)
        return rpm, rpd

    def update_provider_setting(
        self,
        provider: str,
        selected_model: Optional[str] = None,
        rpm_limit: Optional[int] = None,
        rpd_limit: Optional[int] = None,
    ) -> None:
        prov = provider.lower().strip()
        with self._lock:
            entry = self.provider_settings.setdefault(prov, {})
            if selected_model is not None:
                entry["selected_model"] = selected_model.strip()
            if rpm_limit is not None:
                entry["rpm_limit"] = max(1, int(rpm_limit))
            if rpd_limit is not None:
                entry["rpd_limit"] = max(1, int(rpd_limit))
            self._save_keys_unlocked()

    def get_all_provider_configs(self) -> List[Dict[str, Any]]:
        """Returns selectable models + RPM/RPD limits + key counts per provider for UI display."""
        with self._lock:
            rows = []
            for pid, cfg in PROVIDER_CONFIGS.items():
                ps = self.provider_settings.get(pid, {})
                disc = self.discovered_models.get(pid, {})
                choices = []
                for m in (
                    [ps.get("selected_model")]
                    + list(disc.get("vision", []))
                    + list(cfg.get("vision_models", []))
                ):
                    if m and m not in choices:
                        choices.append(m)
                rpm, rpd = self.get_provider_limits(pid)
                key_cnt = sum(1 for k in self.keys if k.provider == pid)
                active_cnt = sum(1 for k in self.keys if k.provider == pid and k.status == "active")
                rows.append(
                    {
                        "provider": pid,
                        "display_name": cfg.get("display_name", pid.upper()),
                        "selected_model": ps.get("selected_model") or (choices[0] if choices else ""),
                        "model_choices": choices,
                        "rpm_limit": rpm,
                        "rpd_limit": rpd,
                        "total_keys": key_cnt,
                        "active_keys": active_cnt,
                    }
                )
            return rows

    @staticmethod
    def detect_provider_by_prefix(key: str, fallback_sk_provider: str = "infron") -> str:
        k = key.strip()
        if k.startswith(("AIza", "AQ.")):
            return "gemini"
        if k.startswith("nvapi-"):
            return "nvidia"
        if k.startswith("ek-"):
            return "electronhub"
        if k.startswith("sk-orca-"):
            return "orcarouter"
        if k.startswith("hf_"):
            return "huggingface"
        if k.startswith("gsk_"):
            return "groq"
        if k.startswith("sk-or-"):
            return "openrouter"
        if k.startswith("sk-numes-"):
            return "numes"
        if k.startswith("rqsty-sk-"):
            return "requesty"
        if k.startswith("coa_"):
            return "coarena"
        if k.startswith("thk_"):
            return "tokenharbor"
        if k.startswith(("cfut_", "cfat_")) or re.match(r"^[0-9a-f]{32}:", k, re.I):
            return "cloudflare"
        if re.match(r"^[0-9a-f]{32}\.[A-Za-z0-9_-]{8,}$", k, re.I):
            return "ollama" if fallback_sk_provider == "ollama" else "zhipu"
        if k.startswith("csk-"):
            return "cerebras"
        if k.startswith("mstrl_"):
            return "mistral"
        if k.startswith("sk-bl-"):
            return "bazaarlink"
        if k.startswith("sk-"):
            return fallback_sk_provider
        if fallback_sk_provider in PROVIDER_CONFIGS and re.match(r"^[A-Za-z0-9_.-]{24,}$", k):
            return fallback_sk_provider
        return "openrouter"

    @staticmethod
    def _is_likely_api_key(token: str) -> bool:
        t = token.strip()
        if len(t) < 16 or " " in t:
            return False
        if t.startswith(("http://", "https://", "curl", "-", "{", "}", "[", "]", "#")):
            return False
        known_prefixes = (
            "AIza", "AQ.", "nvapi-", "ek-", "sk-orca-", "hf_",
            "gsk_", "sk-", "rqsty-", "coa_", "thk_", "cfut_", "cfat_", "csk-", "mstrl_",
        )
        if t.startswith(known_prefixes):
            return True
        if re.match(r"^[0-9a-f]{32}\.[A-Za-z0-9_-]{8,}$", t, re.I):
            return True
        # account_id:token format
        if ":" in t and len(t.split(":", 1)[1]) >= 16:
            return True
        return False

    def _resolve_endpoint_and_auth(self, key_record: KeyRecord) -> Tuple[str, str]:
        """Returns (base_url, bearer_token) for a given KeyRecord."""
        cfg = PROVIDER_CONFIGS.get(key_record.provider, PROVIDER_CONFIGS["openrouter"])
        raw_key = key_record.api_key

        if key_record.provider == "cloudflare":
            if ":" in raw_key:
                account_id, token = raw_key.split(":", 1)
            else:
                account_id = self.default_cloudflare_account_id
                token = raw_key
            if not account_id:
                raise ValueError(
                    "Cloudflare key requires 'account_id:api_token' format or Default Cloudflare Account ID set."
                )
            base_url = cfg["base_url_template"].format(account_id=account_id.strip())
            return base_url.rstrip("/"), token.strip()

        return cfg["base_url"].rstrip("/"), raw_key

    def add_key(self, provider: str, api_key: str, supports_vision: Optional[bool] = None) -> KeyRecord:
        with self._lock:
            return self._add_key_unlocked(provider, api_key, supports_vision)

    def _add_key_unlocked(
        self, provider: str, api_key: str, supports_vision: Optional[bool] = None
    ) -> KeyRecord:
        provider = provider.lower().strip()
        api_key = api_key.strip()
        if not api_key:
            raise ValueError("API key cannot be empty.")

        # Normalize Cloudflare token if default account_id is available
        if provider == "cloudflare" and ":" not in api_key and self.default_cloudflare_account_id:
            api_key = f"{self.default_cloudflare_account_id}:{api_key}"

        for k in self.keys:
            if k.api_key == api_key and k.provider == provider:
                return k

        cfg = PROVIDER_CONFIGS.get(provider, {})
        vision = supports_vision if supports_vision is not None else cfg.get("supports_vision", True)
        key_id = f"{provider}_{len(self.keys) + 1}_{int(time.time() * 1000) % 10000}"
        rec = KeyRecord(key_id=key_id, provider=provider, api_key=api_key, supports_vision=vision)
        self.keys.append(rec)
        self._save_keys_unlocked()
        return rec

    def bulk_import_keys(
        self,
        raw_text: str,
        default_cf_account_id: str = "",
        generic_sk_provider: str = "infron",
    ) -> int:
        """
        Intelligently parses bulk keys from multi-line text, mixed pastes, URLs, or provider:key lines.
        """
        added_count = 0
        lines = raw_text.strip().splitlines()
        context_provider: Optional[str] = None
        cf_account_id = default_cf_account_id.strip() or self.default_cloudflare_account_id
        expecting_cf_account_next = False

        with self._lock:
            if cf_account_id:
                self.default_cloudflare_account_id = cf_account_id

            for raw_line in lines:
                line = raw_line.strip().strip('"').strip("'").rstrip(",")
                if not line:
                    continue

                # Extract provider hints from headers/comments/URLs (e.g. '#nvidia', '# [z.ai](...)', 'siliconflow', '# ollma')
                if line.startswith("#") or (len(line) < 40 and not self._is_likely_api_key(line) and ":" not in line):
                    low_hdr = line.lstrip("#").strip().lower()
                    if "ollma" in low_hdr or "ollama" in low_hdr:
                        context_provider = "ollama"
                    else:
                        for domain, pname in URL_PROVIDER_HINTS.items():
                            if domain in low_hdr:
                                context_provider = pname
                                break
                        else:
                            for pid in PROVIDER_CONFIGS:
                                if re.search(rf"(?<![a-z0-9]){re.escape(pid)}(?![a-z0-9])", low_hdr):
                                    context_provider = pid
                                    break
                    if line.startswith("#") or not self._is_likely_api_key(line):
                        continue

                # Ignore curl command noise except extracting cfut_ or account_id hints
                if line.lower().startswith(("curl ", "-h ", "--header")):
                    cf_url_match = re.search(r"dash\.cloudflare\.com/([0-9a-f]{32})", line, re.I)
                    if cf_url_match:
                        cf_account_id = cf_url_match.group(1)
                        self.default_cloudflare_account_id = cf_account_id
                    continue

                # Check if line declares a Cloudflare Account ID header
                if line.lower() in ("account id", "account_id", "cloudflare account id"):
                    expecting_cf_account_next = True
                    continue

                if expecting_cf_account_next and re.match(r"^[0-9a-f]{32}$", line, re.I):
                    cf_account_id = line
                    self.default_cloudflare_account_id = cf_account_id
                    expecting_cf_account_next = False
                    continue
                expecting_cf_account_next = False

                # Detect URL context lines (e.g. https://infron.ai/onboarding)
                if line.startswith(("http://", "https://")):
                    lower_url = line.lower()
                    for domain, pname in URL_PROVIDER_HINTS.items():
                        if domain in lower_url:
                            context_provider = pname
                            break
                    cf_match = re.search(r"dash\.cloudflare\.com/([0-9a-f]{32})", line, re.I)
                    if cf_match:
                        cf_account_id = cf_match.group(1)
                        self.default_cloudflare_account_id = cf_account_id
                    continue

                # Detect explicit "provider:key" or "cloudflare:account_id:token"
                provider: Optional[str] = None
                key: Optional[str] = None

                if ":" in line:
                    first, rest = line.split(":", 1)
                    first_clean = first.strip().lower()
                    if first_clean in PROVIDER_CONFIGS:
                        provider = first_clean
                        key = rest.strip()
                    elif re.match(r"^[0-9a-f]{32}$", first.strip(), re.I):
                        provider = "cloudflare"
                        key = line
                if not key:
                    is_key = self._is_likely_api_key(line) or bool(
                        context_provider and re.match(r"^[A-Za-z0-9_.-]{24,}$", line)
                    )
                    if not is_key:
                        continue
                    key = line
                    # Prefix detection takes priority over URL context unless generic sk-
                    detected = self.detect_provider_by_prefix(key, fallback_sk_provider=context_provider or generic_sk_provider)
                    provider = detected

                if provider == "cloudflare" and ":" not in key:
                    if cf_account_id:
                        key = f"{cf_account_id}:{key}"
                    else:
                        logger.warning("Skipping Cloudflare token without Account ID")
                        continue

                if provider and key:
                    exists = any(k.api_key == key and k.provider == provider for k in self.keys)
                    if not exists:
                        self._add_key_unlocked(provider=provider, api_key=key)
                        added_count += 1

            self._save_keys_unlocked()
        return added_count

    def _get_candidate_models(self, provider: str, require_vision: bool, override_model: Optional[str] = None) -> List[str]:
        if override_model:
            return [override_model]

        cfg = PROVIDER_CONFIGS.get(provider, PROVIDER_CONFIGS["openrouter"])
        discovered = self.discovered_models.get(provider, {})
        ps = self.provider_settings.get(provider, {})
        user_selected = ps.get("selected_model")

        if require_vision:
            models = ([user_selected] if user_selected else []) + list(cfg.get("vision_models", [])) + list(discovered.get("vision", []))
        else:
            models = ([user_selected] if user_selected else []) + list(cfg.get("text_models", [])) + list(discovered.get("text", []))

        # Deduplicate while preserving order, placing quarantined/unhealthy models at the end
        now = time.time()
        seen = set()
        healthy: List[str] = []
        quarantined: List[str] = []
        with self._lock:
            for m in models:
                if not m or m in seen:
                    continue
                seen.add(m)
                mh = self.model_health.get(f"{provider}::{m}")
                if mh and float(mh.get("unhealthy_until") or 0) > now:
                    quarantined.append(m)
                else:
                    healthy.append(m)
        return (healthy + quarantined) or ["gpt-4o-mini"]

    def _http_get_json(self, url: str, headers: Dict[str, str], timeout: float = 15.0) -> Tuple[int, Any, str]:
        if HAS_HTTPX and self._http_client is not None:
            resp = self._http_client.get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                return 200, resp.json(), ""
            return resp.status_code, None, resp.text
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8")), ""
        except urllib.error.HTTPError as he:
            return he.code, None, he.read().decode("utf-8", errors="replace")

    def _http_post_json(
        self, url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float = 55.0
    ) -> Tuple[int, Any, str, Optional[float]]:
        if HAS_HTTPX and self._http_client is not None:
            resp = self._http_client.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return 200, resp.json(), "", None
            body = resp.text
            return resp.status_code, None, body, _extract_retry_after_seconds(resp.headers, body)
        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=req_data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8")), "", None
        except urllib.error.HTTPError as he:
            body = he.read().decode("utf-8", errors="replace")
            return he.code, None, body, _extract_retry_after_seconds(he.headers, body)

    def probe_provider_models(self, key_record: KeyRecord) -> Dict[str, Any]:
        """
        Tests key connectivity against the provider's /models endpoint and caches
        discovered vision/free models.
        """
        try:
            base_url, token = self._resolve_endpoint_and_auth(key_record)
            headers = {
                "Authorization": f"Bearer {token}",
                "User-Agent": DEFAULT_USER_AGENT,
            }
            if key_record.provider == "cloudflare":
                acct_id = key_record.api_key.split(":", 1)[0]
                models_url = f"https://api.cloudflare.com/client/v4/accounts/{acct_id}/ai/models/search?per_page=50"
            else:
                models_url = f"{base_url}/models"

            status, data, err = self._http_get_json(models_url, headers, timeout=15.0)
            if status != 200 or not data:
                return {"ok": False, "status": status, "error": err[:200], "vision_models": [], "text_models": []}

            raw_items = data.get("data") or data.get("result") or []
            vision_found: List[str] = []
            text_found: List[str] = []

            for item in raw_items:
                mid = item.get("id") or item.get("name") or ""
                if not mid:
                    continue
                mid_l = mid.lower()
                if any(
                    bad in mid_l
                    for bad in (
                        "embed", "-tts", "tts-", "imagen", "-image", "image-gen",
                        "lyria", "nano-banana", "guard", "rerank", "whisper",
                        "moderation", "aqa", "veo", "music",
                    )
                ):
                    continue
                arch = item.get("architecture") or {}
                modalities = arch.get("input_modalities") or []
                is_vision = (
                    "image" in modalities
                    or any(kw in mid.lower() for kw in VISION_NAME_KEYWORDS)
                )
                pricing = item.get("pricing") or {}
                is_zero_cost = (
                    str(pricing.get("prompt", "")).strip() in ("0", "0.0")
                    and str(pricing.get("completion", "")).strip() in ("0", "0.0")
                )
                is_free = ":free" in mid.lower() or "free" in mid.lower() or is_zero_cost
                if is_vision:
                    if is_free:
                        vision_found.insert(0, mid)
                    else:
                        vision_found.append(mid)
                else:
                    if is_free:
                        text_found.insert(0, mid)
                    else:
                        text_found.append(mid)

            with self._lock:
                self.discovered_models[key_record.provider] = {
                    "vision": vision_found[:12],
                    "text": text_found[:12],
                }
                if key_record.status == "disabled":
                    key_record.status = "active"
                    key_record.last_error = None
                self._save_keys_unlocked()

            return {
                "ok": True,
                "status": 200,
                "total_models": len(raw_items),
                "vision_models": vision_found[:8],
                "text_models": text_found[:8],
            }
        except Exception as e:
            return {"ok": False, "status": 0, "error": str(e), "vision_models": [], "text_models": []}

    def health_check_providers(self) -> List[Dict[str, Any]]:
        """Probes one active/testable key per provider and returns health + discovered models."""
        seen_providers = set()
        results = []
        with self._lock:
            sample_keys = []
            for k in self.keys:
                if k.provider not in seen_providers:
                    seen_providers.add(k.provider)
                    sample_keys.append(k)

        for k in sample_keys:
            res = self.probe_provider_models(k)
            results.append(
                {
                    "provider": k.provider.upper(),
                    "sample_key": k.masked_key,
                    "reachable": res["ok"],
                    "status": res["status"],
                    "vision_models": ", ".join(res.get("vision_models", [])[:3]) or "(using defaults)",
                    "error": res.get("error", ""),
                }
            )
        return results

    def _record_provider_event_unlocked(
        self,
        provider: str,
        http_ok: Optional[bool] = None,
        rate_limited: bool = False,
        timed_out: bool = False,
        latency_sec: Optional[float] = None,
    ) -> None:
        p = self.provider_perf.setdefault(
            provider,
            {"requests": 0, "http_ok": 0, "json_ok": 0, "json_fail": 0, "rate_limits": 0, "timeouts": 0, "ema_latency": 0.0},
        )
        p["requests"] = int(p.get("requests", 0)) + 1
        if http_ok:
            p["http_ok"] = int(p.get("http_ok", 0)) + 1
        if rate_limited:
            p["rate_limits"] = int(p.get("rate_limits", 0)) + 1
        if timed_out:
            p["timeouts"] = int(p.get("timeouts", 0)) + 1
        if latency_sec and latency_sec > 0:
            prev = float(p.get("ema_latency") or 0.0)
            p["ema_latency"] = latency_sec if prev <= 0 else (0.75 * prev + 0.25 * latency_sec)

    def _mark_model_health_unlocked(
        self,
        provider: str,
        model: str,
        healthy: bool,
        cooldown_seconds: int = 1800,
        reason: str = "",
    ) -> None:
        if not model:
            return
        mkey = f"{provider}::{model}"
        entry = self.model_health.setdefault(mkey, {"ok": 0, "fail": 0, "unhealthy_until": 0.0, "last_reason": ""})
        if healthy:
            entry["ok"] = int(entry.get("ok", 0)) + 1
            entry["unhealthy_until"] = 0.0
            entry["last_reason"] = ""
        else:
            entry["fail"] = int(entry.get("fail", 0)) + 1
            entry["unhealthy_until"] = time.time() + cooldown_seconds
            entry["last_reason"] = reason[:100]

    def report_quality_outcome(
        self,
        provider: str,
        model: str,
        valid_json: bool,
        key_id: Optional[str] = None,
        latency_sec: Optional[float] = None,
    ) -> None:
        """Feeds downstream JSON validity & total parse latency back into provider/model scheduling scores."""
        if not provider:
            return
        with self._lock:
            p = self.provider_perf.setdefault(
                provider,
                {"requests": 0, "http_ok": 0, "json_ok": 0, "json_fail": 0, "rate_limits": 0, "timeouts": 0, "ema_latency": 0.0},
            )
            if valid_json:
                p["json_ok"] = int(p.get("json_ok", 0)) + 1
                if model:
                    self._mark_model_health_unlocked(provider, model, healthy=True)
            else:
                p["json_fail"] = int(p.get("json_fail", 0)) + 1
                if model:
                    mkey = f"{provider}::{model}"
                    mh = self.model_health.setdefault(mkey, {"ok": 0, "fail": 0, "unhealthy_until": 0.0, "last_reason": ""})
                    mh["fail"] = int(mh.get("fail", 0)) + 1
                    ok_cnt = int(mh.get("ok", 0))
                    fail_cnt = int(mh.get("fail", 0))
                    if fail_cnt >= 3 and (ok_cnt / max(1, ok_cnt + fail_cnt)) < 0.45:
                        mh["unhealthy_until"] = time.time() + 900
                        mh["last_reason"] = "Repeated invalid JSON"
            if latency_sec and latency_sec > 0:
                prev = float(p.get("ema_latency") or 0.0)
                p["ema_latency"] = latency_sec if prev <= 0 else (0.75 * prev + 0.25 * latency_sec)
            self._save_keys_unlocked()

    def _compute_provider_score_unlocked(self, provider: str) -> float:
        p = self.provider_perf.get(provider) or {}
        reqs = int(p.get("requests", 0))
        http_ok = int(p.get("http_ok", 0))
        json_ok = int(p.get("json_ok", 0))
        json_fail = int(p.get("json_fail", 0))
        rate_limits = int(p.get("rate_limits", 0))
        timeouts = int(p.get("timeouts", 0))
        ema_lat = float(p.get("ema_latency") or 18.0)

        # Smoothed priors so untested providers start neutral (~0.80 success, ~0.90 JSON)
        success_rate = (http_ok + 4.0) / (reqs + 5.0)
        json_total = json_ok + json_fail
        json_rate = (json_ok + 4.5) / (json_total + 5.0)
        speed_factor = 18.0 / max(4.0, ema_lat)
        penalty_ratio = (rate_limits + 1.5 * timeouts) / max(5.0, reqs + 5.0)
        stability = 1.0 / (1.0 + 3.0 * penalty_ratio)

        # Slight early exploration boost for untested healthy providers (< 3 calls)
        explore_bonus = 1.15 if reqs < 3 else 1.0
        return round(success_rate * json_rate * speed_factor * stability * explore_bonus, 4)

    def select_next_key(
        self,
        require_vision: bool = False,
        preferred_provider: Optional[str] = None,
        exclude_key_ids: Optional[set] = None,
        exclude_providers: Optional[set] = None,
    ) -> Optional[KeyRecord]:
        """
        Two-stage performance scheduler:
        Stage 1: Ranks providers by live latency, JSON validity, success rate & 429 stability
                 (with ~12% controlled exploration + preference for cool-idle key pools).
        Stage 2: Picks the coolest, least-loaded key inside that provider pool.
        """
        with self._lock:
            now = time.time()
            for k in self.keys:
                k.maybe_recover(now)

            candidates: List[KeyRecord] = []
            for k in self.keys:
                if exclude_key_ids and k.key_id in exclude_key_ids:
                    continue
                if not k.is_available(require_vision=require_vision):
                    continue
                rpm_lim, rpd_lim = self.get_provider_limits(k.provider)
                ok, _ = k.prune_and_check_limits(rpm_lim, rpd_lim)
                if ok:
                    candidates.append(k)

            if not candidates:
                return None

            if preferred_provider:
                pref_candidates = [k for k in candidates if k.provider.lower() == preferred_provider.lower()]
                if pref_candidates:
                    candidates = pref_candidates
            elif exclude_providers:
                non_excl = [k for k in candidates if k.provider not in exclude_providers]
                if non_excl:
                    candidates = non_excl

            # Group candidate keys by provider for Level-1 Provider Selection
            by_prov: Dict[str, List[KeyRecord]] = {}
            for k in candidates:
                by_prov.setdefault(k.provider, []).append(k)

            if len(by_prov) == 1:
                chosen_pool = next(iter(by_prov.values()))
            else:
                scored_provs = []
                for prov, plist in by_prov.items():
                    has_cool_idle = any(k.in_flight == 0 and now >= k.next_ready_at for k in plist)
                    has_idle = any(k.in_flight == 0 for k in plist)
                    score = self._compute_provider_score_unlocked(prov)
                    scored_provs.append((has_cool_idle, has_idle, score, prov, plist))

                scored_provs.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                # Prefer pools with ready cool-idle keys; explore other healthy providers ~12% of the time
                top_tier = [item for item in scored_provs if item[0] == scored_provs[0][0] and item[1] == scored_provs[0][1]]
                if len(top_tier) > 1 and random.random() < 0.12:
                    chosen_pool = random.choice(top_tier[1:])[4]
                else:
                    chosen_pool = scored_provs[0][4]

            # Level-2 Key Selection: keep keys cool via in_flight=0, next_ready_at pacing, least RPM & fewest 429s
            chosen_pool.sort(
                key=lambda k: (
                    k.in_flight,
                    0.0 if now >= k.next_ready_at else (k.next_ready_at - now),
                    len(k.recent_timestamps),
                    k.consecutive_429,
                    k.total_requests,
                    k.last_used or 0.0,
                )
            )
            chosen = chosen_pool[0]
            rpm_lim, _ = self.get_provider_limits(chosen.provider)
            chosen.in_flight += 1
            chosen.record_dispatch(rpm_limit=rpm_lim)
            return chosen

    def get_soonest_cooldown_wait(self, require_vision: bool = False) -> Optional[float]:
        """Returns seconds until the soonest temporary RPM cooldown key recovers, or None if none are in cooldown."""
        with self._lock:
            now = time.time()
            waits = []
            for k in self.keys:
                if require_vision and not k.supports_vision:
                    continue
                if k.status == "cooldown" and k.cooldown_until:
                    waits.append(max(1.0, k.cooldown_until - now))
            return min(waits) if waits else None

    @staticmethod
    def _normalize_messages_for_provider(provider: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensures message format matches provider constraints (Cloudflare text roles, Groq max-3-images cap)."""
        if provider == "cloudflare":
            normalized = []
            for m in messages:
                content = m.get("content")
                if m.get("role") != "user" and isinstance(content, list):
                    text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                    normalized.append({**m, "content": "\n".join(text_parts)})
                else:
                    normalized.append(m)
            return normalized

        if provider == "groq":
            # Groq qwen/qwen3.8-27b caps at max 3 images per request; downsample image parts evenly
            normalized = []
            for m in messages:
                content = m.get("content")
                if isinstance(content, list):
                    img_indices = [idx for idx, p in enumerate(content) if isinstance(p, dict) and p.get("type") == "image_url"]
                    if len(img_indices) > 3:
                        step = (len(img_indices) - 1) / 2.0
                        keep_imgs = {img_indices[round(i * step)] for i in range(3)}
                        new_content = [
                            p for idx, p in enumerate(content)
                            if not (isinstance(p, dict) and p.get("type") == "image_url") or idx in keep_imgs
                        ]
                        normalized.append({**m, "content": new_content})
                    else:
                        normalized.append(m)
                else:
                    normalized.append(m)
            return normalized

        return messages

    def execute_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        require_vision: bool = False,
        preferred_provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_format: Optional[Dict[str, Any]] = None,
        max_rotation_attempts: int = 16,
        task_label: str = "chat",
        exclude_providers: Optional[set] = None,
    ) -> Dict[str, Any]:
        """
        Dispatches request through performance-weighted two-level provider + key rotation.
        Preserves session context across 429/quota retries and caches model health.
        """
        attempts = 0
        tried_keys = set()
        last_error_details = ""
        task_id = f"{task_label}_{uuid.uuid4().hex[:6]}"
        last_provider = preferred_provider or "auto"
        last_masked = "-"
        last_model = model or "-"

        while attempts < max_rotation_attempts:
            key_record = self.select_next_key(
                require_vision=require_vision,
                preferred_provider=preferred_provider,
                exclude_key_ids=tried_keys,
                exclude_providers=exclude_providers,
            )
            if not key_record:
                if preferred_provider:
                    preferred_provider = None
                    continue
                # Check if any keys are temporarily in RPM cooldown (wait and reuse after the minute passes!)
                soonest = self.get_soonest_cooldown_wait(require_vision=require_vision)
                if soonest is not None and soonest <= 65.0 and attempts < max_rotation_attempts:
                    sleep_s = min(65.0, soonest + 0.5)
                    self.telemetry.log_event(
                        "INFO",
                        task_label,
                        "ROTATOR",
                        "-",
                        "-",
                        f"All keys pacing RPM limit; waiting {sleep_s:.1f}s for cooldown recovery...",
                    )
                    time.sleep(sleep_s)
                    tried_keys.clear()
                    continue
                if tried_keys:
                    # All keys tried once in this loop
                    break
                raise RuntimeError(
                    f"All available keys ({len(self.keys)}) are currently exhausted or on cooldown. "
                    f"Last error: {last_error_details}"
                )

            tried_keys.add(key_record.key_id)
            attempts += 1
            last_provider = key_record.provider
            last_masked = key_record.masked_key

            try:
                base_url, bearer_token = self._resolve_endpoint_and_auth(key_record)
            except Exception as cfg_err:
                with self._lock:
                    key_record.in_flight = max(0, key_record.in_flight - 1)
                    key_record.status = "disabled"
                    key_record.last_error = str(cfg_err)
                    self._save_keys_unlocked()
                last_error_details = str(cfg_err)
                continue

            endpoint_url = f"{base_url}/chat/completions"
            provider_cfg = PROVIDER_CONFIGS.get(key_record.provider, PROVIDER_CONFIGS["openrouter"])
            rpm_lim, _ = self.get_provider_limits(key_record.provider)

            # Lazy one-time model discovery per provider so aggregators use real live model IDs
            should_probe = False
            with self._lock:
                if (
                    not model
                    and key_record.provider not in self._probed_providers
                    and key_record.provider not in self.discovered_models
                ):
                    self._probed_providers.add(key_record.provider)
                    should_probe = True
            if should_probe:
                self.probe_provider_models(key_record)

            candidate_models = self._get_candidate_models(key_record.provider, require_vision, override_model=model)
            norm_messages = self._normalize_messages_for_provider(key_record.provider, messages)

            headers = {
                "Authorization": f"Bearer {bearer_token}",
                "Content-Type": "application/json",
                "User-Agent": DEFAULT_USER_AGENT,
            }
            if key_record.provider == "openrouter":
                headers["HTTP-Referer"] = "https://github.com/romitvaghani719-beep/llmapiworld"
                headers["X-Title"] = "Hermes-Garment-Agent"

            try:
                key_rotated = False
                last_status_code = 0
                try_models = candidate_models[:3]
                for model_idx, target_model in enumerate(try_models):
                    if model_idx > 0:
                        with self._lock:
                            key_record.record_dispatch(rpm_limit=rpm_lim)
                    last_model = target_model
                    self.telemetry.start_task(
                        task_id=task_id,
                        pack_id=task_label,
                        provider=key_record.provider,
                        masked_key=key_record.masked_key,
                        model=target_model,
                        attempt=attempts,
                    )

                    payload: Dict[str, Any] = {
                        "model": target_model,
                        "messages": norm_messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if response_format:
                        payload["response_format"] = response_format

                    logger.debug(
                        f"[{task_label}] Dispatching to [{key_record.provider}:{key_record.masked_key}] model='{target_model}'"
                    )
                    t_req = time.monotonic()
                    status_code, data, error_body, retry_after_sec = self._http_post_json(
                        endpoint_url, headers, payload, timeout=55.0
                    )
                    req_latency = time.monotonic() - t_req
                    last_status_code = status_code

                    if status_code == 200 and data is not None:
                        choices = data.get("choices") or []
                        msg_obj = choices[0].get("message") or {} if choices else {}
                        raw_content = msg_obj.get("content") or ""
                        if not raw_content:
                            reasoning_txt = msg_obj.get("reasoning_content") or ""
                            if "{" in reasoning_txt and "}" in reasoning_txt:
                                raw_content = reasoning_txt
                            elif (model_idx + 1) < len(try_models):
                                with self._lock:
                                    self._mark_model_health_unlocked(
                                        key_record.provider, target_model, False, cooldown_seconds=600, reason="Reasoning-only empty content"
                                    )
                                continue
                            else:
                                raw_content = reasoning_txt

                        usage = data.get("usage") or {}
                        total_tokens = int(usage.get("total_tokens") or 0)
                        with self._lock:
                            key_record.mark_success(model_name=target_model, tokens=total_tokens, latency_sec=req_latency)
                            self._record_provider_event_unlocked(
                                key_record.provider, http_ok=True, latency_sec=req_latency
                            )
                            self._mark_model_health_unlocked(key_record.provider, target_model, healthy=True)
                            self._save_keys_unlocked()

                        self.telemetry.finish_task(
                            task_id=task_id,
                            success=True,
                            provider=key_record.provider,
                            masked_key=key_record.masked_key,
                            model=target_model,
                            message=f"Completed ({total_tokens} tokens, {req_latency:.1f}s)",
                        )
                        return {
                            "content": raw_content,
                            "key_record": key_record.to_dict(),
                            "model": target_model,
                            "latency_sec": round(req_latency, 2),
                            "raw_response": data,
                            "attempts_used": attempts,
                        }

                    last_error_details = _summarize_http_error(status_code, error_body)
                    logger.debug(
                        f"[{task_label}] {key_record.provider} ({target_model}) -> {last_error_details}"
                    )

                    if status_code == 429:
                        is_daily = any(
                            marker in error_body.lower()
                            for marker in ("quotafailure", "perday", "daily limit", "daily free allocation", "exhausted")
                        )
                        with self._lock:
                            self._record_provider_event_unlocked(key_record.provider, http_ok=False, rate_limited=True)
                            if is_daily:
                                key_record.mark_exhausted(reason=f"Daily Quota Exceeded ({status_code})")
                                msg = "Daily quota exhausted -> Rotating key"
                            else:
                                base_cd = max(
                                    int(retry_after_sec or 0),
                                    int(provider_cfg.get("cooldown_rpm_seconds", 60)),
                                )
                                key_record.mark_cooldown(base_cd, reason="Rate Limit 429", is_rate_limit=True)
                                msg = f"429 cooldown ({key_record.last_error}) -> Rotating key"
                            self._save_keys_unlocked()
                        logger.warning(f"[{task_label}] {key_record.provider}:{key_record.masked_key} {msg}")
                        self.telemetry.update_task_status(task_id, "ROTATING", message=msg, level="WARN")
                        key_rotated = True
                        break

                    if status_code == 402:
                        if ":free" not in target_model.lower() and len(try_models) > (model_idx + 1):
                            with self._lock:
                                self._mark_model_health_unlocked(
                                    key_record.provider, target_model, False, cooldown_seconds=1800, reason="Paid model (402)"
                                )
                            self.telemetry.update_task_status(
                                task_id,
                                "MODEL_FALLBACK",
                                message=f"Model '{target_model}' requires credits (402), trying next model",
                                level="WARN",
                            )
                            continue
                        with self._lock:
                            self._record_provider_event_unlocked(key_record.provider, http_ok=False)
                            key_record.mark_exhausted("Credits/Balance exhausted (402)")
                            self._save_keys_unlocked()
                        self.telemetry.update_task_status(
                            task_id, "ROTATING", message="402 credits exhausted -> Rotating key", level="WARN"
                        )
                        key_rotated = True
                        break

                    if status_code in (401, 403):
                        err_lower = error_body.lower()
                        is_quota_err = any(w in err_lower for w in ("quota", "credit", "insufficient", "balance"))
                        is_bad_key = any(w in err_lower for w in ("invalid api key", "invalid_api_key", "revoked", "expired"))
                        if status_code == 403 and not is_quota_err and not is_bad_key and (model_idx + 1) < len(try_models):
                            with self._lock:
                                self._mark_model_health_unlocked(
                                    key_record.provider, target_model, False, cooldown_seconds=1800, reason="Model returned 403"
                                )
                            self.telemetry.update_task_status(
                                task_id,
                                "MODEL_FALLBACK",
                                message=f"Model '{target_model}' returned 403, trying next model",
                                level="WARN",
                            )
                            continue
                        with self._lock:
                            self._record_provider_event_unlocked(key_record.provider, http_ok=False)
                            if is_quota_err:
                                key_record.mark_exhausted("Quota or credits exhausted")
                                msg = "Credits/Quota exhausted -> Rotating key"
                            else:
                                key_record.status = "disabled"
                                key_record.failed_requests += 1
                                key_record.total_requests += 1
                                key_record.last_error = f"Auth error ({status_code})"
                                msg = f"Auth error {status_code} -> Rotating key"
                            self._save_keys_unlocked()
                        logger.warning(f"[{task_label}] {key_record.provider}:{key_record.masked_key} {msg}")
                        self.telemetry.update_task_status(task_id, "ROTATING", message=msg, level="WARN")
                        key_rotated = True
                        break

                    if status_code in (400, 404, 410, 422):
                        err_lower = error_body.lower()
                        if status_code in (404, 410) or any(
                            hint in err_lower
                            for hint in ("model", "not found", "unsupported", "image", "vision", "multimodal", "does not exist")
                        ):
                            with self._lock:
                                self._mark_model_health_unlocked(
                                    key_record.provider, target_model, False, cooldown_seconds=1800, reason=f"HTTP {status_code}"
                                )
                            self.telemetry.update_task_status(
                                task_id,
                                "MODEL_FALLBACK",
                                message=f"Model '{target_model}' rejected ({status_code}), trying next model",
                                level="WARN",
                            )
                            continue
                        with self._lock:
                            self._record_provider_event_unlocked(key_record.provider, http_ok=False)
                            key_record.mark_failure(last_error_details)
                            self._save_keys_unlocked()
                        key_rotated = True
                        break

                    if status_code >= 500:
                        if status_code in (502, 503, 524, 529) and (model_idx + 1) < len(try_models):
                            with self._lock:
                                self._mark_model_health_unlocked(
                                    key_record.provider, target_model, False, cooldown_seconds=180, reason=f"HTTP {status_code} overload"
                                )
                            self.telemetry.update_task_status(
                                task_id,
                                "MODEL_FALLBACK",
                                message=f"Model '{target_model}' returned {status_code}, trying next model",
                                level="WARN",
                            )
                            continue
                        with self._lock:
                            self._record_provider_event_unlocked(key_record.provider, http_ok=False)
                            key_record.mark_cooldown(int(retry_after_sec or 30), reason=f"Upstream error {status_code}")
                            self._save_keys_unlocked()
                        logger.warning(f"[{task_label}] {key_record.provider} {last_error_details} -> Rotating key")
                        self.telemetry.update_task_status(
                            task_id, "ROTATING", message=f"Server {status_code} -> Rotating key", level="WARN"
                        )
                        key_rotated = True
                        break

                if not key_rotated:
                    with self._lock:
                        self._record_provider_event_unlocked(key_record.provider, http_ok=False)
                        if last_status_code == 402:
                            key_record.mark_exhausted("No active plan / credits exhausted (402)")
                            msg = f"[{key_record.provider}:{key_record.masked_key}] EXHAUSTED (402 credits/plan)"
                        else:
                            key_record.mark_cooldown(1800, reason=f"No compatible model on {key_record.provider}")
                            msg = f"[{key_record.provider}:{key_record.masked_key}] COOLDOWN 30m: No compatible model"
                        self._save_keys_unlocked()
                    logger.warning(msg)

            except Exception as e:
                last_error_details = str(e)
                logger.warning(f"[{task_label}] Network timeout/error on {key_record.provider}:{key_record.masked_key} -> Rotating key")
                with self._lock:
                    self._record_provider_event_unlocked(key_record.provider, http_ok=False, timed_out=True)
                    key_record.mark_cooldown(30, reason=f"Connection error: {str(e)[:80]}")
                    self._save_keys_unlocked()
                self.telemetry.update_task_status(
                    task_id, "ROTATING", message=f"Network error -> Rotating key ({str(e)[:60]})", level="WARN"
                )
            finally:
                with self._lock:
                    key_record.in_flight = max(0, key_record.in_flight - 1)

        self.telemetry.finish_task(
            task_id=task_id,
            success=False,
            provider=last_provider,
            masked_key=last_masked,
            model=last_model,
            message=f"Failed after {attempts} attempts: {last_error_details[:120]}",
        )
        raise RuntimeError(f"Failed to complete request after {attempts} attempts. Last error: {last_error_details}")

    def reset_all_cooldowns(self) -> None:
        with self._lock:
            for k in self.keys:
                if k.status in ("cooldown", "exhausted", "disabled"):
                    k.status = "active"
                    k.cooldown_until = None
                    k.consecutive_429 = 0
                    k.next_ready_at = 0.0
                    k.last_error = None
            for mh in self.model_health.values():
                mh["unhealthy_until"] = 0.0
            self._save_keys_unlocked()

    def clear_all_keys(self) -> None:
        with self._lock:
            self.keys = []
            self._save_keys_unlocked()

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            total = len(self.keys)
            active = 0
            cooldown = 0
            exhausted = 0
            disabled = 0
            in_flight_total = 0
            total_tokens = 0
            by_provider: Dict[str, Dict[str, Any]] = {}

            for k in self.keys:
                k.maybe_recover(now)

                in_flight_total += k.in_flight
                total_tokens += k.tokens_used

                if k.status == "active":
                    active += 1
                elif k.status == "cooldown":
                    cooldown += 1
                elif k.status == "exhausted":
                    exhausted += 1
                elif k.status == "disabled":
                    disabled += 1

                prov = k.provider
                if prov not in by_provider:
                    perf = self.provider_perf.get(prov) or {}
                    j_ok = int(perf.get("json_ok", 0))
                    j_fail = int(perf.get("json_fail", 0))
                    j_tot = j_ok + j_fail
                    by_provider[prov] = {
                        "total": 0,
                        "active": 0,
                        "in_flight": 0,
                        "cooldown": 0,
                        "exhausted": 0,
                        "disabled": 0,
                        "total_requests": 0,
                        "successful_requests": 0,
                        "failed_requests": 0,
                        "tokens_used": 0,
                        "avg_latency_sec": round(float(perf.get("ema_latency") or 0.0), 1),
                        "json_success_pct": round((j_ok / j_tot * 100.0), 1) if j_tot > 0 else 100.0,
                        "score": self._compute_provider_score_unlocked(prov),
                    }
                p = by_provider[prov]
                p["total"] += 1
                p["in_flight"] += k.in_flight
                p["total_requests"] += k.total_requests
                p["successful_requests"] += k.successful_requests
                p["failed_requests"] += k.failed_requests
                p["tokens_used"] += k.tokens_used
                if k.status in p:
                    p[k.status] += 1

            return {
                "total_keys": total,
                "active_keys": active,
                "cooldown_keys": cooldown,
                "exhausted_keys": exhausted,
                "disabled_keys": disabled,
                "in_flight_total": in_flight_total,
                "total_tokens": total_tokens,
                "by_provider": by_provider,
                "discovered_models": dict(self.discovered_models),
                "keys_list": [k.to_dict() for k in self.keys],
            }

    def save_keys(self) -> None:
        with self._lock:
            self._save_keys_unlocked()

    def _save_keys_unlocked(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.storage_path) or ".", exist_ok=True)
            payload = {
                "default_cloudflare_account_id": self.default_cloudflare_account_id,
                "discovered_models": self.discovered_models,
                "provider_settings": self.provider_settings,
                "provider_perf": self.provider_perf,
                "model_health": self.model_health,
                "keys": [
                    {
                        "key_id": k.key_id,
                        "provider": k.provider,
                        "api_key": k.api_key,
                        "supports_vision": k.supports_vision,
                        "status": k.status,
                        "cooldown_until": k.cooldown_until,
                        "total_requests": k.total_requests,
                        "successful_requests": k.successful_requests,
                        "failed_requests": k.failed_requests,
                        "daily_requests": k.daily_requests,
                        "daily_reset_at": k.daily_reset_at,
                        "tokens_used": k.tokens_used,
                        "last_model": k.last_model,
                        "last_used": k.last_used,
                        "last_error": k.last_error,
                    }
                    for k in self.keys
                ],
            }
            tmp_path = f"{self.storage_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.storage_path)
        except Exception as e:
            logger.error(f"Failed to persist keys to {self.storage_path}: {e}")

    def _load_keys(self) -> None:
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                raw = json.load(f)

            # Support both legacy list format and dict format
            if isinstance(raw, list):
                items = raw
            else:
                self.default_cloudflare_account_id = raw.get("default_cloudflare_account_id", "")
                self.discovered_models = raw.get("discovered_models", {})
                self.provider_settings = raw.get("provider_settings", {})
                self.provider_perf = raw.get("provider_perf", {})
                self.model_health = raw.get("model_health", {})
                items = raw.get("keys", [])

            self.keys = []
            for item in items:
                rec = KeyRecord(
                    key_id=item["key_id"],
                    provider=item["provider"],
                    api_key=item["api_key"],
                    supports_vision=item.get("supports_vision", True),
                )
                rec.status = item.get("status", "active")
                rec.cooldown_until = item.get("cooldown_until")
                rec.total_requests = item.get("total_requests", 0)
                rec.successful_requests = item.get("successful_requests", 0)
                rec.failed_requests = item.get("failed_requests", 0)
                rec.daily_requests = item.get("daily_requests", 0)
                rec.daily_reset_at = item.get("daily_reset_at", time.time() + 86400)
                rec.tokens_used = item.get("tokens_used", 0)
                rec.last_model = item.get("last_model")
                rec.last_used = item.get("last_used")
                rec.last_error = item.get("last_error")
                self.keys.append(rec)
            logger.info(f"Loaded {len(self.keys)} keys from {self.storage_path}")
        except FileNotFoundError:
            self.keys = []
        except Exception as e:
            logger.warning(f"Could not load keys from {self.storage_path}: {e}")
            self.keys = []
