import time
import re
import json
import logging
import threading
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional, Tuple

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

logger = logging.getLogger("HermesRotator")
logging.basicConfig(level=logging.INFO)

# Standard provider configurations
PROVIDER_CONFIGS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_vision_model": "gemini-2.5-flash",
        "default_text_model": "gemini-2.5-flash",
        "supports_vision": True,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_vision_model": "llama-3.2-11b-vision-preview",
        "default_text_model": "llama-3.3-70b-versatile",
        "supports_vision": True,
        "cooldown_rpm_seconds": 65,
        "cooldown_daily_seconds": 86400,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_vision_model": "qwen/qwen-2.5-vl-72b-instruct:free",
        "default_text_model": "meta-llama/llama-3.3-70b-instruct:free",
        "supports_vision": True,
        "cooldown_rpm_seconds": 30,
        "cooldown_daily_seconds": 86400,
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "default_vision_model": None,
        "default_text_model": "llama3.1-70b",
        "supports_vision": False,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "default_vision_model": "pixtral-12b-2409",
        "default_text_model": "mistral-small-latest",
        "supports_vision": True,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "default_vision_model": "meta-llama/Llama-Vision-Free",
        "default_text_model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        "supports_vision": True,
        "cooldown_rpm_seconds": 60,
        "cooldown_daily_seconds": 86400,
    }
}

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
        self.in_flight = 0
        self.last_used: Optional[float] = None
        self.last_error: Optional[str] = None

    def is_available(self, require_vision: bool = False) -> bool:
        if self.status == "disabled" or self.status == "exhausted":
            return False
        if require_vision and not self.supports_vision:
            return False
        if self.status == "cooldown":
            if self.cooldown_until and time.time() >= self.cooldown_until:
                self.status = "active"
                self.cooldown_until = None
                return True
            return False
        return True

    def mark_cooldown(self, seconds: int, reason: str = "Rate Limit (RPM/TPM)"):
        self.status = "cooldown"
        self.cooldown_until = time.time() + seconds
        self.last_error = f"{reason} (cooldown {seconds}s)"
        logger.warning(f"Key [{self.provider}:{self.masked_key}] marked COOLDOWN for {seconds}s: {reason}")

    def mark_exhausted(self, reason: str = "Daily Quota Depleted"):
        self.status = "exhausted"
        self.cooldown_until = time.time() + 86400
        self.last_error = reason
        logger.error(f"Key [{self.provider}:{self.masked_key}] marked EXHAUSTED: {reason}")

    def mark_success(self):
        self.status = "active"
        self.cooldown_until = None
        self.total_requests += 1
        self.successful_requests += 1
        self.last_used = time.time()
        self.last_error = None

    def mark_failure(self, error_msg: str):
        self.total_requests += 1
        self.failed_requests += 1
        self.last_used = time.time()
        self.last_error = error_msg

    @property
    def masked_key(self) -> str:
        k = self.api_key
        if len(k) <= 8:
            return "***"
        return f"{k[:4]}...{k[-4:]}"

    def to_dict(self) -> Dict[str, Any]:
        cooldown_remaining = max(0, int(self.cooldown_until - time.time())) if self.cooldown_until else 0
        return {
            "key_id": self.key_id,
            "provider": self.provider,
            "masked_key": self.masked_key,
            "status": self.status,
            "supports_vision": self.supports_vision,
            "cooldown_remaining_sec": cooldown_remaining,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "last_used": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.last_used)) if self.last_used else "Never",
            "last_error": self.last_error or ""
        }

class MultiKeyRotator:
    def __init__(self, storage_path: str = "data/keys.json"):
        self.storage_path = storage_path
        self._lock = threading.Lock()
        self.keys: List[KeyRecord] = []
        self._load_keys()

    def add_key(self, provider: str, api_key: str, supports_vision: Optional[bool] = None) -> KeyRecord:
        with self._lock:
            provider = provider.lower().strip()
            api_key = api_key.strip()
            if not api_key:
                raise ValueError("API key cannot be empty.")
            
            # Check duplicate
            for k in self.keys:
                if k.api_key == api_key:
                    return k

            cfg = PROVIDER_CONFIGS.get(provider, {})
            vision = supports_vision if supports_vision is not None else cfg.get("supports_vision", True)
            key_id = f"{provider}_{len(self.keys)+1}_{int(time.time()*1000)%10000}"
            rec = KeyRecord(key_id=key_id, provider=provider, api_key=api_key, supports_vision=vision)
            self.keys.append(rec)
            self._save_keys_unlocked()
            return rec

    def bulk_import_keys(self, raw_text: str) -> int:
        """
        Parses bulk keys from multi-line text.
        """
        added_count = 0
        lines = raw_text.strip().splitlines()
        with self._lock:
            for line in lines:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                provider = None
                key = None

                if ":" in line and not line.startswith("http"):
                    parts = line.split(":", 1)
                    provider = parts[0].strip().lower()
                    key = parts[1].strip()
                else:
                    key = line
                    # Auto detect provider
                    if key.startswith("AIzaSy"):
                        provider = "gemini"
                    elif key.startswith("gsk_"):
                        provider = "groq"
                    elif key.startswith("sk-or-"):
                        provider = "openrouter"
                    elif key.startswith("csk-"):
                        provider = "cerebras"
                    else:
                        provider = "openrouter"

                if provider and key:
                    exists = any(k.api_key == key for k in self.keys)
                    if not exists:
                        cfg = PROVIDER_CONFIGS.get(provider, {})
                        key_id = f"{provider}_{len(self.keys)+1}_{int(time.time()*1000)%10000}"
                        rec = KeyRecord(key_id=key_id, provider=provider, api_key=key, supports_vision=cfg.get("supports_vision", True))
                        self.keys.append(rec)
                        added_count += 1

            self._save_keys_unlocked()
        return added_count

    def select_next_key(self, require_vision: bool = False, preferred_provider: Optional[str] = None) -> Optional[KeyRecord]:
        """
        Selects the best available key using round-robin, in-flight load balancing, and usage metrics.
        """
        with self._lock:
            now = time.time()
            for k in self.keys:
                if k.status == "cooldown" and k.cooldown_until and now >= k.cooldown_until:
                    k.status = "active"
                    k.cooldown_until = None

            candidates = [k for k in self.keys if k.is_available(require_vision=require_vision)]
            if not candidates:
                return None

            if preferred_provider:
                pref_candidates = [k for k in candidates if k.provider.lower() == preferred_provider.lower()]
                if pref_candidates:
                    candidates = pref_candidates

            # Multi-worker load balancing:
            # 1. Prefer keys with 0 in-flight requests
            # 2. Prefer keys with lowest total requests
            # 3. Prefer keys used furthest in the past
            candidates.sort(key=lambda k: (k.in_flight, k.total_requests, k.last_used or 0))
            chosen = candidates[0]
            chosen.in_flight += 1
            return chosen

    def execute_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        require_vision: bool = False,
        preferred_provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_format: Optional[Dict[str, Any]] = None,
        max_rotation_attempts: int = 15
    ) -> Dict[str, Any]:
        """
        Dispatches request through rotating key pool.
        Preserves session context across 429/quota retries.
        """
        attempts = 0
        tried_keys = set()
        last_error_details = ""

        while attempts < max_rotation_attempts:
            key_record = self.select_next_key(require_vision=require_vision, preferred_provider=preferred_provider)
            if not key_record:
                # If preferred provider has no active keys, fallback to any available provider
                if preferred_provider:
                    preferred_provider = None
                    continue
                raise RuntimeError(
                    f"All available keys ({len(self.keys)}) are currently exhausted or on cooldown. "
                    f"Last error: {last_error_details}"
                )

            if key_record.key_id in tried_keys and len(tried_keys) >= len([k for k in self.keys if k.is_available(require_vision)]):
                # Tried all available keys
                break

            tried_keys.add(key_record.key_id)
            attempts += 1

            provider_cfg = PROVIDER_CONFIGS.get(key_record.provider, PROVIDER_CONFIGS["openrouter"])
            base_url = provider_cfg["base_url"].rstrip("/") + "/chat/completions"
            target_model = model or (provider_cfg["default_vision_model"] if require_vision else provider_cfg["default_text_model"])

            headers = {
                "Authorization": f"Bearer {key_record.api_key}",
                "Content-Type": "application/json",
            }
            if key_record.provider == "openrouter":
                headers["HTTP-Referer"] = "https://github.com/nousresearch/hermes-agent"
                headers["X-Title"] = "Hermes-Garment-Agent"

            payload: Dict[str, Any] = {
                "model": target_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if response_format:
                payload["response_format"] = response_format

            try:
                try:
                    logger.info(f"Dispatching turn to [{key_record.provider}:{key_record.masked_key}] using model '{target_model}'")
                    status_code = 0
                    error_body = ""
                    data = None

                    if HAS_HTTPX:
                        with httpx.Client(timeout=60.0) as client:
                            resp = client.post(base_url, headers=headers, json=payload)
                            status_code = resp.status_code
                            if status_code == 200:
                                data = resp.json()
                            else:
                                error_body = resp.text
                    else:
                        req_data = json.dumps(payload).encode("utf-8")
                        req = urllib.request.Request(base_url, data=req_data, headers=headers, method="POST")
                        try:
                            with urllib.request.urlopen(req, timeout=60) as resp:
                                status_code = resp.status
                                data = json.loads(resp.read().decode("utf-8"))
                        except urllib.error.HTTPError as he:
                            status_code = he.code
                            error_body = he.read().decode("utf-8", errors="replace")

                    if status_code == 200 and data is not None:
                        key_record.mark_success()
                        self.save_keys()
                        content = data["choices"][0]["message"]["content"]
                        return {
                            "content": content,
                            "key_record": key_record.to_dict(),
                            "model": target_model,
                            "raw_response": data,
                            "attempts_used": attempts
                        }

                    # Handle Rate Limit / Quota Failures
                    last_error_details = f"HTTP {status_code}: {error_body[:300]}"
                    logger.warning(f"Provider {key_record.provider} returned status {status_code}: {last_error_details}")

                    if status_code == 429:
                        # Check for daily exhaustion vs RPM cooldown
                        is_daily = False
                        if "QuotaFailure" in error_body or "PerDay" in error_body or "daily limit" in error_body.lower():
                            is_daily = True

                        if is_daily:
                            key_record.mark_exhausted(reason=f"Daily Quota Exceeded ({status_code})")
                        else:
                            cooldown_secs = provider_cfg.get("cooldown_rpm_seconds", 60)
                            key_record.mark_cooldown(cooldown_secs, reason="Rate Limit 429")
                        
                        self.save_keys()
                        continue  # Seamlessly try next key with exact same messages!

                    elif status_code in (401, 403):
                        if "quota" in error_body.lower() or "credit" in error_body.lower():
                            key_record.mark_exhausted("Quota or credits exhausted")
                        else:
                            key_record.status = "disabled"
                            key_record.last_error = f"Auth error ({status_code})"
                        self.save_keys()
                        continue

                    elif status_code >= 500:
                        key_record.mark_cooldown(30, reason=f"Upstream server error {status_code}")
                        self.save_keys()
                        continue
                    else:
                        key_record.mark_failure(last_error_details)
                        self.save_keys()
                        continue

                except Exception as e:
                    last_error_details = str(e)
                    logger.error(f"Network error on key [{key_record.provider}:{key_record.masked_key}]: {e}")
                    key_record.mark_cooldown(30, reason=f"Connection/Timeout error: {str(e)[:80]}")
                    self.save_keys()
                    continue
            finally:
                with self._lock:
                    key_record.in_flight = max(0, key_record.in_flight - 1)

        raise RuntimeError(f"Failed to complete request after {attempts} attempts. Last error: {last_error_details}")

    def reset_all_cooldowns(self):
        for k in self.keys:
            if k.status in ("cooldown", "exhausted"):
                k.status = "active"
                k.cooldown_until = None
                k.last_error = None
        self.save_keys()

    def get_stats(self) -> Dict[str, Any]:
        now = time.time()
        total = len(self.keys)
        active = 0
        cooldown = 0
        exhausted = 0
        disabled = 0
        by_provider = {}

        for k in self.keys:
            if k.status == "cooldown" and k.cooldown_until and now >= k.cooldown_until:
                k.status = "active"
                k.cooldown_until = None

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
                by_provider[prov] = {"total": 0, "active": 0, "exhausted": 0, "cooldown": 0}
            by_provider[prov]["total"] += 1
            if k.status in by_provider[prov]:
                by_provider[prov][k.status] += 1

        return {
            "total_keys": total,
            "active_keys": active,
            "cooldown_keys": cooldown,
            "exhausted_keys": exhausted,
            "disabled_keys": disabled,
            "by_provider": by_provider,
            "keys_list": [k.to_dict() for k in self.keys]
        }

    def save_keys(self):
        with self._lock:
            self._save_keys_unlocked()

    def _save_keys_unlocked(self):
        try:
            data = []
            for k in self.keys:
                data.append({
                    "key_id": k.key_id,
                    "provider": k.provider,
                    "api_key": k.api_key,
                    "supports_vision": k.supports_vision,
                    "status": k.status,
                    "cooldown_until": k.cooldown_until,
                    "total_requests": k.total_requests,
                    "successful_requests": k.successful_requests,
                    "failed_requests": k.failed_requests,
                    "last_used": k.last_used,
                    "last_error": k.last_error
                })
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to persist keys to {self.storage_path}: {e}")

    def _load_keys(self):
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.keys = []
            for item in data:
                rec = KeyRecord(
                    key_id=item["key_id"],
                    provider=item["provider"],
                    api_key=item["api_key"],
                    supports_vision=item.get("supports_vision", True)
                )
                rec.status = item.get("status", "active")
                rec.cooldown_until = item.get("cooldown_until")
                rec.total_requests = item.get("total_requests", 0)
                rec.successful_requests = item.get("successful_requests", 0)
                rec.failed_requests = item.get("failed_requests", 0)
                rec.last_used = item.get("last_used")
                rec.last_error = item.get("last_error")
                self.keys.append(rec)
            logger.info(f"Loaded {len(self.keys)} keys from {self.storage_path}")
        except FileNotFoundError:
            self.keys = []
        except Exception as e:
            logger.warning(f"Could not load keys from {self.storage_path}: {e}")
            self.keys = []
