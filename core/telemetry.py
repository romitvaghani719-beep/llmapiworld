import json
import os
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional


class LiveTelemetry:
    """
    Thread-safe live execution tracker shared across the rotator, batch runner,
    and Gradio dashboard so users can see in real time which provider, key, and
    model are currently analyzing each garment pack, plus completed JSON outputs.
    """

    def __init__(self, state_path: str = "data/live_telemetry.json", max_events: int = 100):
        self.state_path = state_path
        self._lock = threading.Lock()
        self.active_tasks: Dict[str, Dict[str, Any]] = {}
        self.recent_events: deque = deque(maxlen=max_events)
        self.completed_packs: deque = deque(maxlen=150)
        self.batch_state: Dict[str, Any] = {
            "running": False,
            "scanning": False,
            "root_folder": "",
            "discovered": 0,
            "total": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "workers": 0,
            "started_at": None,
            "stop_requested": False,
        }

    def start_task(
        self,
        task_id: str,
        pack_id: str,
        provider: str,
        masked_key: str,
        model: str,
        attempt: int = 1,
    ) -> None:
        with self._lock:
            now = time.time()
            existing = self.active_tasks.get(task_id)
            started_at = existing["started_at"] if existing else now
            self.active_tasks[task_id] = {
                "task_id": task_id,
                "pack_id": pack_id,
                "provider": provider.upper(),
                "masked_key": masked_key,
                "model": model,
                "status": "RUNNING" if attempt == 1 else f"RETRY #{attempt}",
                "attempt": attempt,
                "started_at": started_at,
                "updated_at": now,
            }
            self._append_event_unlocked(
                "INFO",
                pack_id,
                provider,
                masked_key,
                model,
                f"Started attempt #{attempt}",
            )
            self._persist_unlocked()

    def update_task_status(
        self,
        task_id: str,
        status: str,
        message: Optional[str] = None,
        level: str = "INFO",
    ) -> None:
        with self._lock:
            task = self.active_tasks.get(task_id)
            if not task:
                return
            task["status"] = status
            task["updated_at"] = time.time()
            if message:
                self._append_event_unlocked(
                    level,
                    task["pack_id"],
                    task["provider"],
                    task["masked_key"],
                    task["model"],
                    message,
                )
            self._persist_unlocked()

    def finish_task(
        self,
        task_id: str,
        success: bool,
        provider: str,
        masked_key: str,
        model: str,
        message: str,
    ) -> None:
        with self._lock:
            task = self.active_tasks.pop(task_id, None)
            pack_id = task["pack_id"] if task else task_id
            level = "SUCCESS" if success else "ERROR"
            self._append_event_unlocked(level, pack_id, provider, masked_key, model, message)
            self._persist_unlocked()

    def record_completed_pack(
        self,
        pack_id: str,
        folder_path: str,
        json_path: str,
        drive_url: str,
        provider: str,
        masked_key: str,
        model: str,
        images_count: int,
        elapsed_sec: float,
    ) -> None:
        with self._lock:
            self.completed_packs.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "pack_id": pack_id,
                    "images": images_count,
                    "provider": provider.upper(),
                    "masked_key": masked_key,
                    "model": model,
                    "elapsed_sec": round(elapsed_sec, 1),
                    "folder_path": folder_path,
                    "json_path": json_path,
                    "drive_url": drive_url or "-",
                }
            )
            self._persist_unlocked()

    def log_event(
        self,
        level: str,
        pack_id: str,
        provider: str,
        masked_key: str,
        model: str,
        message: str,
    ) -> None:
        with self._lock:
            self._append_event_unlocked(level, pack_id, provider, masked_key, model, message)
            self._persist_unlocked()

    def update_batch_state(self, **kwargs: Any) -> None:
        with self._lock:
            self.batch_state.update(kwargs)
            self._persist_unlocked()

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            active_list: List[Dict[str, Any]] = []
            for item in self.active_tasks.values():
                row = dict(item)
                row["elapsed_sec"] = round(now - item["started_at"], 1)
                active_list.append(row)
            active_list.sort(key=lambda r: r["started_at"])
            return {
                "active_tasks": active_list,
                "recent_events": list(self.recent_events),
                "completed_packs": list(self.completed_packs),
                "batch_state": dict(self.batch_state),
                "timestamp": now,
            }

    @classmethod
    def read_persisted_snapshot(cls, state_path: str = "data/live_telemetry.json") -> Optional[Dict[str, Any]]:
        try:
            if not os.path.exists(state_path):
                return None
            with open(state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _append_event_unlocked(
        self,
        level: str,
        pack_id: str,
        provider: str,
        masked_key: str,
        model: str,
        message: str,
    ) -> None:
        self.recent_events.appendleft(
            {
                "time": time.strftime("%H:%M:%S"),
                "level": level,
                "pack_id": pack_id,
                "provider": provider.upper() if provider else "-",
                "masked_key": masked_key or "-",
                "model": model or "-",
                "message": message,
            }
        )

    def _persist_unlocked(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
            now = time.time()
            active_list = []
            for item in self.active_tasks.values():
                row = dict(item)
                row["elapsed_sec"] = round(now - item["started_at"], 1)
                active_list.append(row)
            payload = {
                "active_tasks": active_list,
                "recent_events": list(self.recent_events),
                "completed_packs": list(self.completed_packs),
                "batch_state": dict(self.batch_state),
                "timestamp": now,
            }
            tmp_path = f"{self.state_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.state_path)
        except Exception:
            pass


# Shared singleton used across in-process modules
shared_telemetry = LiveTelemetry()
