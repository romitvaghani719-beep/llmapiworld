import argparse
import json
import logging
import os
import queue
import random
import re
import socket
import sys
import threading
import time
import uuid
from threading import Lock
from typing import Dict, Iterator, List, Optional, Tuple

from core.html_renderer import render_garment_html
from core.pack_analyzer import SUPPORTED_IMAGE_EXTS, DrivePackAnalyzer
from core.rotator import MultiKeyRotator
from core.telemetry import LiveTelemetry, shared_telemetry

# Configure clean stdout output (warnings/errors only) while recording detailed INFO logs to batch_run.log
_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setLevel(logging.WARNING)
_stdout_handler.setFormatter(logging.Formatter("⚠️ %(message)s"))

_file_handler = logging.FileHandler("batch_run.log", encoding="utf-8")
_file_handler.setLevel(logging.INFO)
_file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

logging.basicConfig(
    level=logging.INFO,
    handlers=[_stdout_handler, _file_handler],
    force=True,
)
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

logger = logging.getLogger("BatchDriveRunner")

SKIP_MARKER_FILES = ("garment-analysis.json", "photoshoot.json")
LOCK_FILENAME = ".garment-analysis.lock"
DRIVE_PROGRESS_FILENAME = ".batch-progress.json"
LOCK_STALE_SECONDS = 900  # 15 minutes stale TTL for crashed Colab sessions
INSTANCE_ID = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"

_FOLDER_LOCKS_MUTEX = Lock()
_ACTIVE_FOLDER_LOCKS: Dict[str, str] = {}


def _natural_sort_key(name: str) -> List[Tuple[int, object]]:
    """Sorts numeric/progressive folder names naturally: 1, 2, 10, 11, 100 (instead of 1, 10, 100, 2)."""
    parts = re.split(r"(\d+)", str(name))
    return [(0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts if p]


def _is_google_drive_path(path: str) -> bool:
    low = os.path.abspath(path).replace("\\", "/").lower()
    return "/content/drive" in low or "googledrive" in low or "/my drive" in low


def _canonical_folder(folder_path: str) -> str:
    return os.path.realpath(os.path.abspath(folder_path))


def _read_lock_timestamp(lock_path: str) -> float:
    try:
        with open(lock_path, "r", encoding="utf-8") as lf:
            meta = json.load(lf)
        if isinstance(meta, dict) and meta.get("locked_at") is not None:
            return float(meta["locked_at"])
    except Exception:
        pass
    try:
        return os.path.getmtime(lock_path)
    except OSError:
        return 0.0


def is_folder_locked(folder_path: str, stale_seconds: int = LOCK_STALE_SECONDS) -> bool:
    """Returns True if the folder is currently locked by an active local thread or remote Drive worker."""
    canon = _canonical_folder(folder_path)
    with _FOLDER_LOCKS_MUTEX:
        if canon in _ACTIVE_FOLDER_LOCKS:
            return True
    lock_path = os.path.join(folder_path, LOCK_FILENAME)
    if os.path.exists(lock_path):
        age = time.time() - _read_lock_timestamp(lock_path)
        if age < stale_seconds:
            return True
    return False


def acquire_folder_lock(
    folder_path: str,
    stale_seconds: int = LOCK_STALE_SECONDS,
    verify_drive: Optional[bool] = None,
) -> Optional[str]:
    """
    Atomically acquires an exclusive process + Drive filesystem lock (.garment-analysis.lock)
    for folder_path so no two parallel workers or Colab sessions process the same folder concurrently.
    On Google Drive FUSE paths, performs a short verify-after-write check so simultaneous multi-Colab
    claims never execute duplicate API calls.
    Returns an owner_token string if acquired, or None if already locked.
    """
    canon = _canonical_folder(folder_path)
    lock_path = os.path.join(folder_path, LOCK_FILENAME)
    owner_token = f"{INSTANCE_ID}:{threading.current_thread().name}:{time.time():.6f}"

    with _FOLDER_LOCKS_MUTEX:
        if canon in _ACTIVE_FOLDER_LOCKS:
            return None

        if os.path.exists(lock_path):
            age = time.time() - _read_lock_timestamp(lock_path)
            if age < stale_seconds:
                return None
            # Stale lock left behind by a crashed/disconnected worker: reclaim it
            try:
                os.remove(lock_path)
            except OSError:
                return None

        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return None
        except OSError:
            return None

        try:
            payload = {
                "owner": owner_token,
                "instance_id": INSTANCE_ID,
                "pid": os.getpid(),
                "thread": threading.current_thread().name,
                "locked_at": time.time(),
                "locked_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with os.fdopen(fd, "w", encoding="utf-8") as lf:
                json.dump(payload, lf)
                lf.flush()
                try:
                    os.fsync(lf.fileno())
                except OSError:
                    pass
        except Exception:
            try:
                os.remove(lock_path)
            except OSError:
                pass
            return None

        _ACTIVE_FOLDER_LOCKS[canon] = owner_token

    # Drive FUSE double-verify outside mutex so concurrent VMs resolve sync races cleanly
    should_verify = _is_google_drive_path(folder_path) if verify_drive is None else bool(verify_drive)
    if should_verify:
        time.sleep(random.uniform(0.25, 0.55))
        try:
            with open(lock_path, "r", encoding="utf-8") as vf:
                check_meta = json.load(vf)
            if not isinstance(check_meta, dict) or check_meta.get("owner") != owner_token:
                with _FOLDER_LOCKS_MUTEX:
                    if _ACTIVE_FOLDER_LOCKS.get(canon) == owner_token:
                        _ACTIVE_FOLDER_LOCKS.pop(canon, None)
                return None
        except Exception:
            with _FOLDER_LOCKS_MUTEX:
                if _ACTIVE_FOLDER_LOCKS.get(canon) == owner_token:
                    _ACTIVE_FOLDER_LOCKS.pop(canon, None)
            return None

    return owner_token


def release_folder_lock(folder_path: str, owner_token: Optional[str]) -> None:
    """Releases the exclusive folder lock (on completion or provider failure) if owned by owner_token."""
    if not owner_token:
        return
    canon = _canonical_folder(folder_path)
    lock_path = os.path.join(folder_path, LOCK_FILENAME)

    with _FOLDER_LOCKS_MUTEX:
        current = _ACTIVE_FOLDER_LOCKS.get(canon)
        if current != owner_token:
            return
        _ACTIVE_FOLDER_LOCKS.pop(canon, None)
        try:
            if os.path.exists(lock_path):
                with open(lock_path, "r", encoding="utf-8") as lf:
                    meta = json.load(lf)
                if not isinstance(meta, dict) or meta.get("owner") == owner_token:
                    os.remove(lock_path)
        except Exception:
            try:
                if os.path.exists(lock_path):
                    os.remove(lock_path)
            except OSError:
                pass


def infer_brand_source(path: str) -> str:
    p = path.lower()
    for brand in ("fashionnova", "libas", "vastralook", "sudathi", "myntra", "ajio", "zara", "shein", "meesho"):
        if brand in p:
            return "Vastralook Saree" if brand == "vastralook" else brand
    parent = os.path.basename(os.path.dirname(os.path.normpath(path)))
    return parent or "garment_store"


def get_google_drive_folder_url(folder_path: str) -> str:
    """
    Attempts to read Google Drive's FUSE extended attribute 'user.drive.id' in Colab
    to return a direct clickable https://drive.google.com/drive/folders/<ID> URL.
    """
    try:
        if hasattr(os, "getxattr"):
            raw = os.getxattr(folder_path, "user.drive.id")
            drive_id = raw.decode("utf-8", errors="ignore").strip()
            if drive_id:
                return f"https://drive.google.com/drive/folders/{drive_id}"
    except Exception:
        pass
    return ""


def check_existing_analysis(folder_path: str) -> Optional[str]:
    """
    Returns the existing valid analysis marker filename ('photoshoot.json' or
    'garment-analysis.json') if present and valid, else None.
    If an earlier 'garment-analysis.json' contains a parse error, returns None so it gets re-analyzed.
    """
    for marker in SKIP_MARKER_FILES:
        candidate = os.path.join(folder_path, marker)
        try:
            if os.path.isfile(candidate) and os.path.getsize(candidate) > 50:
                if marker == "garment-analysis.json":
                    with open(candidate, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if not isinstance(data, dict) or "error" in data or not isinstance(data.get("garment"), dict):
                        continue
                return marker
        except Exception:
            continue
    return None


def ensure_html_for_existing_json(folder_path: str, marker: str) -> None:
    """If a folder already has valid garment-analysis.json or photoshoot.json, generate or upgrade garment-analysis.html locally."""
    html_path = os.path.join(folder_path, "garment-analysis.html")
    if os.path.exists(html_path):
        try:
            with open(html_path, "r", encoding="utf-8", errors="ignore") as hf:
                head = hf.read()
                if (
                    "Garment Colors, Layers &amp; Background" in head
                    and 'id="imageLightbox"' in head
                    and "API Provider" in head
                    and "Accessories, Makeup &amp; Nails" in head
                    and "color-legend" in head
                ):
                    return
        except Exception:
            pass
    json_path = os.path.join(folder_path, marker)
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("garment"), dict) and "error" not in data:
            drive_url = get_google_drive_folder_url(folder_path)
            html_doc = render_garment_html(data, folder_path=folder_path, drive_url=drive_url, inline_images=True)
            with open(html_path, "w", encoding="utf-8") as hf:
                hf.write(html_doc)
    except Exception:
        pass


class BatchRunTracker:
    def __init__(
        self,
        checkpoint_path: str = "data/batch_progress.json",
        telemetry: Optional[LiveTelemetry] = None,
        drive_checkpoint_path: Optional[str] = None,
        scan_order: str = "forward",
    ):
        self.checkpoint_path = checkpoint_path
        self.drive_checkpoint_path = drive_checkpoint_path
        self.scan_order = scan_order
        self.telemetry = telemetry or shared_telemetry
        self._lock = Lock()
        self.discovered = 0
        self.processed = 0
        self.skipped = 0
        self.failed = 0
        self.last_completed_pack = ""
        self.start_time = time.time()

    def record_discovered(self, count: int = 1) -> None:
        with self._lock:
            self.discovered += count
            self.telemetry.update_batch_state(discovered=self.discovered, total=self.discovered)

    def save_checkpoint(self, last_folder: str, status: str, details: str = "", force_drive_sync: bool = False) -> None:
        with self._lock:
            pack_base = os.path.basename(os.path.normpath(last_folder)) if last_folder else ""
            if status in ("success", "skipped") and pack_base:
                self.last_completed_pack = pack_base
            data = {
                "instance_id": INSTANCE_ID,
                "scan_order": self.scan_order,
                "discovered": self.discovered,
                "processed": self.processed,
                "skipped": self.skipped,
                "failed": self.failed,
                "last_completed_pack": self.last_completed_pack,
                "last_folder": last_folder,
                "last_status": status,
                "last_details": details,
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                "last_updated_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            try:
                os.makedirs(os.path.dirname(self.checkpoint_path) or ".", exist_ok=True)
                with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                logger.error(f"Failed to write checkpoint: {e}")

            if self.drive_checkpoint_path and (
                force_drive_sync or status in ("success", "failed") or (self.skipped % 10 == 0)
            ):
                try:
                    with open(self.drive_checkpoint_path, "w", encoding="utf-8") as df:
                        json.dump(data, df, indent=2)
                except Exception as e:
                    logger.debug(f"Failed to write Drive checkpoint: {e}")

            self.telemetry.update_batch_state(
                total=self.discovered,
                discovered=self.discovered,
                processed=self.processed,
                skipped=self.skipped,
                failed=self.failed,
            )

    def record_skip(self, folder: str, reason: str) -> None:
        with self._lock:
            self.skipped += 1
        self.save_checkpoint(folder, "skipped", reason)

    def record_success(self, folder: str, key_info: str) -> None:
        with self._lock:
            self.processed += 1
        self.save_checkpoint(folder, "success", key_info, force_drive_sync=True)

    def record_failure(self, folder: str, error_msg: str) -> None:
        with self._lock:
            self.failed += 1
        self.save_checkpoint(folder, "failed", error_msg, force_drive_sync=True)

    def print_progress(self, current_name: str, status_icon: str, extra: str = "", folder_link: str = "") -> None:
        with self._lock:
            done = self.processed + self.skipped + self.failed
            total = max(self.discovered, done)
            pct = (done / total * 100) if total else 0
            elapsed = time.time() - self.start_time
            rate = (self.processed + self.failed) / elapsed if elapsed > 0 else 0
            remaining = max(0, total - done)
            eta_min = int((remaining / rate) / 60) if rate > 0 else 0

            line = (
                f"[{done}/{total} | {pct:.1f}%] {status_icon} {current_name} | "
                f"done={self.processed} skip={self.skipped} fail={self.failed} | "
                f"ETA~{eta_min}m | {extra}"
            )
            print(line, flush=True)
            if folder_link:
                print(f"   -> Open: {folder_link}", flush=True)


def process_single_pack(
    folder_path: str,
    img_count: int,
    analyzer: DrivePackAnalyzer,
    tracker: BatchRunTracker,
    skip_existing: bool,
    custom_source: Optional[str] = None,
    preferred_provider: Optional[str] = None,
):
    if tracker.telemetry.batch_state.get("stop_requested"):
        return

    pack_name = os.path.basename(os.path.normpath(folder_path))

    # Acquire exclusive folder lock FIRST so no parallel thread/instance can analyze the same folder simultaneously
    lock_token = acquire_folder_lock(folder_path)
    if not lock_token:
        tracker.record_skip(folder_path, "Locked by another active worker")
        tracker.telemetry.log_event(
            "LOCKED", pack_name, "-", "-", "-", "Skipped (folder currently locked by another worker)"
        )
        tracker.print_progress(pack_name, "🔒 LOCKED", "Already being analyzed by another worker")
        return

    try:
        # Double-check after lock acquisition in case another worker finished it just before
        if skip_existing:
            existing_marker = check_existing_analysis(folder_path)
            if existing_marker:
                ensure_html_for_existing_json(folder_path, existing_marker)
                tracker.record_skip(folder_path, f"Already has {existing_marker}")
                tracker.telemetry.log_event(
                    "SKIP", pack_name, "-", "-", "-", f"Skipped (already has {existing_marker})"
                )
                tracker.print_progress(pack_name, "⏩ SKIP", f"Already has {existing_marker}")
                return

        brand = custom_source or infer_brand_source(folder_path)
        print(f"🚀 START analyzing '{pack_name}' ({img_count} images) | Brand: {brand}", flush=True)

        t0 = time.time()
        result = analyzer.analyze_pack(
            folder_or_files=folder_path,
            pack_id=pack_name,
            source=brand,
            save_result=True,
            preferred_provider=preferred_provider,
        )
        elapsed = time.time() - t0
        k = result["key_used"]
        provider_name = k["provider"].upper()
        masked_key = k["masked_key"]
        model_used = result["model_used"]
        saved_path = result.get("saved_file_path") or os.path.join(folder_path, "garment-analysis.json")
        saved_html = result.get("saved_html_path") or os.path.join(folder_path, "garment-analysis.html")
        drive_url = result.get("drive_url") or get_google_drive_folder_url(folder_path)
        link_display = drive_url or saved_html

        tracker.record_success(folder_path, f"[{provider_name}:{masked_key}]")
        tracker.telemetry.record_completed_pack(
            pack_id=pack_name,
            folder_path=folder_path,
            json_path=saved_path,
            drive_url=drive_url,
            provider=provider_name,
            masked_key=masked_key,
            model=model_used,
            images_count=result["total_images"],
            elapsed_sec=elapsed,
        )
        tracker.print_progress(
            pack_name,
            "✅ DONE",
            f"{elapsed:.1f}s | {result['total_images']} imgs | [{provider_name}:{masked_key}] | {model_used}",
            folder_link=link_display,
        )

    except Exception as e:
        err = str(e)[:140]
        tracker.record_failure(folder_path, err)
        tracker.print_progress(pack_name, "❌ FAIL", f"Error: {err}")
    finally:
        # Always unlock on completion or failure so another worker/provider can retry failed folders
        release_folder_lock(folder_path, lock_token)


def _iter_folders_ordered(root_folder: str, scan_order: str = "forward") -> Iterator[Tuple[str, List[str]]]:
    """
    Iterates (dirpath, filenames) across root_folder using natural numeric sorting
    so folders like 1, 2, ..., 10, 11, ..., 100 are traversed in true progressive order.
    Supports 'forward' (1..N), 'reverse' (N..1 for 2nd parallel Colab), and 'random'.
    """
    order = (scan_order or "forward").strip().lower()
    stack: List[str] = [root_folder]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.listdir(current), key=_natural_sort_key)
        except OSError:
            continue

        subdirs: List[str] = []
        filenames: List[str] = []
        for entry in entries:
            if entry.startswith("."):
                continue
            full = os.path.join(current, entry)
            if os.path.isdir(full):
                subdirs.append(full)
            elif os.path.isfile(full):
                filenames.append(entry)

        yield current, filenames

        if subdirs:
            if order == "reverse":
                subdirs.reverse()
            elif order == "random":
                random.shuffle(subdirs)
            # LIFO stack pops from end, so push in reverse of desired visit order
            for child in reversed(subdirs):
                stack.append(child)


def run_batch(
    root_folder: str,
    workers: int = 4,
    skip_existing: bool = True,
    custom_source: Optional[str] = None,
    preferred_provider: Optional[str] = None,
    limit: Optional[int] = None,
    rotator: Optional[MultiKeyRotator] = None,
    telemetry: Optional[LiveTelemetry] = None,
    scan_order: str = "forward",
    start_from: Optional[str] = None,
    summary_interval_sec: int = 300,
) -> Dict[str, int]:
    """
    Streaming producer-consumer batch analyzer:
    Walks Drive folders in natural numeric order and immediately dispatches each
    remaining garment pack to workers while coordinating via Drive .garment-analysis.lock.
    """
    if not os.path.exists(root_folder):
        raise FileNotFoundError(f"Target root folder does not exist: {root_folder}")

    tel = telemetry or shared_telemetry
    rot = rotator or MultiKeyRotator(storage_path="data/keys.json", telemetry=tel)
    stats = rot.get_stats()
    order_clean = (scan_order or "forward").strip().lower()
    if order_clean not in ("forward", "reverse", "random"):
        order_clean = "forward"

    drive_chk_path = os.path.join(root_folder, DRIVE_PROGRESS_FILENAME)
    prev_resume_info = None
    if os.path.isfile(drive_chk_path):
        try:
            with open(drive_chk_path, "r", encoding="utf-8") as rf:
                prev_resume_info = json.load(rf)
        except Exception:
            prev_resume_info = None

    print("=" * 80, flush=True)
    print(" HERMES-FREELLM HIGH-CONCURRENCY GOOGLE DRIVE BATCH RUNNER", flush=True)
    print(f" Target Path:       {root_folder}", flush=True)
    print(f" Instance ID:       {INSTANCE_ID}", flush=True)
    print(f" Parallel Workers:  {workers} | Scan Order: {order_clean}" + (f" | Start From: {start_from}" if start_from else ""), flush=True)
    print(f" Key Pool:          {stats['total_keys']} Total ({stats['active_keys']} Active)", flush=True)
    print(f" Inferred Brand:    {custom_source or infer_brand_source(root_folder)}", flush=True)
    print(" Skip Markers:      garment-analysis.json, photoshoot.json | Lock: .garment-analysis.lock", flush=True)
    if isinstance(prev_resume_info, dict) and prev_resume_info.get("last_completed_pack"):
        print(
            f" Previous Resume:   Last finished '{prev_resume_info.get('last_completed_pack')}' "
            f"(prev done={prev_resume_info.get('processed', 0)}, skip={prev_resume_info.get('skipped', 0)})",
            flush=True,
        )
    print("=" * 80, flush=True)

    tracker = BatchRunTracker(
        checkpoint_path="data/batch_progress.json",
        telemetry=tel,
        drive_checkpoint_path=drive_chk_path,
        scan_order=order_clean,
    )
    tel.update_batch_state(
        running=True,
        scanning=True,
        root_folder=root_folder,
        discovered=0,
        total=0,
        processed=0,
        skipped=0,
        failed=0,
        workers=workers,
        started_at=time.time(),
        stop_requested=False,
    )

    work_queue: queue.Queue[Optional[Tuple[str, int]]] = queue.Queue(maxsize=max(32, workers * 8))
    analyzer = DrivePackAnalyzer(rotator=rot)

    def _worker_loop() -> None:
        while True:
            item = work_queue.get()
            if item is None:
                work_queue.task_done()
                break
            folder_path, img_cnt = item
            try:
                process_single_pack(
                    folder_path=folder_path,
                    img_count=img_cnt,
                    analyzer=analyzer,
                    tracker=tracker,
                    skip_existing=skip_existing,
                    custom_source=custom_source,
                    preferred_provider=preferred_provider,
                )
            finally:
                work_queue.task_done()

    worker_threads = []
    for i in range(workers):
        t = threading.Thread(target=_worker_loop, name=f"PackWorker-{i+1}", daemon=True)
        t.start()
        worker_threads.append(t)

    stop_heartbeat = threading.Event()

    def _stats_heartbeat_loop() -> None:
        prev_done = 0
        interval = max(1, int(summary_interval_sec)) if summary_interval_sec and summary_interval_sec > 0 else 0
        if interval <= 0:
            return
        while not stop_heartbeat.wait(timeout=interval):
            with tracker._lock:
                done_now = tracker.processed
                skip_now = tracker.skipped
                fail_now = tracker.failed
                disc_now = tracker.discovered
                last_pack = tracker.last_completed_pack or "-"
                elapsed_s = max(1.0, time.time() - tracker.start_time)
            delta_done = done_now - prev_done
            prev_done = done_now
            window_rate_hr = delta_done * (3600.0 / interval)
            key_stats = rot.get_stats()
            msg = (
                f"⏱️ [5-MIN STATS | {elapsed_s / 60.0:.1f}m elapsed] "
                f"Analyzed: {done_now} total (+{delta_done} in last {interval / 60.0:.1f}m) | "
                f"Skipped: {skip_now} | Failed: {fail_now} | Discovered: {disc_now} | "
                f"Speed: ~{window_rate_hr:.0f}/hr | Active Keys: {key_stats['active_keys']}/{key_stats['total_keys']} | "
                f"Last: '{last_pack}'"
            )
            print("\n" + msg + "\n", flush=True)
            tel.log_event("STATS", last_pack, "-", "-", "-", msg)

    heartbeat_thread = threading.Thread(target=_stats_heartbeat_loop, name="StatsHeartbeat", daemon=True)
    if summary_interval_sec and summary_interval_sec > 0:
        heartbeat_thread.start()

    start_key = _natural_sort_key(start_from.strip()) if start_from and start_from.strip() else None
    print(f"🔍 Streaming scan started ({order_clean}) on: {root_folder}", flush=True)
    queued_count = 0
    try:
        for dirpath, filenames in _iter_folders_ordered(root_folder, scan_order=order_clean):
            if tel.batch_state.get("stop_requested"):
                print("⏹️ Stop requested — halting directory scan.", flush=True)
                break

            image_count = sum(1 for f in filenames if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS)
            if image_count >= 1:
                tracker.record_discovered(1)
                pack_name = os.path.basename(os.path.normpath(dirpath))

                if start_key is not None and _natural_sort_key(pack_name) < start_key:
                    tracker.record_skip(dirpath, f"Before start_from ({start_from})")
                    if tracker.skipped <= 3 or tracker.skipped % 25 == 0:
                        tracker.print_progress(pack_name, "⏩ SKIP", f"Before start_from ({start_from})")
                    continue

                if skip_existing and any(m in filenames for m in SKIP_MARKER_FILES):
                    existing_marker = check_existing_analysis(dirpath)
                    if existing_marker:
                        ensure_html_for_existing_json(dirpath, existing_marker)
                        tracker.record_skip(dirpath, f"Already has {existing_marker}")
                        tel.log_event("SKIP", pack_name, "-", "-", "-", f"Skipped (already has {existing_marker})")
                        if tracker.skipped <= 3 or tracker.skipped % 25 == 0:
                            tracker.print_progress(pack_name, "⏩ SKIP", f"Already has {existing_marker}")
                        continue

                if is_folder_locked(dirpath):
                    tracker.record_skip(dirpath, "Locked by another active worker")
                    tel.log_event("LOCKED", pack_name, "-", "-", "-", "Skipped (locked by another worker)")
                    tracker.print_progress(pack_name, "🔒 LOCKED", "Locked by another Colab/worker")
                    continue

                queued_count += 1
                if queued_count == 1:
                    print(f"📦 First pending garment folder found: {pack_name} ({image_count} imgs) -> Dispatching NOW!", flush=True)
                elif queued_count % 25 == 0:
                    print(f"🔍 Scanner update: queued {queued_count} pending garment packs so far...", flush=True)

                work_queue.put((dirpath, image_count))

                if limit and limit > 0 and queued_count >= limit:
                    print(f"🎯 Reached limit of {limit} pack(s).", flush=True)
                    break

        tel.update_batch_state(scanning=False)
        print(f"🔍 Scan complete! Pending packs dispatched: {queued_count}", flush=True)

        # Wait for all queued tasks to finish
        work_queue.join()
    finally:
        stop_heartbeat.set()
        for _ in range(workers):
            work_queue.put(None)
        for t in worker_threads:
            t.join(timeout=5.0)
        if heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=2.0)
        tracker.save_checkpoint(tracker.last_completed_pack or root_folder, "finished", f"queued={queued_count}", force_drive_sync=True)
        tel.update_batch_state(running=False, scanning=False)

    print("\n" + "=" * 80, flush=True)
    print(" 🏁 BATCH RUN COMPLETE", flush=True)
    print(f" Total Packs Discovered: {tracker.discovered}", flush=True)
    print(f" Total Packs Processed:  {tracker.processed}", flush=True)
    print(f" Total Packs Skipped:    {tracker.skipped}", flush=True)
    print(f" Total Packs Failed:     {tracker.failed}", flush=True)
    final_stats = rot.get_stats()
    print(
        f" Final Key Pool Health:  {final_stats['active_keys']}/{final_stats['total_keys']} Active "
        f"({final_stats['exhausted_keys']} Exhausted)",
        flush=True,
    )
    print(f" Progress saved to:      data/batch_progress.json & {drive_chk_path}", flush=True)
    print("=" * 80, flush=True)
    return {
        "total": tracker.discovered,
        "processed": tracker.processed,
        "skipped": tracker.skipped,
        "failed": tracker.failed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concurrent Google Drive Garment Pack Analyzer (1000+ Folders)")
    parser.add_argument("--folder", type=str, required=True, help="Path to Google Drive root folder containing garment packs")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker threads (default: 4)")
    parser.add_argument("--source", type=str, default=None, help="Brand/Source name (auto-detected if omitted)")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Preferred provider (coarena, infron, requesty, groq, numes, tokenharbor, cloudflare, openrouter, gemini)",
    )
    parser.add_argument("--no-skip", action="store_true", help="Re-analyze even if garment-analysis.json or photoshoot.json exists")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit of packs to process")
    parser.add_argument("--order", choices=["forward", "reverse", "random"], default="forward", help="Traversal order across parallel Colabs")
    parser.add_argument("--start-from", type=str, default=None, help="Optional folder/number prefix to jump to (natural numeric sort)")
    args = parser.parse_args()

    run_batch(
        root_folder=args.folder,
        workers=args.workers,
        skip_existing=not args.no_skip,
        custom_source=args.source,
        preferred_provider=args.provider,
        limit=args.limit,
        scan_order=args.order,
        start_from=args.start_from,
    )
