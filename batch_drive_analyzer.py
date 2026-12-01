import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Dict, Optional

from core.pack_analyzer import SUPPORTED_IMAGE_EXTS, DrivePackAnalyzer
from core.rotator import MultiKeyRotator
from core.telemetry import LiveTelemetry, shared_telemetry

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("batch_run.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("BatchDriveRunner")


def infer_brand_source(path: str) -> str:
    p = path.lower()
    for brand in ("fashionnova", "libas", "vastralook", "sudathi", "myntra", "ajio", "zara", "shein", "meesho"):
        if brand in p:
            return "Vastralook Saree" if brand == "vastralook" else brand
    # Fallback to parent folder name if available
    parent = os.path.basename(os.path.dirname(os.path.normpath(path)))
    return parent or "garment_store"


def find_all_garment_packs(root_dir: str) -> list:
    """
    Recursively scans root_dir and discovers all directories that contain garment images.
    Supports 1,000+ nested or flat folders.
    """
    logger.info(f"Scanning for garment pack folders in: {root_dir}")
    discovered_packs = []

    for dirpath, _, filenames in os.walk(root_dir):
        if any(part.startswith(".") for part in dirpath.split(os.sep)):
            continue

        image_count = sum(1 for f in filenames if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS)
        if image_count >= 1:
            discovered_packs.append((dirpath, image_count))

    discovered_packs.sort(key=lambda x: x[0])
    return discovered_packs


class BatchRunTracker:
    def __init__(
        self,
        checkpoint_path: str = "data/batch_progress.json",
        telemetry: Optional[LiveTelemetry] = None,
    ):
        self.checkpoint_path = checkpoint_path
        self.telemetry = telemetry or shared_telemetry
        self._lock = Lock()
        self.processed = 0
        self.skipped = 0
        self.failed = 0
        self.total = 0
        self.start_time = time.time()

    def save_checkpoint(self, last_folder: str, status: str, details: str = "") -> None:
        with self._lock:
            try:
                os.makedirs(os.path.dirname(self.checkpoint_path) or ".", exist_ok=True)
                data = {
                    "total": self.total,
                    "processed": self.processed,
                    "skipped": self.skipped,
                    "failed": self.failed,
                    "last_folder": last_folder,
                    "last_status": status,
                    "last_details": details,
                    "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                logger.error(f"Failed to write checkpoint: {e}")
            self.telemetry.update_batch_state(
                total=self.total,
                processed=self.processed,
                skipped=self.skipped,
                failed=self.failed,
            )

    def record_skip(self, folder: str) -> None:
        with self._lock:
            self.skipped += 1
        self.save_checkpoint(folder, "skipped")

    def record_success(self, folder: str, key_info: str) -> None:
        with self._lock:
            self.processed += 1
        self.save_checkpoint(folder, "success", key_info)

    def record_failure(self, folder: str, error_msg: str) -> None:
        with self._lock:
            self.failed += 1
        self.save_checkpoint(folder, "failed", error_msg)

    def print_progress(self, current_name: str, status_icon: str, extra: str = "") -> None:
        with self._lock:
            done = self.processed + self.skipped + self.failed
            pct = (done / self.total * 100) if self.total else 0
            elapsed = time.time() - self.start_time
            rate = done / elapsed if elapsed > 0 else 0
            eta_sec = int((self.total - done) / rate) if rate > 0 else 0
            eta_min = eta_sec // 60

            print(
                f"[{done}/{self.total}] ({pct:.1f}%) {status_icon} '{current_name}' | "
                f"done={self.processed} | skip={self.skipped} | fail={self.failed} | "
                f"ETA: ~{eta_min}m | {extra}"
            )


def process_single_pack(
    folder_path: str,
    analyzer: DrivePackAnalyzer,
    tracker: BatchRunTracker,
    skip_existing: bool,
    custom_source: Optional[str] = None,
    preferred_provider: Optional[str] = None,
):
    if tracker.telemetry.batch_state.get("stop_requested"):
        return {"folder": folder_path, "status": "stopped"}

    pack_name = os.path.basename(os.path.normpath(folder_path))
    out_json = os.path.join(folder_path, "garment-analysis.json")

    if skip_existing and os.path.exists(out_json):
        try:
            if os.path.getsize(out_json) > 100:
                tracker.record_skip(folder_path)
                tracker.print_progress(pack_name, "SKIP", "Already analyzed")
                return {"folder": folder_path, "status": "skipped"}
        except OSError:
            pass

    brand = custom_source or infer_brand_source(folder_path)

    try:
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
        key_str = f"[{k['provider'].upper()}:{k['masked_key']}]"

        tracker.record_success(folder_path, key_str)
        tracker.print_progress(pack_name, "OK", f"{elapsed:.1f}s | {key_str}")
        return {"folder": folder_path, "status": "success", "key": key_str}

    except Exception as e:
        err = str(e)[:120]
        tracker.record_failure(folder_path, err)
        tracker.print_progress(pack_name, "FAIL", f"Error: {err}")
        return {"folder": folder_path, "status": "failed", "error": str(e)}


def run_batch(
    root_folder: str,
    workers: int = 4,
    skip_existing: bool = True,
    custom_source: Optional[str] = None,
    preferred_provider: Optional[str] = None,
    limit: Optional[int] = None,
    rotator: Optional[MultiKeyRotator] = None,
    telemetry: Optional[LiveTelemetry] = None,
) -> Dict[str, int]:
    if not os.path.exists(root_folder):
        raise FileNotFoundError(f"Target root folder does not exist: {root_folder}")

    tel = telemetry or shared_telemetry
    rot = rotator or MultiKeyRotator(storage_path="data/keys.json", telemetry=tel)
    stats = rot.get_stats()

    print("=" * 80)
    print(" HERMES-FREELLM HIGH-CONCURRENCY GOOGLE DRIVE BATCH RUNNER")
    print(f" Target Path:       {root_folder}")
    print(f" Parallel Workers:  {workers}")
    print(f" Key Pool:          {stats['total_keys']} Total ({stats['active_keys']} Active)")
    print(f" Inferred Brand:    {custom_source or infer_brand_source(root_folder)}")
    print("=" * 80)

    packs = find_all_garment_packs(root_folder)
    if limit and limit > 0:
        packs = packs[:limit]

    tracker = BatchRunTracker(checkpoint_path="data/batch_progress.json", telemetry=tel)
    tracker.total = len(packs)

    tel.update_batch_state(
        running=True,
        root_folder=root_folder,
        total=len(packs),
        processed=0,
        skipped=0,
        failed=0,
        workers=workers,
        started_at=time.time(),
        stop_requested=False,
    )

    if not packs:
        print(f"No folders containing images found under: {root_folder}")
        tel.update_batch_state(running=False)
        return {"total": 0, "processed": 0, "skipped": 0, "failed": 0}

    print(f"Total Garment Packs Discovered: {len(packs)}\n")
    analyzer = DrivePackAnalyzer(rotator=rot)

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_single_pack,
                    folder,
                    analyzer,
                    tracker,
                    skip_existing,
                    custom_source,
                    preferred_provider,
                ): folder
                for folder, _ in packs
            }

            for fut in as_completed(futures):
                fut.result()
    finally:
        tel.update_batch_state(running=False)

    print("\n" + "=" * 80)
    print(" BATCH RUN COMPLETE")
    print(f" Total Packs Processed: {tracker.processed}")
    print(f" Total Packs Skipped:   {tracker.skipped}")
    print(f" Total Packs Failed:    {tracker.failed}")
    final_stats = rot.get_stats()
    print(
        f" Final Key Pool Health: {final_stats['active_keys']}/{final_stats['total_keys']} Active "
        f"({final_stats['exhausted_keys']} Exhausted)"
    )
    print(" Progress saved to:     data/batch_progress.json")
    print("=" * 80)
    return {
        "total": tracker.total,
        "processed": tracker.processed,
        "skipped": tracker.skipped,
        "failed": tracker.failed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concurrent Google Drive Garment Pack Analyzer (1000+ Folders)")
    parser.add_argument("--folder", type=str, required=True, help="Path to Google Drive root folder containing garment packs")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker threads (default: 4)")
    parser.add_argument("--source", type=str, default=None, help="Brand/Source name (auto-detected if omitted)")
    parser.add_argument("--provider", type=str, default=None, help="Preferred provider (coarena, infron, requesty, groq, numes, tokenharbor, cloudflare, openrouter, gemini)")
    parser.add_argument("--no-skip", action="store_true", help="Re-analyze even if garment-analysis.json exists")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit of packs to process")
    args = parser.parse_args()

    run_batch(
        root_folder=args.folder,
        workers=args.workers,
        skip_existing=not args.no_skip,
        custom_source=args.source,
        preferred_provider=args.provider,
        limit=args.limit,
    )
