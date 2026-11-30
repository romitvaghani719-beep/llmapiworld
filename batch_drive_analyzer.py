import os
import sys
import time
import json
import logging
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from core.rotator import MultiKeyRotator
from core.pack_analyzer import DrivePackAnalyzer, SUPPORTED_IMAGE_EXTS

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("batch_run.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("BatchDriveRunner")

def infer_brand_source(path: str) -> str:
    p = path.lower()
    if "libas" in p:
        return "libas"
    elif "vastralook" in p:
        return "Vastralook Saree"
    elif "sudathi" in p:
        return "sudathi"
    elif "myntra" in p:
        return "myntra"
    elif "ajio" in p:
        return "ajio"
    return "libas"

def find_all_garment_packs(root_dir: str) -> list:
    """
    Recursively scans root_dir and discovers all directories that contain garment images.
    Supports 1,000+ nested or flat folders.
    """
    logger.info(f"Scanning for garment pack folders in: {root_dir}")
    discovered_packs = []
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Exclude hidden or checkpoint folders
        if any(part.startswith(".") for part in dirpath.split(os.sep)):
            continue

        # Count images in this folder
        image_count = sum(1 for f in filenames if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTS)
        if image_count >= 1:
            discovered_packs.append((dirpath, image_count))

    # Sort naturally by folder path
    discovered_packs.sort(key=lambda x: x[0])
    return discovered_packs

class BatchRunTracker:
    def __init__(self, checkpoint_path: str = "data/batch_progress.json"):
        self.checkpoint_path = checkpoint_path
        self._lock = Lock()
        self.processed = 0
        self.skipped = 0
        self.failed = 0
        self.total = 0
        self.start_time = time.time()
        self._load_checkpoint()

    def _load_checkpoint(self):
        try:
            if os.path.exists(self.checkpoint_path):
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.processed = data.get("processed", 0)
                    self.skipped = data.get("skipped", 0)
                    self.failed = data.get("failed", 0)
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}")

    def save_checkpoint(self, last_folder: str, status: str, details: str = ""):
        with self._lock:
            try:
                data = {
                    "total": self.total,
                    "processed": self.processed,
                    "skipped": self.skipped,
                    "failed": self.failed,
                    "last_folder": last_folder,
                    "last_status": status,
                    "last_details": details,
                    "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                logger.error(f"Failed to write checkpoint: {e}")

    def record_skip(self, folder: str):
        with self._lock:
            self.skipped += 1
        self.save_checkpoint(folder, "skipped")

    def record_success(self, folder: str, key_info: str):
        with self._lock:
            self.processed += 1
        self.save_checkpoint(folder, "success", key_info)

    def record_failure(self, folder: str, error_msg: str):
        with self._lock:
            self.failed += 1
        self.save_checkpoint(folder, "failed", error_msg)

    def print_progress(self, current_name: str, status_icon: str, extra: str = ""):
        with self._lock:
            done = self.processed + self.skipped + self.failed
            pct = (done / self.total * 100) if self.total else 0
            elapsed = time.time() - self.start_time
            rate = done / elapsed if elapsed > 0 else 0
            eta_sec = int((self.total - done) / rate) if rate > 0 else 0
            eta_min = eta_sec // 60

            print(
                f"[{done}/{self.total}] ({pct:.1f}%) {status_icon} '{current_name}' | "
                f"✅ {self.processed} done | ⏩ {self.skipped} skip | ❌ {self.failed} fail | "
                f"ETA: ~{eta_min}m | {extra}"
            )

def process_single_pack(
    folder_path: str,
    img_count: int,
    analyzer: DrivePackAnalyzer,
    tracker: BatchRunTracker,
    skip_existing: bool,
    custom_source: str = None,
    preferred_provider: str = None
):
    pack_name = os.path.basename(os.path.normpath(folder_path))
    out_json = os.path.join(folder_path, "garment-analysis.json")

    # Resume Check: skip if garment-analysis.json already exists and is non-empty
    if skip_existing and os.path.exists(out_json):
        try:
            if os.path.getsize(out_json) > 100:
                tracker.record_skip(folder_path)
                tracker.print_progress(pack_name, "⏩", "Already analyzed")
                return {"folder": folder_path, "status": "skipped"}
        except OSError:
            pass

    # Source brand detection
    brand = custom_source or infer_brand_source(folder_path)

    try:
        t0 = time.time()
        result = analyzer.analyze_pack(
            folder_or_files=folder_path,
            pack_id=pack_name,
            source=brand,
            save_result=True,
            preferred_provider=preferred_provider
        )
        elapsed = time.time() - t0
        k = result["key_used"]
        key_str = f"[{k['provider'].upper()}:{k['masked_key']}]"

        tracker.record_success(folder_path, key_str)
        tracker.print_progress(pack_name, "✅", f"{elapsed:.1f}s | {key_str}")
        return {"folder": folder_path, "status": "success", "key": key_str}

    except Exception as e:
        err = str(e)[:100]
        tracker.record_failure(folder_path, err)
        tracker.print_progress(pack_name, "❌", f"Error: {err}")
        return {"folder": folder_path, "status": "failed", "error": str(e)}

def run_batch(
    root_folder: str,
    workers: int = 4,
    skip_existing: bool = True,
    custom_source: str = None,
    preferred_provider: str = None,
    limit: int = None
):
    if not os.path.exists(root_folder):
        logger.error(f"Target root folder does not exist: {root_folder}")
        sys.exit(1)

    rotator = MultiKeyRotator(storage_path="data/keys.json")
    stats = rotator.get_stats()

    print("=" * 80)
    print(" 👗 HERMES-FREELLM HIGH-CONCURRENCY GOOGLE DRIVE BATCH RUNNER")
    print(f" 📂 Target Path:       {root_folder}")
    print(f" 🧵 Parallel Workers:  {workers}")
    print(f" 🔑 Key Pool:          {stats['total_keys']} Total ({stats['active_keys']} Active)")
    print(f" 🏢 Inferred Brand:    {custom_source or infer_brand_source(root_folder)}")
    print("=" * 80)

    packs = find_all_garment_packs(root_folder)
    if not packs:
        print(f"❌ No folders containing images found under: {root_folder}")
        sys.exit(0)

    if limit and limit > 0:
        packs = packs[:limit]

    print(f"🎯 Total Garment Packs Discovered: {len(packs)}\n")

    tracker = BatchRunTracker(checkpoint_path="data/batch_progress.json")
    tracker.total = len(packs)
    analyzer = DrivePackAnalyzer(rotator=rotator)

    # Execute with worker thread pool
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                process_single_pack,
                folder,
                img_cnt,
                analyzer,
                tracker,
                skip_existing,
                custom_source,
                preferred_provider
            ): folder
            for folder, img_cnt in packs
        }

        for fut in as_completed(futures):
            # Results are tracked inside process_single_pack
            pass

    print("\n" + "=" * 80)
    print(" 🏁 1000+ FOLDERS BATCH RUN COMPLETE")
    print(f" Total Packs Processed: {tracker.processed}")
    print(f" Total Packs Skipped:   {tracker.skipped}")
    print(f" Total Packs Failed:    {tracker.failed}")
    final_stats = rotator.get_stats()
    print(f" Final Key Pool Health: {final_stats['active_keys']}/{final_stats['total_keys']} Active ({final_stats['exhausted_keys']} Exhausted)")
    print(f" Progress saved to:     data/batch_progress.json")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concurrent Google Drive Garment Pack Analyzer (1000+ Folders)")
    parser.add_argument("--folder", type=str, required=True, help="Path to Google Drive root folder containing garment packs")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker threads (default: 4)")
    parser.add_argument("--source", type=str, default=None, help="Brand/Source name (auto-detected if omitted: libas, vastralook, sudathi)")
    parser.add_argument("--provider", type=str, default=None, help="Preferred provider (gemini, groq, openrouter)")
    parser.add_argument("--no-skip", action="store_true", help="Re-analyze even if garment-analysis.json exists")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit of packs to process (e.g. for testing 10 packs)")
    args = parser.parse_args()

    run_batch(
        root_folder=args.folder,
        workers=args.workers,
        skip_existing=not args.no_skip,
        custom_source=args.source,
        preferred_provider=args.provider,
        limit=args.limit
    )
