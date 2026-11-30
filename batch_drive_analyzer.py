import os
import argparse
import sys
import time
from core.rotator import MultiKeyRotator
from core.pack_analyzer import DrivePackAnalyzer

def run_batch_drive_analysis(
    root_folder: str,
    skip_existing: bool = True,
    source_name: str = "sudathi",
    preferred_provider: str = None
):
    if not os.path.exists(root_folder):
        print(f"❌ Error: Root folder does not exist: {root_folder}")
        sys.exit(1)

    rotator = MultiKeyRotator(storage_path="data/keys.json")
    stats = rotator.get_stats()
    print("=" * 70)
    print(" 👗 HERMES-FREELLM GOOGLE DRIVE BATCH GARMENT ANALYZER")
    print(f" 📂 Target Root Directory: {root_folder}")
    print(f" 🔑 Available API Keys: {stats['total_keys']} ({stats['active_keys']} Active)")
    print("=" * 70)

    analyzer = DrivePackAnalyzer(rotator=rotator)

    # Check if root_folder is a single pack folder or a directory containing multiple pack folders
    subdirs = [os.path.join(root_folder, d) for d in sorted(os.listdir(root_folder)) if os.path.isdir(os.path.join(root_folder, d))]

    pack_folders = []
    if subdirs:
        # It's a parent folder containing multiple packs
        pack_folders = subdirs
    else:
        # Check if root_folder itself contains images
        pack_folders = [root_folder]

    print(f"🔍 Discovered {len(pack_folders)} pack folder(s) to process.\n")

    processed = 0
    skipped = 0
    failed = 0

    for idx, folder in enumerate(pack_folders, 1):
        pack_name = os.path.basename(os.path.normpath(folder))
        out_json_path = os.path.join(folder, "garment-analysis.json")

        if skip_existing and os.path.exists(out_json_path):
            print(f"[{idx}/{len(pack_folders)}] ⏩ Skipping '{pack_name}': garment-analysis.json already exists.")
            skipped += 1
            continue

        print(f"\n[{idx}/{len(pack_folders)}] 🚀 Analyzing Pack: '{pack_name}'...")
        try:
            start_time = time.time()
            result = analyzer.analyze_pack(
                folder_or_files=folder,
                pack_id=pack_name,
                source=source_name,
                save_result=True,
                preferred_provider=preferred_provider
            )
            elapsed = time.time() - start_time
            print(f"  ✅ Completed in {elapsed:.1f}s | Images: {result['total_images']} | Key Used: [{result['key_used']['provider'].upper()}:{result['key_used']['masked_key']}]")
            print(f"  💾 Saved to: {result['saved_file_path']}")
            processed += 1
        except Exception as e:
            print(f"  ❌ Failed pack '{pack_name}': {e}")
            failed += 1

    print("\n" + "=" * 70)
    print(" 🏁 BATCH PROCESSING COMPLETE SUMMARY")
    print(f" Total Packs Processed: {processed}")
    print(f" Total Packs Skipped:   {skipped}")
    print(f" Total Packs Failed:    {failed}")
    final_stats = rotator.get_stats()
    print(f" Key Pool Health:       {final_stats['active_keys']}/{final_stats['total_keys']} Active")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Google Drive Garment Pack Analyzer")
    parser.add_argument("--folder", type=str, required=True, help="Google Drive or local folder path containing garment packs")
    parser.add_argument("--no-skip", action="store_true", help="Re-analyze even if garment-analysis.json already exists")
    parser.add_argument("--source", type=str, default="sudathi", help="Brand/Source name (default: sudathi)")
    parser.add_argument("--provider", type=str, default=None, help="Preferred provider (gemini, groq, openrouter)")
    args = parser.parse_args()

    run_batch_drive_analysis(
        root_folder=args.folder,
        skip_existing=not args.no_skip,
        source_name=args.source,
        preferred_provider=args.provider
    )
