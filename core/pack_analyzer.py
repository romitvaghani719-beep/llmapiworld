import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image, ImageFilter, ImageStat

from .garment_engine import GarmentAnalysisEngine
from .html_renderer import render_garment_html
from .rotator import MultiKeyRotator
from .schema_reference import MASTER_DRIVE_GARMENT_PROMPT, normalize_pack_schema

logger = logging.getLogger("PackAnalyzer")

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _get_drive_folder_url(folder_path: Optional[str]) -> str:
    if not folder_path:
        return ""
    try:
        if hasattr(os, "getxattr"):
            raw = os.getxattr(folder_path, "user.drive.id")
            drive_id = raw.decode("utf-8", errors="ignore").strip()
            if drive_id:
                return f"https://drive.google.com/drive/folders/{drive_id}"
    except Exception:
        pass
    return ""


def _image_signature(image_src: Any) -> Tuple[Optional[List[int]], float]:
    """Returns (64-pixel grayscale fingerprint, detail sharpness) for fast deduplication & selection."""
    try:
        if isinstance(image_src, str) and os.path.isfile(image_src):
            with Image.open(image_src) as im:
                gray = im.convert("L")
                thumb = list(gray.resize((8, 8), Image.Resampling.BILINEAR).getdata())
                edges = gray.resize((96, 96), Image.Resampling.BILINEAR).filter(ImageFilter.FIND_EDGES)
                sharp = float(ImageStat.Stat(edges).stddev[0])
                return thumb, sharp
        if isinstance(image_src, Image.Image):
            gray = image_src.convert("L")
            thumb = list(gray.resize((8, 8), Image.Resampling.BILINEAR).getdata())
            edges = gray.resize((96, 96), Image.Resampling.BILINEAR).filter(ImageFilter.FIND_EDGES)
            sharp = float(ImageStat.Stat(edges).stddev[0])
            return thumb, sharp
    except Exception:
        pass
    return None, 0.0


def _sample_images(image_entries: List[Tuple[str, Any]], max_images: int = 5) -> List[Tuple[str, Any]]:
    """
    Deduplicates near-identical angles and selects up to max_images diverse, sharp shots
    (covering front/main, back, close-up/detail, side, and evenly spaced views) while
    preserving original folder ordering.
    """
    if len(image_entries) <= max_images:
        return image_entries

    # Score & deduplicate near-identical thumbnails (L1 distance <= 4.5 per pixel)
    kept_indices: List[int] = []
    kept_sigs: List[Tuple[Optional[List[int]], float]] = []
    sigs: List[Tuple[Optional[List[int]], float]] = [_image_signature(src) for _, src in image_entries]

    for idx, (thumb, sharp) in enumerate(sigs):
        if thumb is None:
            kept_indices.append(idx)
            kept_sigs.append((thumb, sharp))
            continue
        dup_pos = None
        for k_pos, (k_thumb, k_sharp) in enumerate(kept_sigs):
            if k_thumb is None:
                continue
            avg_diff = sum(abs(a - b) for a, b in zip(thumb, k_thumb)) / 64.0
            if avg_diff <= 4.5:
                dup_pos = k_pos
                break
        if dup_pos is None:
            kept_indices.append(idx)
            kept_sigs.append((thumb, sharp))
        elif sharp > kept_sigs[dup_pos][1]:
            kept_indices[dup_pos] = idx
            kept_sigs[dup_pos] = (thumb, sharp)

    pool = kept_indices if len(kept_indices) >= max_images else list(range(len(image_entries)))
    if len(pool) <= max_images:
        return [image_entries[i] for i in sorted(pool)]

    selected: List[int] = []
    role_keywords = (
        ("front", "main", "hero", "1"),
        ("back", "rear"),
        ("detail", "close", "zoom", "border", "fabric", "embroider", "texture"),
        ("side", "full", "angle"),
    )
    for kws in role_keywords:
        best_idx = None
        best_score = -1.0
        for idx in pool:
            if idx in selected:
                continue
            fname_l = image_entries[idx][0].lower()
            if any(kw in fname_l for kw in kws):
                sc = sigs[idx][1]
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
        if best_idx is not None and len(selected) < max_images:
            selected.append(best_idx)

    # Always include sharpest overall if main wasn't picked, then fill remaining slots evenly by spread
    if len(selected) < max_images and pool:
        if not selected:
            sharpest = max(pool, key=lambda i: (sigs[i][1], -i))
            selected.append(sharpest)
        remaining = [i for i in pool if i not in selected]
        needed = max_images - len(selected)
        if remaining and needed > 0:
            if len(remaining) <= needed:
                selected.extend(remaining)
            else:
                step = (len(remaining) - 1) / max(1, needed - 1) if needed > 1 else 0
                for n in range(needed):
                    pick_pos = min(len(remaining) - 1, round(n * step)) if needed > 1 else len(remaining) // 2
                    chosen_idx = remaining[pick_pos]
                    if chosen_idx not in selected:
                        selected.append(chosen_idx)
        for i in pool:
            if len(selected) >= max_images:
                break
            if i not in selected:
                selected.append(i)

    return [image_entries[i] for i in sorted(selected[:max_images])]


class DrivePackAnalyzer:
    """
    Analyzes an entire garment folder/pack containing multiple shots,
    aggregates observations, and saves garment-analysis.json + garment-analysis.html into the folder.
    """

    def __init__(self, rotator: MultiKeyRotator):
        self.rotator = rotator

    @staticmethod
    def discover_pack_files(folder_path: str) -> Tuple[List[str], Dict[str, Any]]:
        """
        Scans a folder, collects all valid images, and reads product.json/photoshoot.json if present.
        """
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        image_files = []
        extra_metadata = {}

        for item in sorted(os.listdir(folder_path)):
            full_path = os.path.join(folder_path, item)
            if not os.path.isfile(full_path):
                continue

            ext = os.path.splitext(item)[1].lower()
            if ext in SUPPORTED_IMAGE_EXTS:
                image_files.append(item)
            elif item.lower() == "product.json":
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        extra_metadata["product"] = json.load(f)
                except Exception as e:
                    logger.warning(f"Could not read product.json: {e}")
            elif item.lower() == "photoshoot.json":
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        extra_metadata["photoshoot"] = json.load(f)
                except Exception as e:
                    logger.warning(f"Could not read photoshoot.json: {e}")

        return image_files, extra_metadata

    def analyze_pack(
        self,
        folder_or_files: Union[str, List[str]],
        pack_id: Optional[str] = None,
        source: Optional[str] = None,
        save_result: bool = True,
        preferred_provider: Optional[str] = None,
        max_parse_retries: int = 2,
    ) -> Dict[str, Any]:
        """
        Executes complete multi-image garment analysis.
        Retries on malformed/truncated JSON and never writes broken error JSON to Drive.
        """
        image_entries: List[Tuple[str, Any]] = []
        target_folder: Optional[str] = None
        extra_meta: Dict[str, Any] = {}

        if isinstance(folder_or_files, str):
            target_folder = folder_or_files
            filenames, extra_meta = self.discover_pack_files(target_folder)
            if not filenames:
                raise ValueError(f"No valid image files found in folder: {target_folder}")

            for fname in filenames:
                image_entries.append((fname, os.path.join(target_folder, fname)))

            if not pack_id:
                pack_id = os.path.basename(os.path.normpath(target_folder))
        else:
            for idx, fpath in enumerate(folder_or_files):
                fname = os.path.basename(fpath) if isinstance(fpath, str) else f"image_{idx + 1}.jpg"
                image_entries.append((fname, fpath))
            if folder_or_files and isinstance(folder_or_files[0], str) and os.path.exists(folder_or_files[0]):
                target_folder = os.path.dirname(os.path.abspath(folder_or_files[0]))
            if not pack_id:
                pack_id = "pack_" + time.strftime("%Y%m%d_%H%M%S")

        source = source or "fashionnova"
        filenames_list = [entry[0] for entry in image_entries]

        # Sample up to 5 representative images if folder has 6+ images so every vision provider accepts it
        sampled_entries = _sample_images(image_entries, max_images=5)
        sampled_names = [e[0] for e in sampled_entries]

        prompt_header = f"""
You are analyzing a complete Garment Pack folder:
- Folder / Pack ID: {pack_id}
- Source: {source}
- Total Images in Folder: {len(image_entries)}
- All Actual Image Filenames in Folder: {json.dumps(filenames_list)}
- Images Visually Attached Below ({len(sampled_entries)} key angles): {json.dumps(sampled_names)}

Instructions:
1. Inspect EVERY attached image carefully.
2. Populate the "shots" array using actual filenames from the folder (you may summarize non-attached angles consistently based on the garment).
3. Synthesize all observations into garment, background, accessories, makeup, nails, and model fields.
4. Ensure "_meta.pictures" is exactly {len(image_entries)} and "_meta.main_picture" is an actual filename from above.
5. Output VALID, COMPLETE, COMPACT JSON (no indentation) so nothing gets cut off.
"""
        if extra_meta.get("product"):
            prod_info = extra_meta["product"]
            prompt_header += f"\nReference Product Details from folder: {json.dumps(prod_info)[:350]}\n"

        prompt_body = prompt_header + "\n" + MASTER_DRIVE_GARMENT_PROMPT

        content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt_body}]

        logger.debug(f"Encoding {len(sampled_entries)}/{len(image_entries)} images for pack '{pack_id}'...")
        for fname, fpath in sampled_entries:
            b64 = GarmentAnalysisEngine.encode_image_to_base64(fpath, max_dimension=768)
            content_parts.append({"type": "text", "text": f"--- Image: {fname} ---"})
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        messages = [{"role": "user", "content": content_parts}]

        parsed_json: Optional[Dict[str, Any]] = None
        result: Optional[Dict[str, Any]] = None
        last_parse_err = ""
        bad_json_providers: set = set()

        for parse_attempt in range(1, max_parse_retries + 2):
            result = self.rotator.execute_chat_completion(
                messages=messages,
                require_vision=True,
                preferred_provider=preferred_provider,
                temperature=0.1,
                max_tokens=8192,
                task_label=pack_id,
                exclude_providers=bad_json_providers or None,
            )

            used_prov = str((result.get("key_record") or {}).get("provider") or "").strip().lower()
            used_key_id = (result.get("key_record") or {}).get("key_id")
            used_model = str(result.get("model") or "")
            used_latency = result.get("latency_sec")

            raw_text = result["content"]
            candidate = GarmentAnalysisEngine.clean_and_parse_json(raw_text)

            if isinstance(candidate, dict) and "error" not in candidate and isinstance(candidate.get("garment"), dict):
                self.rotator.report_quality_outcome(
                    provider=used_prov,
                    model=used_model,
                    valid_json=True,
                    key_id=used_key_id,
                    latency_sec=used_latency,
                )
                parsed_json = candidate
                break

            self.rotator.report_quality_outcome(
                provider=used_prov,
                model=used_model,
                valid_json=False,
                key_id=used_key_id,
                latency_sec=used_latency,
            )
            if used_prov:
                bad_json_providers.add(used_prov)

            last_parse_err = candidate.get("error", "Missing 'garment' object in parsed JSON") if isinstance(candidate, dict) else "Non-dict output"
            logger.warning(f"Pack '{pack_id}' parse attempt {parse_attempt} invalid ({last_parse_err}); retrying...")

        if parsed_json is None or result is None:
            raise RuntimeError(f"Model returned invalid/incomplete JSON after {max_parse_retries + 1} attempts: {last_parse_err}")

        now_ts = int(time.time())
        analysed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))
        api_provider = str((result.get("key_record") or {}).get("provider") or "").strip().lower()
        normalized_json = normalize_pack_schema(
            parsed=parsed_json,
            pack_id=pack_id,
            source=source,
            filenames_list=filenames_list,
            model_name=result["model"],
            analysed_at=analysed_at,
            api_provider=api_provider,
            analysed_timestamp=now_ts,
        )

        # Save garment-analysis.json AND garment-analysis.html into target folder
        saved_file_path = None
        saved_html_path = None
        drive_url = _get_drive_folder_url(target_folder)

        if save_result and target_folder and os.path.exists(target_folder):
            saved_file_path = os.path.join(target_folder, "garment-analysis.json")
            saved_html_path = os.path.join(target_folder, "garment-analysis.html")
            try:
                with open(saved_file_path, "w", encoding="utf-8") as f:
                    json.dump(normalized_json, f, indent=2, ensure_ascii=False)
                logger.debug(f"Saved garment-analysis.json -> {saved_file_path}")
            except Exception as e:
                logger.error(f"Failed to write garment-analysis.json to {saved_file_path}: {e}")
                saved_file_path = None

            try:
                html_doc = render_garment_html(
                    normalized_json,
                    folder_path=target_folder,
                    drive_url=drive_url,
                    inline_images=True,
                )
                with open(saved_html_path, "w", encoding="utf-8") as f:
                    f.write(html_doc)
                logger.debug(f"Saved garment-analysis.html -> {saved_html_path}")
            except Exception as e:
                logger.error(f"Failed to write garment-analysis.html to {saved_html_path}: {e}")
                saved_html_path = None

        return {
            "pack_id": pack_id,
            "total_images": len(image_entries),
            "image_filenames": filenames_list,
            "saved_file_path": saved_file_path,
            "saved_html_path": saved_html_path,
            "drive_url": drive_url,
            "parsed_json": normalized_json,
            "key_used": result["key_record"],
            "provider_used": api_provider,
            "model_used": result["model"],
            "analysed_at": analysed_at,
            "timestamp": now_ts,
            "attempts_used": result["attempts_used"],
        }
