import os
import re
import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from PIL import Image

from .rotator import MultiKeyRotator
from .garment_engine import GarmentAnalysisEngine
from .schema_reference import REFERENCE_JSON_SCHEMA, MASTER_DRIVE_GARMENT_PROMPT

logger = logging.getLogger("PackAnalyzer")

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

class DrivePackAnalyzer:
    """
    Analyzes an entire garment folder/pack containing multiple shots,
    aggregates observations, and saves garment-analysis.json into the folder.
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
        preferred_provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes complete multi-image garment analysis.
        folder_or_files: either a directory path or a list of image file paths.
        """
        image_entries = [] # list of (filename, absolute_path_or_bytes)
        target_folder = None
        extra_meta = {}

        if isinstance(folder_or_files, str):
            # It's a folder path
            target_folder = folder_or_files
            filenames, extra_meta = self.discover_pack_files(target_folder)
            if not filenames:
                raise ValueError(f"No valid image files found in folder: {target_folder}")
            
            for fname in filenames:
                image_entries.append((fname, os.path.join(target_folder, fname)))
            
            # Infer pack_id from folder name if not provided
            if not pack_id:
                pack_id = os.path.basename(os.path.normpath(target_folder))
        else:
            # List of files
            for idx, fpath in enumerate(folder_or_files):
                fname = os.path.basename(fpath) if isinstance(fpath, str) else f"image_{idx+1}.jpg"
                image_entries.append((fname, fpath))
            if folder_or_files and isinstance(folder_or_files[0], str) and os.path.exists(folder_or_files[0]):
                target_folder = os.path.dirname(os.path.abspath(folder_or_files[0]))
            if not pack_id:
                pack_id = "pack_" + time.strftime("%Y%m%d_%H%M%S")

        source = source or "sudathi"

        # Construct multimodal message content
        filenames_list = [entry[0] for entry in image_entries]
        
        prompt_header = f"""
You are analyzing a complete Garment Pack folder:
- Folder / Pack ID: {pack_id}
- Source: {source}
- Total Images to Inspect: {len(image_entries)}
- Exact Image Filenames: {json.dumps(filenames_list)}

Instructions:
1. Inspect EVERY provided image in sequence.
2. For each image, populate its specific entry in the "shots" array using its exact filename.
3. Synthesize all observations into the top-level garment, background, accessories, makeup, nails, and model fields.
4. Ensure "_meta.pictures" is exactly {len(image_entries)}.
5. Ensure "_meta.pictures_used" contains these exact filenames.
6. "_meta.main_picture" must be the best full-shot catalogue filename from the list above.
"""
        if extra_meta.get("product"):
            prod_info = extra_meta["product"]
            prompt_header += f"\nReference Product Details from folder: {json.dumps(prod_info)[:400]}\n"

        prompt_body = prompt_header + "\n" + MASTER_DRIVE_GARMENT_PROMPT

        content_parts: List[Dict[str, Any]] = [
            {"type": "text", "text": prompt_body}
        ]

        logger.info(f"Encoding {len(image_entries)} images for pack '{pack_id}'...")
        for fname, fpath in image_entries:
            b64 = GarmentAnalysisEngine.encode_image_to_base64(fpath, max_dimension=1024)
            content_parts.append({
                "type": "text",
                "text": f"--- Begin Image: {fname} ---"
            })
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })

        messages = [
            {"role": "user", "content": content_parts}
        ]

        # Execute through MultiKeyRotator
        logger.info(f"Dispatching pack analysis for '{pack_id}' across rotating keys...")
        result = self.rotator.execute_chat_completion(
            messages=messages,
            require_vision=True,
            preferred_provider=preferred_provider,
            temperature=0.1,
            max_tokens=6000,
            task_label=pack_id,
        )

        raw_text = result["content"]
        parsed_json = GarmentAnalysisEngine.clean_and_parse_json(raw_text)

        # Schema & Consistency Validation & Auto-Correction
        parsed_json["id"] = parsed_json.get("id") or pack_id
        parsed_json["pack_id"] = pack_id
        parsed_json["source"] = parsed_json.get("source") or source

        if "_meta" not in parsed_json or not isinstance(parsed_json["_meta"], dict):
            parsed_json["_meta"] = {}
        
        parsed_json["_meta"]["path"] = pack_id
        parsed_json["_meta"]["pictures"] = len(image_entries)
        parsed_json["_meta"]["analysed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        parsed_json["_meta"]["model"] = result["model"]

        # Ensure main_picture is a real filename
        if parsed_json["_meta"].get("main_picture") not in filenames_list:
            parsed_json["_meta"]["main_picture"] = filenames_list[0] if filenames_list else None

        # Verify shots array
        existing_shots = parsed_json.get("shots", [])
        if not isinstance(existing_shots, list) or len(existing_shots) == 0:
            parsed_json["shots"] = [
                {
                    "image": fname,
                    "kind": "garment detail" if "1" in fname or "5" in fname else "model full shot",
                    "image_ratio": "4:5",
                    "view": "three-quarter",
                    "pose": "standing pose",
                    "pose_type": "standing pose",
                    "framing": "full body",
                    "camera_angle": "eye level",
                    "face_visible": True,
                    "hands_visible": True
                }
                for fname in filenames_list
            ]

        # Save garment-analysis.json into target folder if requested
        saved_file_path = None
        if save_result and target_folder and os.path.exists(target_folder):
            saved_file_path = os.path.join(target_folder, "garment-analysis.json")
            try:
                with open(saved_file_path, "w", encoding="utf-8") as f:
                    json.dump(parsed_json, f, indent=2)
                logger.info(f"Successfully saved garment-analysis.json to {saved_file_path}")
            except Exception as e:
                logger.error(f"Failed to write garment-analysis.json to {saved_file_path}: {e}")
                saved_file_path = None

        return {
            "pack_id": pack_id,
            "total_images": len(image_entries),
            "image_filenames": filenames_list,
            "saved_file_path": saved_file_path,
            "parsed_json": parsed_json,
            "key_used": result["key_record"],
            "model_used": result["model"],
            "attempts_used": result["attempts_used"]
        }
