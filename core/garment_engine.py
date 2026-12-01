import os
import re
import io
import json
import base64
from typing import Dict, Any, Optional, Union
from PIL import Image

from .rotator import MultiKeyRotator
from .session import SessionManager

DEFAULT_GARMENT_PROMPT = """
You are an expert AI fashion and textile analyst.
Analyze the provided garment image thoroughly and extract all garment attributes into a valid JSON object matching the exact format specified below.

Strict Output Rules:
1. Return ONLY the JSON object. Do not include markdown codeblocks (no ```json or ```), explanations, or preamble.
2. Ensure all fields are filled based on visual evidence in the image.
3. Be specific with fabric textures, silhouette cuts, colors, and design details.

Target JSON Schema:
{
  "garment_category": "string (e.g., T-Shirt, Evening Dress, Denim Jeans, Blazer, Hoodie, Kurta)",
  "sub_category": "string",
  "gender_target": "Men | Women | Unisex | Kids",
  "colors": {
    "primary": "string",
    "secondary": ["string"],
    "palette_family": "string (e.g., Pastel, Earthy, Monochrome, Vibrant, Jewel tones)"
  },
  "fabric_material": {
    "primary_estimate": "string (e.g., 100% Cotton, Silk Chiffon, Heavyweight Denim, Wool Blend)",
    "texture": "string (e.g., Ribbed, Smooth, Coarse, Brushed, Sheer)",
    "weight_feel": "Lightweight | Medium | Heavyweight"
  },
  "style_and_cut": {
    "fit": "Slim | Regular | Relaxed | Oversized | Tailored",
    "neckline_or_collar": "string (e.g., Crew Neck, V-Neck, Notch Lapel, Mandarin Collar, Sweetheart)",
    "sleeve_type": "string (e.g., Sleeveless, Short Sleeve, Raglan, Bishop Sleeve, Long Sleeve)",
    "closure_type": "string (e.g., Button-down, Concealed Zipper, Pullover, Wrap)",
    "pattern_print": "string (e.g., Solid, Floral, Pinstripe, Plaid, Houndstooth, Abstract)",
    "hemline": "string (e.g., Straight, Asymmetrical, Cropped, Midi, Floor-length)"
  },
  "occasions": ["string (e.g., Casual Daily, Business Formal, Evening Gala, Athletic)"],
  "care_instructions_estimate": ["string (e.g., Cold Machine Wash, Hand Wash, Dry Clean Only)"],
  "condition_and_quality": {
    "estimated_grade": "Pristine / New | Good | Distressed / Vintage",
    "visible_defects": ["string (e.g., None, Fraying, Stains, Loose threads)"],
    "craftsmanship_notes": "string"
  },
  "confidence_score": 0.95,
  "summary": "Brief 1-2 sentence overall visual description of the garment"
}
"""

class GarmentAnalysisEngine:
    def __init__(self, rotator: MultiKeyRotator, session_manager: Optional[SessionManager] = None):
        self.rotator = rotator
        self.session_manager = session_manager or SessionManager()

    @staticmethod
    def encode_image_to_base64(image_input: Union[str, bytes, Image.Image], max_dimension: int = 1200) -> str:
        """
        Accepts file path, bytes, or PIL Image, optimizes it, and returns base64 string.
        """
        if isinstance(image_input, str):
            if os.path.exists(image_input):
                img = Image.open(image_input)
            elif image_input.startswith("data:image"):
                # Already base64 data URI
                return image_input.split(",", 1)[-1]
            else:
                return image_input
        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, Image.Image):
            img = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        # Convert RGBA to RGB for JPEG compression
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")

        # Downscale if exceeding max_dimension to save bandwidth and avoid API payload caps
        w, h = img.size
        if max(w, h) > max_dimension:
            scale = max_dimension / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def clean_and_parse_json(raw_text: str) -> Dict[str, Any]:
        """
        Extracts and parses JSON object from model response, stripping any surrounding markdown fences.
        """
        text = raw_text.strip()
        # Remove markdown code block fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
        text = text.strip()

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback: extract substring between first { and last }
            match = re.search(r"(\{.*\})", text, re.DOTALL)
            if match:
                extracted = match.group(1)
                try:
                    return json.loads(extracted)
                except json.JSONDecodeError:
                    pass

        # If completely unparseable, wrap in fallback dict
        return {
            "error": "Failed to parse model output as strict JSON",
            "raw_output": raw_text
        }

    def analyze_garment(
        self,
        image_input: Union[str, bytes, Image.Image],
        custom_prompt: Optional[str] = None,
        custom_json_schema: Optional[str] = None,
        session_id: Optional[str] = None,
        preferred_provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes garment analysis with automatic multi-key rotation and context retention.
        """
        # Prepare session
        if not session_id:
            session_id = self.session_manager.create_session(title="Garment Analysis")

        base64_img = self.encode_image_to_base64(image_input)

        # Build prompt
        prompt = custom_prompt.strip() if custom_prompt else DEFAULT_GARMENT_PROMPT
        if custom_json_schema:
            prompt += f"\n\nPlease ensure your response strictly follows this JSON format:\n{custom_json_schema}"

        # Record user turn in persistent session
        self.session_manager.add_message(
            session_id=session_id,
            role="user",
            content=prompt,
            images=[f"data:image/jpeg;base64,{base64_img}"]
        )

        # Retrieve full conversation messages for the LLM
        messages = self.session_manager.get_messages_for_llm(session_id)

        # Execute through rotating multi-key pool (guaranteeing vision support)
        response_result = self.rotator.execute_chat_completion(
            messages=messages,
            require_vision=True,
            preferred_provider=preferred_provider,
            temperature=0.1,
            task_label=f"single_{session_id}",
        )

        raw_content = response_result["content"]
        parsed_json = self.clean_and_parse_json(raw_content)

        # Record assistant response in session store so follow-up conversations have full context
        self.session_manager.add_message(
            session_id=session_id,
            role="assistant",
            content=json.dumps(parsed_json, indent=2)
        )

        return {
            "session_id": session_id,
            "parsed_json": parsed_json,
            "raw_text": raw_content,
            "key_used": response_result["key_record"],
            "model_used": response_result["model"],
            "attempts_used": response_result["attempts_used"]
        }
