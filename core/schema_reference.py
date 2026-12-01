import json
import time
from typing import Dict, Any, Optional

# Exact reference JSON structure provided for garment analysis
REFERENCE_JSON_SCHEMA = {
  "id": "0008_70485S163",
  "pack_id": "0008_70485S163",
  "source": "sudathi",
  "gender": "women",
  "image_name": "Cream silk saree with gold floral border garden courtyard portrait",
  "image_ratio": "4:5",
  "fashion_mood": "festive ethnic",
  "garment": {
    "name": "cream floral printed saree with gold border and blouse",
    "category": "Saree",
    "category_family": "saree",
    "occasion": "festive",
    "fabric": "silk",
    "upload_shows": "worn by a person",
    "upper_garment": {
      "name": "blouse",
      "colors": [
        {
          "name": "cream",
          "rgb": [245, 238, 225],
          "percent": 90
        },
        {
          "name": "gold",
          "rgb": [212, 178, 130],
          "percent": 10
        }
      ]
    },
    "lower_garment": {
      "name": "saree",
      "colors": [
        {
          "name": "cream",
          "rgb": [245, 238, 225],
          "percent": 60
        },
        {
          "name": "gold",
          "rgb": [212, 178, 130],
          "percent": 30
        },
        {
          "name": "pink",
          "rgb": [220, 100, 150],
          "percent": 10
        }
      ]
    },
    "additional_cloth": None,
    "colors": [
      {
        "name": "cream",
        "rgb": [245, 238, 225],
        "percent": 70
      },
      {
        "name": "gold",
        "rgb": [212, 178, 130],
        "percent": 25
      },
      {
        "name": "pink",
        "rgb": [220, 100, 150],
        "percent": 5
      }
    ],
    "design_pattern": "floral",
    "design_description": "a floral pattern with pink flowers and green leaves on a cream background",
    "work": [
      "embroidery",
      "zari"
    ],
    "work_level": "medium",
    "work_description": "the work sits on the border and scattered motifs",
    "best_outfit_colors": [
      {"name": "red", "rgb": [200, 50, 50]},
      {"name": "green", "rgb": [50, 150, 50]},
      {"name": "purple", "rgb": [150, 50, 150]},
      {"name": "black", "rgb": [20, 20, 20]},
      {"name": "white", "rgb": [255, 255, 255]},
      {"name": "gold", "rgb": [200, 180, 50]}
    ]
  },
  "background": {
    "name": "heritage interior with wooden door and yellow floor",
    "style_code": None,
    "environment": "indoor",
    "type": "heritage interior",
    "temperature": "warm",
    "busy": "plain",
    "mood": "elegant",
    "lighting": "golden hour",
    "colors": [
      {"name": "beige", "rgb": [240, 230, 200], "percent": 60},
      {"name": "dark brown", "rgb": [50, 30, 20], "percent": 25},
      {"name": "yellow", "rgb": [200, 180, 50], "percent": 10},
      {"name": "blue", "rgb": [60, 80, 120], "percent": 5}
    ],
    "accent_color": {
      "name": "yellow",
      "rgb": [200, 180, 50]
    },
    "objects": [
      {
        "name": "wooden door",
        "colors": [{"name": "dark brown", "rgb": [50, 30, 20], "percent": 100}]
      },
      {
        "name": "floor",
        "colors": [
          {"name": "beige", "rgb": [240, 230, 200], "percent": 70},
          {"name": "yellow", "rgb": [200, 180, 50], "percent": 30}
        ]
      },
      {
        "name": "wall",
        "colors": [
          {"name": "beige", "rgb": [240, 230, 200], "percent": 50},
          {"name": "blue", "rgb": [60, 80, 120], "percent": 50}
        ]
      }
    ]
  },
  "accessories": {
    "summary": {
      "weight": "medium",
      "style": "pearl",
      "look": "traditional",
      "metal": "gold"
    },
    "necklace": {
      "name": "necklace",
      "subtype": "layered",
      "weight": "medium",
      "style": "pearl",
      "metal": "gold",
      "stones": [
        {"name": "pearl", "color": "white", "rgb": [245, 240, 235]}
      ],
      "colors": [
        {"name": "white", "rgb": [245, 240, 235], "percent": 85},
        {"name": "gold", "rgb": [210, 180, 140], "percent": 15}
      ]
    },
    "earrings": {
      "name": "earrings",
      "subtype": "drop",
      "weight": "light",
      "style": "pearl",
      "metal": "gold",
      "stones": [
        {"name": "pearl", "color": "white", "rgb": [245, 240, 235]}
      ],
      "colors": [
        {"name": "white", "rgb": [245, 240, 235], "percent": 90},
        {"name": "gold", "rgb": [210, 180, 140], "percent": 10}
      ]
    },
    "maang_tikka": None,
    "veni": None,
    "glasses": None,
    "purse": None,
    "belt": None,
    "watch": None,
    "bangles": {
      "name": "bangles",
      "color": {"name": "white", "rgb": [245, 240, 235]}
    },
    "bracelet": None,
    "ring": {
      "name": "ring",
      "color": {"name": "gold", "rgb": [210, 180, 140]}
    },
    "footwear": None
  },
  "makeup": {
    "look": "bridal",
    "eyeshadow": None,
    "eyeliner": None,
    "mascara": None,
    "lips": None,
    "blush": None,
    "highlight": None,
    "base": None,
    "brows": None,
    "bindi": {
      "name": "bindi",
      "color": {"name": "red", "rgb": [178, 34, 34]}
    }
  },
  "nails": {
    "shape": "oval",
    "length": "medium",
    "color": {"name": "gold", "rgb": [212, 175, 55]},
    "base_color": {"name": "nude", "rgb": [255, 248, 235]},
    "art": None,
    "finish": "glossy",
    "accent_nails": None,
    "overall": "The nails are medium length with a glossy gold finish and a nude base."
  },
  "model": {
    "ethnicity": "South Asian",
    "skin_tone": "fair",
    "body_type": "slim",
    "age_approx": "24-30",
    "view": "three-quarter",
    "pose": "Front side - standing pose - holding the pallu",
    "pose_type": "standing pose",
    "framing": "full body",
    "camera_angle": "eye level",
    "shot_type": "full length catalogue shot",
    "suggested_poses": [
      "Full body - standing with hands clasped at waist - showcasing saree drape",
      "Three-quarter view - slight turn to side - highlighting saree border",
      "Close up - head and shoulders - focusing on jewelry and blouse",
      "Full body - walking forward - showing saree movement",
      "Full body - standing with one hand on hip - accentuating saree pleats"
    ]
  },
  "shots": [
    {
      "image": "70485S163_1.jpg",
      "kind": "garment detail",
      "image_ratio": "4:5",
      "view": None,
      "pose": None,
      "pose_type": None,
      "framing": None,
      "camera_angle": None,
      "face_visible": False,
      "hands_visible": False
    }
  ],
  "_meta": {
    "path": "0008_70485S163",
    "model": "Qwen/Qwen3.5-4B",
    "api_provider": "openrouter",
    "parts": [
      "garment",
      "background",
      "accessories",
      "beauty",
      "model"
    ],
    "analysed_at": "2026-11-11T13:01:36Z",
    "timestamp": 1794402096,
    "pictures": 5,
    "main_picture": "70485S163_2.jpg",
    "pictures_used": {
      "garment": ["70485S163_1.jpg"],
      "person": ["70485S163_2.jpg"],
      "background": ["70485S163_2.jpg"],
      "accessories": ["70485S163_2.jpg"],
      "beauty": ["70485S163_2.jpg"]
    }
  }
}

MASTER_DRIVE_GARMENT_PROMPT = """
Analyze every image in the provided Google Drive garment folder by opening and visually inspecting the actual images. Images may show the same garment from different angles, details, models, and backgrounds. Combine all observations into ONE accurate JSON file named `garment-analysis.json` and save it in the same folder.

Do not guess from filenames, invent details, or skip images. Use images as the source of truth. Ignore irrelevant information. If a detail is genuinely not visible, use null only where allowed by the schema.

Use EXACTLY the JSON schema and key order from my provided reference JSON. Do not rename, remove, or add keys. Maintain all data types, valid JSON, and the same structure.

Important:
- Populate arrays with actual information whenever applicable. Never leave arrays empty unnecessarily.
- "work", "best_outfit_colors", "suggested_poses", "shots", "background.objects", and "pictures_used" must contain useful analyzed data wherever applicable.
- Use null for genuinely missing/unobservable optional information.
- Never use [] merely because you are uncertain. Analyze the images and provide the best supported information.
- Keep descriptions short, factual, and in English.
- Color names and RGB values must match the images; RGB range is 0–255.
- Color percentages should approximately total 100%.
- Analyze garment, fabric, pattern, colors, work, background, model, pose, accessories, makeup, nails, and every visible detail.
- Analyze each image separately in the "shots" array and combine all images for the main garment analysis.
- "pictures" must equal the number of images inspected.
- "main_picture" must be an actual image filename from the provided pack.
- "pictures_used" must contain actual filenames from the folder.
- Do not invent image filenames.
- Preserve the complete _meta structure.

Strict formatting rule:
Output ONLY valid COMPACT raw JSON (single line or minimal whitespace, NO indentation) so the entire object completes cleanly without truncation. No markdown codeblock fences (no ```json or ```). Start with { and end with }.

Reference JSON schema:
""" + json.dumps(REFERENCE_JSON_SCHEMA, separators=(",", ":"))


ORDERED_TOP_KEYS = [
    "id",
    "pack_id",
    "source",
    "gender",
    "image_name",
    "image_ratio",
    "fashion_mood",
    "garment",
    "background",
    "accessories",
    "makeup",
    "nails",
    "model",
    "shots",
    "_meta",
]


def normalize_pack_schema(
    parsed: Dict[str, Any],
    pack_id: str,
    source: str,
    filenames_list: list,
    model_name: str,
    analysed_at: str,
    api_provider: str = "",
    analysed_timestamp: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Rebuilds parsed dict into the exact reference key order and ensures
    mandatory structural keys (including _meta, shots, accessories, makeup, nails, model) are present.
    """
    ordered: Dict[str, Any] = {}

    defaults: Dict[str, Any] = {
        "id": pack_id,
        "pack_id": pack_id,
        "source": source,
        "gender": parsed.get("gender") or "women",
        "image_name": parsed.get("image_name") or pack_id.replace("_", " "),
        "image_ratio": parsed.get("image_ratio") or "2:3",
        "fashion_mood": parsed.get("fashion_mood") or "casual",
        "garment": parsed.get("garment") if isinstance(parsed.get("garment"), dict) else {},
        "background": parsed.get("background") if isinstance(parsed.get("background"), dict) else {},
        "accessories": parsed.get("accessories") if isinstance(parsed.get("accessories"), dict) else {
            "summary": {"weight": None, "style": None, "look": None, "metal": None},
            "necklace": None, "earrings": None, "maang_tikka": None, "veni": None,
            "glasses": None, "purse": None, "belt": None, "watch": None,
            "bangles": None, "bracelet": None, "ring": None, "footwear": None,
        },
        "makeup": parsed.get("makeup") if isinstance(parsed.get("makeup"), dict) else {
            "look": None, "eyeshadow": None, "eyeliner": None, "mascara": None,
            "lips": None, "blush": None, "highlight": None, "base": None,
            "brows": None, "bindi": None,
        },
        "nails": parsed.get("nails") if isinstance(parsed.get("nails"), dict) else {
            "shape": None, "length": None, "color": None, "base_color": None,
            "art": None, "finish": None, "accent_nails": None, "overall": None,
        },
        "model": parsed.get("model") if isinstance(parsed.get("model"), dict) else {
            "ethnicity": None, "skin_tone": None, "body_type": None, "age_approx": None,
            "view": None, "pose": None, "pose_type": None, "framing": None,
            "camera_angle": None, "shot_type": None, "suggested_poses": [],
        },
    }

    dict_sections = {"garment", "background", "accessories", "makeup", "nails", "model"}
    for k in ORDERED_TOP_KEYS:
        if k in ("shots", "_meta"):
            continue
        val = parsed.get(k)
        if k in dict_sections:
            ordered[k] = val if isinstance(val, dict) else defaults[k]
        else:
            ordered[k] = val if val is not None else defaults.get(k)

    # Ensure nested section dicts remain dicts even on loose model outputs
    if not isinstance(ordered["accessories"].get("summary"), dict):
        raw_sum = ordered["accessories"].get("summary")
        ordered["accessories"]["summary"] = {
            "weight": None,
            "style": str(raw_sum) if isinstance(raw_sum, str) else None,
            "look": None,
            "metal": None,
        }
    if not isinstance(ordered["garment"].get("work"), list):
        ordered["garment"]["work"] = []
    if not isinstance(ordered["model"].get("suggested_poses"), list):
        ordered["model"]["suggested_poses"] = []

    # Ensure id/pack_id/source accuracy
    ordered["id"] = pack_id
    ordered["pack_id"] = pack_id
    ordered["source"] = parsed.get("source") or source

    # Shots normalization
    existing_shots = parsed.get("shots")
    if isinstance(existing_shots, list) and len(existing_shots) > 0:
        ordered["shots"] = existing_shots
    else:
        ordered["shots"] = [
            {
                "image": fname,
                "kind": "model full shot",
                "image_ratio": ordered.get("image_ratio") or "2:3",
                "view": (ordered.get("model") or {}).get("view") or "front",
                "pose": (ordered.get("model") or {}).get("pose") or "standing pose",
                "pose_type": (ordered.get("model") or {}).get("pose_type") or "standing pose",
                "framing": (ordered.get("model") or {}).get("framing") or "full body",
                "camera_angle": (ordered.get("model") or {}).get("camera_angle") or "eye level",
                "face_visible": True,
                "hands_visible": True,
            }
            for fname in filenames_list
        ]

    # _meta normalization
    meta = dict(parsed.get("_meta") or {}) if isinstance(parsed.get("_meta"), dict) else {}
    meta["path"] = pack_id
    meta["model"] = model_name
    if api_provider:
        meta["api_provider"] = api_provider
    elif not meta.get("api_provider"):
        meta["api_provider"] = "unknown"
    meta["parts"] = meta.get("parts") or ["garment", "background", "accessories", "beauty", "model"]
    meta["analysed_at"] = analysed_at
    meta["timestamp"] = analysed_timestamp if analysed_timestamp is not None else int(time.time())
    meta["pictures"] = len(filenames_list)
    if meta.get("main_picture") not in filenames_list:
        meta["main_picture"] = filenames_list[0] if filenames_list else None
    pics_used = meta.get("pictures_used") if isinstance(meta.get("pictures_used"), dict) else {}
    if not pics_used and filenames_list:
        main_p = meta["main_picture"]
        pics_used = {
            "garment": filenames_list,
            "person": [main_p],
            "background": [main_p],
            "accessories": [main_p],
            "beauty": [main_p],
        }
    meta["pictures_used"] = pics_used
    ordered["_meta"] = meta
    return ordered
