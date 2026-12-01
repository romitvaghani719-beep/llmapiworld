import base64
import html
import io
import json
import os
from typing import Any, Dict, List, Optional

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _rgb_str(rgb: Any) -> str:
    if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
        r = max(0, min(255, int(rgb[0])))
        g = max(0, min(255, int(rgb[1])))
        b = max(0, min(255, int(rgb[2])))
        return f"rgb({r}, {g}, {b})"
    return "rgb(148, 163, 184)"


def _rgb_hex(rgb: Any) -> str:
    if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
        r = max(0, min(255, int(rgb[0])))
        g = max(0, min(255, int(rgb[1])))
        b = max(0, min(255, int(rgb[2])))
        return f"#{r:02x}{g:02x}{b:02x}".upper()
    return "#94A3B8"


def _esc(val: Any) -> str:
    if val is None:
        return "—"
    return html.escape(str(val))


def _render_color_bar_and_swatches(colors: Optional[List[Dict[str, Any]]], title: str = "") -> str:
    if not colors or not isinstance(colors, list):
        return f"<div class='muted'>No {html.escape(title or 'color')} data available.</div>"

    bar_segments = []
    swatch_items = []
    for c in colors:
        if not isinstance(c, dict):
            continue
        name = _esc(c.get("name", "unknown"))
        rgb = c.get("rgb", [148, 163, 184])
        pct = c.get("percent")
        rgb_css = _rgb_str(rgb)
        hex_code = _rgb_hex(rgb)

        if pct is not None:
            try:
                pct_val = max(0.0, float(pct))
            except (TypeError, ValueError):
                pct_val = 0.0
            bar_segments.append(
                f"<div class='bar-seg' style='width:{pct_val}%;background:{rgb_css};' "
                f"title='{name} ({pct_val:.0f}%) {hex_code}'></div>"
            )
            pct_badge = f"<span class='pct-badge'>{pct_val:.0f}%</span>"
        else:
            pct_badge = ""

        swatch_items.append(
            f"""
            <div class='swatch-chip'>
                <span class='swatch-dot' style='background:{rgb_css};'></span>
                <div class='swatch-meta'>
                    <div class='swatch-name'>{name} {pct_badge}</div>
                    <div class='swatch-code'>{hex_code} &bull; {rgb_css}</div>
                </div>
            </div>
            """
        )

    bar_html = f"<div class='color-bar'>{''.join(bar_segments)}</div>" if bar_segments else ""
    heading = f"<div class='sub-label'>{html.escape(title)}</div>" if title else ""
    return f"{heading}{bar_html}<div class='swatch-grid'>{''.join(swatch_items)}</div>"


def _render_single_color_pill(label: str, color_obj: Optional[Dict[str, Any]]) -> str:
    if not isinstance(color_obj, dict):
        return f"<div class='kv-row'><span>{_esc(label)}</span><span class='muted'>—</span></div>"
    rgb = color_obj.get("rgb", [148, 163, 184])
    rgb_css = _rgb_str(rgb)
    hex_code = _rgb_hex(rgb)
    cname = _esc(color_obj.get("name", "-"))
    return (
        f"<div class='kv-row'><span>{_esc(label)}</span>"
        f"<span class='inline-swatch'><span class='mini-dot' style='background:{rgb_css};'></span>"
        f"{cname} <small>({hex_code})</small></span></div>"
    )


def _image_src(folder_path: Optional[str], filename: str, inline_images: bool, max_thumb_dim: int = 420) -> str:
    if inline_images and folder_path:
        full_path = os.path.join(folder_path, filename)
        if os.path.isfile(full_path):
            try:
                if HAS_PIL:
                    with Image.open(full_path) as img:
                        if img.mode in ("RGBA", "P"):
                            img = img.convert("RGB")
                        w, h = img.size
                        if max(w, h) > max_thumb_dim:
                            scale = max_thumb_dim / max(w, h)
                            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        img.save(buf, format="JPEG", quality=75)
                        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                        return f"data:image/jpeg;base64,{b64}"
                ext = os.path.splitext(filename)[1].lower().lstrip(".") or "jpeg"
                if ext == "jpg":
                    ext = "jpeg"
                with open(full_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                return f"data:image/{ext};base64,{b64}"
            except Exception:
                pass
    return html.escape(filename)


def render_garment_html(
    data: Dict[str, Any],
    folder_path: Optional[str] = None,
    drive_url: str = "",
    inline_images: bool = True,
) -> str:
    """
    Renders a self-contained HTML dashboard report for a garment-analysis.json payload.
    Embeds lightweight JPEG thumbnails when inline_images=True so opening garment-analysis.html
    directly from Google Drive or locally shows every photo cleanly.
    """
    pack_id = _esc(data.get("pack_id") or data.get("id") or "Garment Pack")
    source = _esc(data.get("source", "-"))
    gender = _esc(data.get("gender", "-"))
    image_name = _esc(data.get("image_name", "Garment Analysis Report"))
    image_ratio = _esc(data.get("image_ratio", "-"))
    mood = _esc(data.get("fashion_mood", "-"))

    garment = data.get("garment") or {}
    background = data.get("background") or {}
    accessories = data.get("accessories") or {}
    makeup = data.get("makeup") or {}
    nails = data.get("nails") or {}
    model_info = data.get("model") or {}
    shots = data.get("shots") or []
    meta = data.get("_meta") or {}

    # Drive & Folder Reference Banner
    drive_link_html = (
        f"<a class='drive-btn' href='{html.escape(drive_url)}' target='_blank' rel='noopener'>Open Google Drive Folder</a>"
        if drive_url and drive_url.startswith("http")
        else ""
    )
    folder_disp = _esc(folder_path or meta.get("path") or pack_id)

    # Color sections
    garment_colors_html = _render_color_bar_and_swatches(garment.get("colors"), "Overall Garment Colors")
    upper = garment.get("upper_garment") or {}
    lower = garment.get("lower_garment") or {}
    upper_html = (
        _render_color_bar_and_swatches(upper.get("colors"), f"Upper Garment: {upper.get('name', 'Upper')}")
        if isinstance(upper, dict) and upper.get("colors")
        else "<div class='muted'>Upper Garment: None / Not applicable</div>"
    )
    lower_html = (
        _render_color_bar_and_swatches(lower.get("colors"), f"Lower Garment: {lower.get('name', 'Lower')}")
        if isinstance(lower, dict) and lower.get("colors")
        else "<div class='muted'>Lower Garment: None / Not applicable</div>"
    )
    best_outfit_html = _render_color_bar_and_swatches(garment.get("best_outfit_colors"), "Best Complementary Outfit Colors")

    # Background colors & objects
    bg_colors_html = _render_color_bar_and_swatches(background.get("colors"), "Background Palette")
    bg_objects_html_parts = []
    for obj in background.get("objects") or []:
        if isinstance(obj, dict):
            bg_objects_html_parts.append(
                f"<div class='obj-box'>{_render_color_bar_and_swatches(obj.get('colors'), obj.get('name', 'Object'))}</div>"
            )
    bg_objects_html = "".join(bg_objects_html_parts) or "<div class='muted'>No background objects listed.</div>"

    # Work badges
    work_list = garment.get("work") or []
    work_badges = "".join(f"<span class='pill'>{_esc(w)}</span>" for w in work_list) or "<span class='muted'>None</span>"

    # Accessories breakdown
    acc_summary = accessories.get("summary") or {}
    acc_cards = []
    for key in ("necklace", "earrings", "maang_tikka", "veni", "glasses", "purse", "belt", "watch", "bangles", "bracelet", "ring", "footwear"):
        item = accessories.get(key)
        if not item:
            continue
        if isinstance(item, dict):
            sub_bits = [
                f"{k}: {_esc(v)}"
                for k, v in item.items()
                if k not in ("colors", "stones", "color") and v is not None
            ]
            color_block = ""
            if item.get("colors"):
                color_block = _render_color_bar_and_swatches(item.get("colors"))
            elif item.get("color"):
                color_block = _render_single_color_pill("Color", item.get("color"))
            acc_cards.append(
                f"<div class='sub-card'><strong>{_esc(key.replace('_', ' ').title())}</strong>"
                f"<div class='small-meta'>{' &bull; '.join(sub_bits)}</div>{color_block}</div>"
            )
    acc_html = "".join(acc_cards) or "<div class='muted'>No prominent accessories detected.</div>"

    # Makeup & Nails
    makeup_rows = []
    for mk_key in ("look", "eyeshadow", "eyeliner", "mascara", "lips", "blush", "highlight", "base", "brows"):
        val = makeup.get(mk_key)
        if isinstance(val, dict):
            makeup_rows.append(_render_single_color_pill(mk_key.title(), val))
        else:
            makeup_rows.append(f"<div class='kv-row'><span>{_esc(mk_key.title())}</span><span>{_esc(val)}</span></div>")
    if isinstance(makeup.get("bindi"), dict):
        makeup_rows.append(_render_single_color_pill("Bindi", makeup["bindi"].get("color")))

    nails_rows = [
        f"<div class='kv-row'><span>Shape</span><span>{_esc(nails.get('shape'))}</span></div>",
        f"<div class='kv-row'><span>Length</span><span>{_esc(nails.get('length'))}</span></div>",
        f"<div class='kv-row'><span>Finish</span><span>{_esc(nails.get('finish'))}</span></div>",
        _render_single_color_pill("Nail Color", nails.get("color")),
        _render_single_color_pill("Base Color", nails.get("base_color")),
        f"<div class='kv-row'><span>Notes</span><span>{_esc(nails.get('overall'))}</span></div>",
    ]

    # Suggested poses
    poses_html = "".join(
        f"<div class='pose-pill'>{_esc(p)}</div>" for p in (model_info.get("suggested_poses") or [])
    ) or "<div class='muted'>No suggested poses provided.</div>"

    # Shots gallery cards
    shot_cards = []
    main_pic = meta.get("main_picture")
    for s in shots:
        if not isinstance(s, dict):
            continue
        fname = s.get("image", "")
        src = _image_src(folder_path, fname, inline_images)
        is_main = "<span class='main-badge'>MAIN SHOT</span>" if fname == main_pic else ""
        face_badge = "<span class='tag ok'>Face Visible</span>" if s.get("face_visible") else "<span class='tag'>No Face</span>"
        hands_badge = "<span class='tag ok'>Hands Visible</span>" if s.get("hands_visible") else "<span class='tag'>No Hands</span>"
        shot_cards.append(
            f"""
            <div class='shot-card'>
                <div class='shot-img-wrap'>
                    <img src='{src}' alt='{_esc(fname)}' loading='lazy' onerror="this.style.display='none'"/>
                    {is_main}
                </div>
                <div class='shot-body'>
                    <div class='shot-title'>{_esc(fname)}</div>
                    <div class='shot-sub'>{_esc(s.get('kind'))} &bull; {_esc(s.get('image_ratio'))}</div>
                    <div class='shot-meta'>
                        <div><b>View:</b> {_esc(s.get('view'))}</div>
                        <div><b>Framing:</b> {_esc(s.get('framing'))}</div>
                        <div><b>Pose:</b> {_esc(s.get('pose'))}</div>
                        <div><b>Angle:</b> {_esc(s.get('camera_angle'))}</div>
                    </div>
                    <div class='shot-tags'>{face_badge}{hands_badge}</div>
                </div>
            </div>
            """
        )
    shots_html = "".join(shot_cards) or "<div class='muted'>No shots recorded.</div>"

    # Pictures used summary
    pics_used = meta.get("pictures_used") or {}
    pics_used_rows = "".join(
        f"<div class='kv-row'><span>{_esc(k.title())}</span><span>{_esc(', '.join(v) if isinstance(v, list) else v)}</span></div>"
        for k, v in pics_used.items()
    )

    pretty_json = html.escape(json.dumps(data, indent=2, ensure_ascii=False))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Garment Analysis - {pack_id}</title>
<style>
  :root {{
    --bg: #0b1120;
    --card: #111827;
    --card-2: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #6366f1;
    --accent-2: #a855f7;
    --ok: #10b981;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1320px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #1d4ed8, #7c3aed);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 22px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.35);
  }}
  .hero h1 {{ margin: 0 0 6px 0; font-size: 1.65rem; }}
  .hero-sub {{ color: rgba(255,255,255,0.9); font-size: 0.95rem; }}
  .hero-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .hero-chip {{
    background: rgba(255,255,255,0.16);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
  }}
  .drive-btn {{
    background: #ffffff;
    color: #1e1b4b;
    padding: 10px 18px;
    border-radius: 10px;
    text-decoration: none;
    font-weight: 700;
    font-size: 0.9rem;
    display: inline-block;
  }}
  .path-bar {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 16px;
    margin-bottom: 20px;
    font-size: 0.86rem;
    color: var(--muted);
    word-break: break-all;
  }}
  .path-bar strong {{ color: var(--text); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; margin-bottom: 18px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; margin-bottom: 18px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 18px;
  }}
  .card h2 {{
    margin: 0 0 14px 0;
    font-size: 1.1rem;
    color: #e2e8f0;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }}
  .kv-row {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 6px 0;
    border-bottom: 1px dashed rgba(148,163,184,0.15);
    font-size: 0.9rem;
  }}
  .kv-row span:first-child {{ color: var(--muted); font-weight: 500; }}
  .kv-row span:last-child {{ text-align: right; font-weight: 600; }}
  .sub-label {{ font-size: 0.85rem; font-weight: 700; color: #cbd5e1; margin: 12px 0 6px 0; text-transform: uppercase; letter-spacing: 0.04em; }}
  .color-bar {{
    display: flex;
    height: 18px;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
    margin-bottom: 10px;
  }}
  .bar-seg {{ height: 100%; }}
  .swatch-grid {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 8px; }}
  .swatch-chip {{
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--card-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 12px;
  }}
  .swatch-dot {{
    width: 26px;
    height: 26px;
    border-radius: 50%;
    border: 2px solid rgba(255,255,255,0.35);
    flex-shrink: 0;
  }}
  .swatch-name {{ font-size: 0.88rem; font-weight: 700; text-transform: capitalize; }}
  .swatch-code {{ font-size: 0.74rem; color: var(--muted); }}
  .pct-badge {{
    background: rgba(99,102,241,0.25);
    color: #c7d2fe;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.76rem;
    margin-left: 4px;
  }}
  .inline-swatch {{ display: inline-flex; align-items: center; gap: 6px; }}
  .mini-dot {{ width: 14px; height: 14px; border-radius: 50%; border: 1px solid rgba(255,255,255,0.4); display: inline-block; }}
  .pill {{
    display: inline-block;
    background: rgba(168,85,247,0.2);
    border: 1px solid rgba(168,85,247,0.45);
    color: #e9d5ff;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    margin: 3px 4px 3px 0;
  }}
  .pose-pill {{
    background: var(--card-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 0.84rem;
    margin-bottom: 6px;
  }}
  .sub-card, .obj-box {{
    background: rgba(30,41,59,0.55);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 10px;
  }}
  .small-meta {{ font-size: 0.8rem; color: var(--muted); margin: 4px 0 8px 0; }}
  .shots-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 14px;
  }}
  .shot-card {{
    background: var(--card-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}
  .shot-img-wrap {{ position: relative; background: #020617; min-height: 160px; display: flex; align-items: center; justify-content: center; }}
  .shot-img-wrap img {{ width: 100%; height: 220px; object-fit: cover; display: block; }}
  .main-badge {{
    position: absolute;
    top: 8px;
    left: 8px;
    background: var(--ok);
    color: #022c22;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 3px 8px;
    border-radius: 6px;
  }}
  .shot-body {{ padding: 12px; }}
  .shot-title {{ font-weight: 700; font-size: 0.92rem; }}
  .shot-sub {{ font-size: 0.78rem; color: #a5b4fc; margin-bottom: 8px; }}
  .shot-meta {{ font-size: 0.78rem; color: var(--muted); }}
  .shot-tags {{ display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; }}
  .tag {{ font-size: 0.7rem; padding: 2px 7px; border-radius: 6px; background: #334155; color: #cbd5e1; }}
  .tag.ok {{ background: rgba(16,185,129,0.2); color: #6ee7b7; }}
  .muted {{ color: var(--muted); font-size: 0.88rem; }}
  pre.json-box {{
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    overflow-x: auto;
    font-size: 0.82rem;
    color: #e2e8f0;
    max-height: 460px;
  }}
  .copy-btn {{
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    cursor: pointer;
    font-weight: 600;
    margin-bottom: 10px;
  }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <div>
      <h1>{pack_id}</h1>
      <div class="hero-sub">{image_name}</div>
      <div class="hero-chips">
        <span class="hero-chip">Brand: {source}</span>
        <span class="hero-chip">Gender: {gender}</span>
        <span class="hero-chip">Mood: {mood}</span>
        <span class="hero-chip">Ratio: {image_ratio}</span>
        <span class="hero-chip">Pictures: {_esc(meta.get('pictures', len(shots)))}</span>
        <span class="hero-chip">Model: {_esc(meta.get('model', '-'))}</span>
      </div>
    </div>
    <div>{drive_link_html}</div>
  </div>

  <div class="path-bar">
    <strong>Drive / Folder Reference:</strong> {folder_disp} &bull; <strong>Analysed At:</strong> {_esc(meta.get('analysed_at', '-'))}
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Garment Details</h2>
      <div class="kv-row"><span>Name</span><span>{_esc(garment.get('name'))}</span></div>
      <div class="kv-row"><span>Category / Family</span><span>{_esc(garment.get('category'))} / {_esc(garment.get('category_family'))}</span></div>
      <div class="kv-row"><span>Occasion</span><span>{_esc(garment.get('occasion'))}</span></div>
      <div class="kv-row"><span>Fabric</span><span>{_esc(garment.get('fabric'))}</span></div>
      <div class="kv-row"><span>Upload Shows</span><span>{_esc(garment.get('upload_shows'))}</span></div>
      <div class="kv-row"><span>Design Pattern</span><span>{_esc(garment.get('design_pattern'))}</span></div>
      <div class="kv-row"><span>Design Description</span><span>{_esc(garment.get('design_description'))}</span></div>
      <div class="kv-row"><span>Work Level</span><span>{_esc(garment.get('work_level'))}</span></div>
      <div class="kv-row"><span>Work Description</span><span>{_esc(garment.get('work_description'))}</span></div>
      <div class="sub-label">Work & Embellishments</div>
      <div>{work_badges}</div>
    </div>

    <div class="card">
      <h2>Garment Color Palette & Percentages</h2>
      {garment_colors_html}
      {upper_html}
      {lower_html}
      {best_outfit_html}
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Background & Environment</h2>
      <div class="kv-row"><span>Name</span><span>{_esc(background.get('name'))}</span></div>
      <div class="kv-row"><span>Environment / Type</span><span>{_esc(background.get('environment'))} / {_esc(background.get('type'))}</span></div>
      <div class="kv-row"><span>Temperature / Busy</span><span>{_esc(background.get('temperature'))} / {_esc(background.get('busy'))}</span></div>
      <div class="kv-row"><span>Mood / Lighting</span><span>{_esc(background.get('mood'))} / {_esc(background.get('lighting'))}</span></div>
      {_render_single_color_pill("Accent Color", background.get("accent_color"))}
      {bg_colors_html}
      <div class="sub-label">Background Objects</div>
      {bg_objects_html}
    </div>

    <div class="card">
      <h2>Accessories</h2>
      <div class="kv-row"><span>Summary Look</span><span>{_esc(acc_summary.get('look'))} / {_esc(acc_summary.get('style'))}</span></div>
      <div class="kv-row"><span>Weight / Metal</span><span>{_esc(acc_summary.get('weight'))} / {_esc(acc_summary.get('metal'))}</span></div>
      <div class="sub-label">Detected Items</div>
      {acc_html}
    </div>
  </div>

  <div class="grid-3">
    <div class="card">
      <h2>Model & Poses</h2>
      <div class="kv-row"><span>Ethnicity</span><span>{_esc(model_info.get('ethnicity'))}</span></div>
      <div class="kv-row"><span>Skin Tone / Age</span><span>{_esc(model_info.get('skin_tone'))} / {_esc(model_info.get('age_approx'))}</span></div>
      <div class="kv-row"><span>Body Type</span><span>{_esc(model_info.get('body_type'))}</span></div>
      <div class="kv-row"><span>View / Pose</span><span>{_esc(model_info.get('view'))} / {_esc(model_info.get('pose'))}</span></div>
      <div class="kv-row"><span>Framing / Angle</span><span>{_esc(model_info.get('framing'))} / {_esc(model_info.get('camera_angle'))}</span></div>
      <div class="kv-row"><span>Shot Type</span><span>{_esc(model_info.get('shot_type'))}</span></div>
      <div class="sub-label">Suggested Poses</div>
      {poses_html}
    </div>

    <div class="card">
      <h2>Makeup</h2>
      {''.join(makeup_rows)}
    </div>

    <div class="card">
      <h2>Nails & Meta</h2>
      {''.join(nails_rows)}
      <div class="sub-label">Pictures Used Map</div>
      {pics_used_rows}
    </div>
  </div>

  <div class="card">
    <h2>Analyzed Shots ({len(shots)})</h2>
    <div class="shots-grid">{shots_html}</div>
  </div>

  <div class="card">
    <h2>Raw JSON Data (garment-analysis.json)</h2>
    <button class="copy-btn" onclick="navigator.clipboard.writeText(document.getElementById('rawJson').innerText);this.innerText='Copied!';">Copy JSON</button>
    <pre id="rawJson" class="json-box">{pretty_json}</pre>
  </div>
</div>
</body>
</html>
"""
