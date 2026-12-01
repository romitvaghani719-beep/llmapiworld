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
        return f"<div class='muted'>No {html.escape(title or 'color')} data.</div>"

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
            f"<div class='swatch-chip'>"
            f"<span class='swatch-dot' style='background:{rgb_css};'></span>"
            f"<div class='swatch-meta'>"
            f"<div class='swatch-name'>{name} {pct_badge}</div>"
            f"<div class='swatch-code'>{hex_code} &bull; {rgb_css}</div>"
            f"</div></div>"
        )

    bar_html = f"<div class='color-bar'>{''.join(bar_segments)}</div>" if bar_segments else ""
    heading = f"<div class='sub-label'>{html.escape(title)}</div>" if title else ""
    return f"{heading}{bar_html}<div class='swatch-grid'>{''.join(swatch_items)}</div>"


def _render_single_color_pill(label: str, color_obj: Optional[Dict[str, Any]], item_name: Optional[str] = None) -> str:
    if not isinstance(color_obj, dict):
        if item_name:
            return f"<div class='kv-row'><span>{_esc(label)}</span><span>{_esc(item_name)}</span></div>"
        return f"<div class='kv-row'><span>{_esc(label)}</span><span class='muted'>—</span></div>"

    # Unwrap nested {"name": "...", "color": {"name": "...", "rgb": [...]}} if present
    nested_color = color_obj.get("color") if isinstance(color_obj.get("color"), dict) else None
    if nested_color:
        desc = item_name or color_obj.get("name")
        c_dict = nested_color
    else:
        desc = item_name
        c_dict = color_obj

    rgb = c_dict.get("rgb", [148, 163, 184])
    rgb_css = _rgb_str(rgb)
    hex_code = _rgb_hex(rgb)
    cname = _esc(c_dict.get("name", "-"))
    prefix = f"{_esc(desc)} &mdash; " if desc else ""
    return (
        f"<div class='kv-row'><span>{_esc(label)}</span>"
        f"<span class='inline-swatch'>{prefix}<span class='mini-dot' style='background:{rgb_css};'></span>"
        f"<span>{cname} <small>({hex_code})</small></span></span></div>"
    )


def _image_src(folder_path: Optional[str], filename: str, inline_images: bool, max_thumb_dim: int = 480) -> str:
    if inline_images and folder_path and filename:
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
                        img.save(buf, format="JPEG", quality=78)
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
    Renders a space-optimized Split-Screen Garment Analysis Dashboard:
    - LEFT STICKY SIDEBAR: Main garment reference photo, interactive shot thumbnail switcher,
      Drive folder link & path, pack metadata, and quick garment color swatches.
    - RIGHT ANALYTICS WORKSPACE: Compact KPI cards, full garment details, color percentages,
      background, accessories, makeup (with true RGB swatches), nails, model & poses, shots table, and raw JSON.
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

    drive_link_html = (
        f"<a class='drive-btn' href='{html.escape(drive_url)}' target='_blank' rel='noopener'>Open Google Drive Folder &nearr;</a>"
        if drive_url and drive_url.startswith("http")
        else ""
    )
    folder_disp = _esc(folder_path or meta.get("path") or pack_id)

    # Resolve shots & main picture for Left Sticky Reference Panel
    main_pic = meta.get("main_picture") or (shots[0].get("image") if shots and isinstance(shots[0], dict) else "")
    shot_srcs: List[Dict[str, Any]] = []
    main_src = ""
    for s in shots:
        if not isinstance(s, dict):
            continue
        fname = s.get("image", "")
        src = _image_src(folder_path, fname, inline_images)
        if fname == main_pic or not main_src:
            main_src = src
        shot_srcs.append({"shot": s, "fname": fname, "src": src})

    # Left panel thumbnails
    thumb_buttons = []
    for item in shot_srcs:
        fname = item["fname"]
        src = item["src"]
        s = item["shot"]
        active_cls = "active" if fname == main_pic else ""
        caption = _esc(s.get("view") or s.get("kind") or fname)
        thumb_buttons.append(
            f"<button type='button' class='thumb-btn {active_cls}' "
            f"onclick=\"selectRefShot(this, '{src}', '{_esc(fname)} — {_esc(s.get('kind'))} ({_esc(s.get('view'))})')\">"
            f"<img src='{src}' alt='{_esc(fname)}' loading='lazy' onerror=\"this.style.opacity='0.2'\"/>"
            f"<span>{_esc(fname)}<br/><small>{caption}</small></span>"
            f"</button>"
        )
    thumbs_html = "".join(thumb_buttons) or "<div class='muted'>No images available.</div>"

    # Color sections
    garment_colors_html = _render_color_bar_and_swatches(garment.get("colors"), "Overall Garment Colors")
    upper = garment.get("upper_garment") or {}
    lower = garment.get("lower_garment") or {}
    upper_html = (
        _render_color_bar_and_swatches(upper.get("colors"), f"Upper: {upper.get('name', 'Upper')}")
        if isinstance(upper, dict) and upper.get("colors")
        else "<div class='kv-row'><span>Upper Garment</span><span class='muted'>None / Not applicable</span></div>"
    )
    lower_html = (
        _render_color_bar_and_swatches(lower.get("colors"), f"Lower: {lower.get('name', 'Lower')}")
        if isinstance(lower, dict) and lower.get("colors")
        else "<div class='kv-row'><span>Lower Garment</span><span class='muted'>None / Not applicable</span></div>"
    )
    best_outfit_html = _render_color_bar_and_swatches(garment.get("best_outfit_colors"), "Best Complementary Outfit Colors")

    # Background colors & objects
    bg_colors_html = _render_color_bar_and_swatches(background.get("colors"), "Background Palette")
    bg_objects_parts = []
    for obj in background.get("objects") or []:
        if isinstance(obj, dict):
            bg_objects_parts.append(
                f"<div class='obj-box'>{_render_color_bar_and_swatches(obj.get('colors'), obj.get('name', 'Object'))}</div>"
            )
    bg_objects_html = "".join(bg_objects_parts) or "<div class='muted'>No background objects listed.</div>"

    # Work badges
    work_list = garment.get("work") or []
    work_badges = "".join(f"<span class='pill'>{_esc(w)}</span>" for w in work_list) or "<span class='muted'>None</span>"

    # Accessories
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

    # Makeup (properly unwrapping nested item["color"])
    makeup_rows = []
    for mk_key in ("look", "eyeshadow", "eyeliner", "mascara", "lips", "blush", "highlight", "base", "brows", "bindi"):
        val = makeup.get(mk_key)
        if isinstance(val, dict):
            makeup_rows.append(_render_single_color_pill(mk_key.title(), val))
        else:
            makeup_rows.append(f"<div class='kv-row'><span>{_esc(mk_key.title())}</span><span>{_esc(val)}</span></div>")

    # Nails
    nails_rows = [
        f"<div class='kv-row'><span>Shape / Length</span><span>{_esc(nails.get('shape'))} / {_esc(nails.get('length'))}</span></div>",
        f"<div class='kv-row'><span>Finish</span><span>{_esc(nails.get('finish'))}</span></div>",
        _render_single_color_pill("Nail Color", nails.get("color")),
        _render_single_color_pill("Base Color", nails.get("base_color")),
        f"<div class='kv-row'><span>Notes</span><span>{_esc(nails.get('overall'))}</span></div>",
    ]

    # Suggested poses
    poses_html = "".join(
        f"<div class='pose-pill'>{_esc(p)}</div>" for p in (model_info.get("suggested_poses") or [])
    ) or "<div class='muted'>No suggested poses provided.</div>"

    # Shots compact breakdown table + mini cards
    shot_rows_html = []
    for item in shot_srcs:
        s = item["shot"]
        fname = item["fname"]
        src = item["src"]
        is_main = "<span class='main-tag'>MAIN</span>" if fname == main_pic else ""
        face_badge = "<span class='tag ok'>Face</span>" if s.get("face_visible") else "<span class='tag'>No Face</span>"
        hands_badge = "<span class='tag ok'>Hands</span>" if s.get("hands_visible") else "<span class='tag'>No Hands</span>"
        shot_rows_html.append(
            f"<tr onclick=\"selectRefShot(null, '{src}', '{_esc(fname)} — {_esc(s.get('kind'))}')\" style='cursor:pointer;'>"
            f"<td><img class='tbl-thumb' src='{src}' alt='{_esc(fname)}' onerror=\"this.style.display='none'\"/></td>"
            f"<td><b>{_esc(fname)}</b> {is_main}<br/><small class='muted'>{_esc(s.get('kind'))} &bull; {_esc(s.get('image_ratio'))}</small></td>"
            f"<td>{_esc(s.get('view'))}<br/><small class='muted'>{_esc(s.get('framing'))} / {_esc(s.get('camera_angle'))}</small></td>"
            f"<td>{_esc(s.get('pose'))}</td>"
            f"<td>{face_badge} {hands_badge}</td>"
            f"</tr>"
        )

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
<title>Garment Dashboard - {pack_id}</title>
<style>
  :root {{
    --bg: #090d16;
    --panel: #111827;
    --panel-2: #1e293b;
    --border: #2b384e;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #6366f1;
    --ok: #10b981;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 14px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 13.5px;
    line-height: 1.45;
  }}
  .top-bar {{
    background: linear-gradient(135deg, #1d4ed8, #6d28d9);
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .top-bar h1 {{ margin: 0; font-size: 1.25rem; letter-spacing: -0.01em; }}
  .top-sub {{ color: rgba(255,255,255,0.88); font-size: 0.86rem; margin-top: 2px; }}
  .top-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }}
  .chip {{
    background: rgba(255,255,255,0.16);
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
  }}
  .drive-btn {{
    background: #ffffff;
    color: #1e1b4b;
    padding: 8px 14px;
    border-radius: 8px;
    text-decoration: none;
    font-weight: 700;
    font-size: 0.84rem;
    white-space: nowrap;
  }}

  /* SPLIT WORKSPACE: Left Reference Sidebar + Right Full Analysis */
  .workspace {{
    display: grid;
    grid-template-columns: 370px minmax(0, 1fr);
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 980px) {{
    .workspace {{ grid-template-columns: 1fr; }}
  }}
  .left-sidebar {{
    position: sticky;
    top: 12px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .right-main {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }}

  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }}
  .card h2 {{
    margin: 0 0 10px 0;
    font-size: 0.96rem;
    color: #e2e8f0;
    border-bottom: 1px solid var(--border);
    padding-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  /* Left Reference Image Viewer */
  .ref-stage {{
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    text-align: center;
  }}
  .ref-stage img {{
    width: 100%;
    max-height: 410px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
    background: #020617;
  }}
  .ref-caption {{
    padding: 6px 10px;
    font-size: 0.78rem;
    color: #cbd5e1;
    background: #0f172a;
    border-top: 1px solid var(--border);
  }}
  .thumbs-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin-top: 8px;
  }}
  .thumb-btn {{
    background: var(--panel-2);
    border: 2px solid transparent;
    border-radius: 8px;
    padding: 3px;
    color: var(--text);
    cursor: pointer;
    text-align: center;
    transition: border-color 0.15s;
  }}
  .thumb-btn.active, .thumb-btn:hover {{ border-color: var(--accent); }}
  .thumb-btn img {{
    width: 100%;
    height: 62px;
    object-fit: cover;
    border-radius: 5px;
    display: block;
  }}
  .thumb-btn span {{ display: block; font-size: 0.68rem; margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .thumb-btn small {{ color: var(--muted); font-size: 0.64rem; }}

  .path-box {{
    font-size: 0.76rem;
    color: var(--muted);
    word-break: break-all;
    background: var(--panel-2);
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
  }}

  /* Right Side Grids */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 1100px) {{ .kpi-row {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }}
  .kpi-label {{ font-size: 0.72rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 0.98rem; font-weight: 700; margin-top: 2px; color: #f1f5f9; }}

  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 1150px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}

  .kv-row {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 5px 0;
    border-bottom: 1px dashed rgba(148,163,184,0.14);
    font-size: 0.84rem;
  }}
  .kv-row span:first-child {{ color: var(--muted); font-weight: 500; flex-shrink: 0; }}
  .kv-row span:last-child {{ text-align: right; font-weight: 600; }}
  .sub-label {{ font-size: 0.75rem; font-weight: 700; color: #cbd5e1; margin: 10px 0 5px 0; text-transform: uppercase; letter-spacing: 0.04em; }}

  .color-bar {{
    display: flex;
    height: 15px;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
    margin-bottom: 7px;
  }}
  .bar-seg {{ height: 100%; }}
  .swatch-grid {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }}
  .swatch-chip {{
    display: flex;
    align-items: center;
    gap: 7px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 8px;
  }}
  .swatch-dot {{
    width: 20px;
    height: 20px;
    border-radius: 50%;
    border: 2px solid rgba(255,255,255,0.35);
    flex-shrink: 0;
  }}
  .swatch-name {{ font-size: 0.8rem; font-weight: 700; text-transform: capitalize; }}
  .swatch-code {{ font-size: 0.69rem; color: var(--muted); }}
  .pct-badge {{
    background: rgba(99,102,241,0.28);
    color: #c7d2fe;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 0.7rem;
    margin-left: 3px;
  }}
  .inline-swatch {{ display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; justify-content: flex-end; }}
  .mini-dot {{ width: 13px; height: 13px; border-radius: 50%; border: 1px solid rgba(255,255,255,0.45); display: inline-block; flex-shrink: 0; }}
  .pill {{
    display: inline-block;
    background: rgba(168,85,247,0.2);
    border: 1px solid rgba(168,85,247,0.45);
    color: #e9d5ff;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    margin: 2px 4px 2px 0;
  }}
  .pose-pill {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 0.8rem;
    margin-bottom: 5px;
  }}
  .sub-card, .obj-box {{
    background: rgba(30,41,59,0.55);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 10px;
    margin-bottom: 8px;
  }}
  .small-meta {{ font-size: 0.76rem; color: var(--muted); margin: 2px 0 6px 0; }}

  /* Shots Table */
  .shots-table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  .shots-table th {{ text-align: left; color: var(--muted); padding: 6px 8px; border-bottom: 1px solid var(--border); font-size: 0.74rem; text-transform: uppercase; }}
  .shots-table td {{ padding: 6px 8px; border-bottom: 1px dashed rgba(148,163,184,0.14); vertical-align: middle; }}
  .shots-table tr:hover {{ background: rgba(99,102,241,0.1); }}
  .tbl-thumb {{ width: 40px; height: 52px; object-fit: cover; border-radius: 5px; border: 1px solid var(--border); }}
  .main-tag {{ background: var(--ok); color: #022c22; font-size: 0.65rem; font-weight: 800; padding: 1px 5px; border-radius: 4px; margin-left: 4px; }}
  .tag {{ font-size: 0.69rem; padding: 2px 6px; border-radius: 5px; background: #334155; color: #cbd5e1; display: inline-block; }}
  .tag.ok {{ background: rgba(16,185,129,0.2); color: #6ee7b7; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
  pre.json-box {{
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px;
    overflow-x: auto;
    font-size: 0.78rem;
    color: #e2e8f0;
    max-height: 420px;
    margin: 0;
  }}
  .copy-btn {{
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 7px;
    padding: 5px 12px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.78rem;
  }}
</style>
</head>
<body>
  <div class="top-bar">
    <div>
      <h1>{pack_id}</h1>
      <div class="top-sub">{image_name}</div>
      <div class="top-chips">
        <span class="chip">Brand: {source}</span>
        <span class="chip">Gender: {gender}</span>
        <span class="chip">Mood: {mood}</span>
        <span class="chip">Ratio: {image_ratio}</span>
        <span class="chip">Images: {_esc(meta.get('pictures', len(shots)))}</span>
        <span class="chip">LLM: {_esc(meta.get('model', '-'))}</span>
      </div>
    </div>
    <div>{drive_link_html}</div>
  </div>

  <div class="workspace">
    <!-- LEFT STICKY REFERENCE PANEL -->
    <aside class="left-sidebar">
      <div class="card">
        <h2>Garment &amp; Pack Reference <span class="muted">{_esc(len(shot_srcs))} shots</span></h2>
        <div class="ref-stage">
          <img id="mainRefImg" src="{main_src}" alt="{pack_id}" />
          <div id="mainRefCaption" class="ref-caption">{_esc(main_pic)} &mdash; Main Reference Shot</div>
        </div>
        <div class="thumbs-grid">{thumbs_html}</div>
      </div>

      <div class="card">
        <h2>Garment Color Reference</h2>
        {garment_colors_html}
        {best_outfit_html}
      </div>

      <div class="card">
        <h2>Drive &amp; Meta Reference</h2>
        <div class="path-box"><b>Folder:</b> {folder_disp}</div>
        <div class="kv-row" style="margin-top:6px;"><span>Analysed At</span><span>{_esc(meta.get('analysed_at', '-'))}</span></div>
        <div class="kv-row"><span>Main Picture</span><span>{_esc(meta.get('main_picture', '-'))}</span></div>
        <div class="sub-label">Pictures Used Map</div>
        {pics_used_rows}
      </div>
    </aside>

    <!-- RIGHT ANALYTICS DASHBOARD -->
    <main class="right-main">
      <div class="kpi-row">
        <div class="kpi"><div class="kpi-label">Category / Family</div><div class="kpi-val">{_esc(garment.get('category'))} / {_esc(garment.get('category_family'))}</div></div>
        <div class="kpi"><div class="kpi-label">Fabric &amp; Occasion</div><div class="kpi-val">{_esc(garment.get('fabric'))} &bull; {_esc(garment.get('occasion'))}</div></div>
        <div class="kpi"><div class="kpi-label">Pattern &amp; Work Level</div><div class="kpi-val">{_esc(garment.get('design_pattern'))} ({_esc(garment.get('work_level'))})</div></div>
        <div class="kpi"><div class="kpi-label">Model &amp; Shot</div><div class="kpi-val">{_esc(model_info.get('ethnicity'))} &bull; {_esc(model_info.get('framing'))}</div></div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>Garment Construction &amp; Design</h2>
          <div class="kv-row"><span>Garment Name</span><span>{_esc(garment.get('name'))}</span></div>
          <div class="kv-row"><span>Upload Shows</span><span>{_esc(garment.get('upload_shows'))}</span></div>
          <div class="kv-row"><span>Design Pattern</span><span>{_esc(garment.get('design_pattern'))}</span></div>
          <div class="kv-row"><span>Design Description</span><span>{_esc(garment.get('design_description'))}</span></div>
          <div class="kv-row"><span>Work Level</span><span>{_esc(garment.get('work_level'))}</span></div>
          <div class="kv-row"><span>Work Description</span><span>{_esc(garment.get('work_description'))}</span></div>
          <div class="sub-label">Work &amp; Embellishments</div>
          <div>{work_badges}</div>
          <div class="sub-label">Upper &amp; Lower Garment Breakdown</div>
          {upper_html}
          {lower_html}
        </div>

        <div class="card">
          <h2>Background &amp; Studio Environment</h2>
          <div class="kv-row"><span>Name</span><span>{_esc(background.get('name'))}</span></div>
          <div class="kv-row"><span>Environment / Type</span><span>{_esc(background.get('environment'))} / {_esc(background.get('type'))}</span></div>
          <div class="kv-row"><span>Temperature / Busy</span><span>{_esc(background.get('temperature'))} / {_esc(background.get('busy'))}</span></div>
          <div class="kv-row"><span>Mood / Lighting</span><span>{_esc(background.get('mood'))} / {_esc(background.get('lighting'))}</span></div>
          {_render_single_color_pill("Accent Color", background.get("accent_color"))}
          {bg_colors_html}
          <div class="sub-label">Background Objects</div>
          {bg_objects_html}
        </div>
      </div>

      <div class="grid-3">
        <div class="card">
          <h2>Accessories</h2>
          <div class="kv-row"><span>Summary</span><span>{_esc(acc_summary.get('look'))} / {_esc(acc_summary.get('style'))}</span></div>
          <div class="kv-row"><span>Weight / Metal</span><span>{_esc(acc_summary.get('weight'))} / {_esc(acc_summary.get('metal'))}</span></div>
          <div class="sub-label">Detected Items</div>
          {acc_html}
        </div>

        <div class="card">
          <h2>Makeup &amp; Beauty</h2>
          {''.join(makeup_rows)}
        </div>

        <div class="card">
          <h2>Nails &amp; Model Profile</h2>
          {''.join(nails_rows)}
          <div class="sub-label">Model Details</div>
          <div class="kv-row"><span>Ethnicity / Skin</span><span>{_esc(model_info.get('ethnicity'))} / {_esc(model_info.get('skin_tone'))}</span></div>
          <div class="kv-row"><span>Body / Age</span><span>{_esc(model_info.get('body_type'))} / {_esc(model_info.get('age_approx'))}</span></div>
          <div class="kv-row"><span>View / Angle</span><span>{_esc(model_info.get('view'))} / {_esc(model_info.get('camera_angle'))}</span></div>
          <div class="kv-row"><span>Pose</span><span>{_esc(model_info.get('pose'))}</span></div>
          <div class="sub-label">Suggested Poses</div>
          {poses_html}
        </div>
      </div>

      <div class="card">
        <h2>Analyzed Shots Breakdown ({len(shot_srcs)}) <span class="muted">Click any row to inspect photo on the left</span></h2>
        <div style="overflow-x:auto;">
          <table class="shots-table">
            <thead>
              <tr><th>Preview</th><th>Image / Kind</th><th>View / Framing</th><th>Pose</th><th>Visibility</th></tr>
            </thead>
            <tbody>{''.join(shot_rows_html)}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>
          Raw JSON Data (garment-analysis.json)
          <button class="copy-btn" onclick="navigator.clipboard.writeText(document.getElementById('rawJson').innerText);this.innerText='Copied!';">Copy JSON</button>
        </h2>
        <pre id="rawJson" class="json-box">{pretty_json}</pre>
      </div>
    </main>
  </div>

<script>
function selectRefShot(btn, src, caption) {{
  var mainImg = document.getElementById('mainRefImg');
  var cap = document.getElementById('mainRefCaption');
  if (mainImg && src) mainImg.src = src;
  if (cap && caption) cap.innerText = caption;
  if (btn) {{
    document.querySelectorAll('.thumb-btn').forEach(function(el) {{ el.classList.remove('active'); }});
    btn.classList.add('active');
  }}
}}
</script>
</body>
</html>
"""
