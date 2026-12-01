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

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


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
    if val is None or val == "":
        return "—"
    return html.escape(str(val))


def _as_dict(val: Any) -> Dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> List[Any]:
    return val if isinstance(val, list) else []


def _render_color_bar_and_swatches(colors: Optional[List[Dict[str, Any]]], title: str = "") -> str:
    if not colors or not isinstance(colors, list):
        return ""

    bar_segments = []
    legend_items = []
    badge_items = []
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
            legend_items.append(
                f"<span class='color-leg-item' title='{hex_code}'>"
                f"<span class='leg-dot' style='background:{rgb_css};'></span>"
                f"<span class='leg-name'>{name}</span>"
                f"<span class='leg-pct'>{pct_val:.0f}%</span>"
                f"</span>"
            )
        else:
            badge_items.append(
                f"<span class='color-badge' title='{hex_code}'>"
                f"<span class='leg-dot' style='background:{rgb_css};'></span>"
                f"<span>{name}</span>"
                f"</span>"
            )

    heading = f"<div class='section-sub'>{html.escape(title)}</div>" if title else ""
    if bar_segments:
        bar_html = f"<div class='color-bar'>{''.join(bar_segments)}</div>"
        leg_html = f"<div class='color-legend'>{''.join(legend_items)}</div>"
        extra_badges = f"<div class='color-badges' style='margin-top:4px;'>{''.join(badge_items)}</div>" if badge_items else ""
        return f"{heading}{bar_html}{leg_html}{extra_badges}"
    return f"{heading}<div class='color-badges'>{''.join(badge_items)}</div>"


def _render_inline_color_span(color_obj: Optional[Dict[str, Any]]) -> str:
    if not isinstance(color_obj, dict):
        return ""
    c_dict = color_obj.get("color") if isinstance(color_obj.get("color"), dict) else color_obj
    rgb = c_dict.get("rgb", [148, 163, 184])
    rgb_css = _rgb_str(rgb)
    hex_code = _rgb_hex(rgb)
    cname = _esc(c_dict.get("name", "-"))
    pct = c_dict.get("percent")
    pct_html = ""
    if pct is not None:
        try:
            pct_html = f" <span class='leg-pct'>{float(pct):.0f}%</span>"
        except (TypeError, ValueError):
            pct_html = ""
    return (
        f"<span class='inline-swatch'>"
        f"<span class='mini-dot' style='background:{rgb_css};' title='{hex_code}'></span>"
        f"<span style='text-transform:capitalize;'>{cname}{pct_html}</span>"
        f"</span>"
    )


def _render_single_color_pill(label: str, color_obj: Optional[Dict[str, Any]], item_name: Optional[str] = None) -> str:
    if not isinstance(color_obj, dict):
        if item_name:
            return f"<div class='kv-row'><span>{_esc(label)}</span><span>{_esc(item_name)}</span></div>"
        return ""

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
    prefix = f"<span class='desc-muted'>{_esc(desc)} &bull; </span>" if desc else ""
    return (
        f"<div class='kv-row'><span>{_esc(label)}</span>"
        f"<span class='inline-swatch'>{prefix}<span class='mini-dot' style='background:{rgb_css};' title='{hex_code}'></span>"
        f"<span>{cname}</span></span></div>"
    )


def _resolve_file_in_folder(folder_path: Optional[str], filename: str) -> Optional[str]:
    if not folder_path or not filename or not os.path.isdir(folder_path):
        return None
    exact = os.path.join(folder_path, filename)
    if os.path.isfile(exact):
        return exact
    # Case-insensitive lookup fallback
    target_lower = filename.lower()
    try:
        for entry in os.listdir(folder_path):
            if entry.lower() == target_lower:
                cand = os.path.join(folder_path, entry)
                if os.path.isfile(cand):
                    return cand
    except OSError:
        pass
    return None


def _image_src(folder_path: Optional[str], filename: str, inline_images: bool, max_thumb_dim: int = 960) -> str:
    if inline_images and folder_path and filename:
        full_path = _resolve_file_in_folder(folder_path, filename)
        if full_path:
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
                        img.save(buf, format="JPEG", quality=82)
                        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                        return f"data:image/jpeg;base64,{b64}"
                ext = os.path.splitext(full_path)[1].lower().lstrip(".") or "jpeg"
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
    Renders a clean, white-background, visual-first Split-Screen Garment Dashboard:
    - LEFT STICKY GALLERY: Large crisp garment photo viewer + thumbnail strip + quick color chips + Drive button.
    - RIGHT TABBED WORKSPACE: Uncluttered tabs (Overview, Shots Gallery, Accessories & Beauty, Raw JSON)
      so nothing feels text-heavy or cramped.
    """
    if not data.get("garment") and isinstance(data.get("raw_output"), str) and data["raw_output"].strip():
        try:
            from .garment_engine import GarmentAnalysisEngine
            repaired = GarmentAnalysisEngine._repair_truncated_json(data["raw_output"])
            if isinstance(repaired, dict) and repaired.get("garment"):
                merged = dict(repaired)
                for keep_k in ("shots", "_meta", "id", "pack_id", "source"):
                    if data.get(keep_k) and not merged.get(keep_k):
                        merged[keep_k] = data[keep_k]
                data = merged
        except Exception:
            pass

    pack_id = _esc(data.get("pack_id") or data.get("id") or "Garment Pack")
    source = _esc(data.get("source", "-"))
    gender = _esc(data.get("gender", "-"))
    image_name = _esc(data.get("image_name", "Garment Analysis Report"))
    image_ratio = _esc(data.get("image_ratio", "-"))
    mood = _esc(data.get("fashion_mood", "-"))

    garment = _as_dict(data.get("garment"))
    background = _as_dict(data.get("background"))
    accessories = _as_dict(data.get("accessories"))
    makeup = _as_dict(data.get("makeup"))
    nails = _as_dict(data.get("nails"))
    model_info = _as_dict(data.get("model"))
    shots = _as_list(data.get("shots"))
    meta = _as_dict(data.get("_meta"))

    drive_link_html = (
        f"<a class='drive-btn' href='{html.escape(drive_url)}' target='_blank' rel='noopener'>Open Google Drive Folder &nearr;</a>"
        if drive_url and drive_url.startswith("http")
        else ""
    )
    folder_disp = _esc(folder_path or meta.get("path") or pack_id)

    # Collect shots + fallback scan if shots list is empty
    shot_items: List[Dict[str, Any]] = []
    seen_names = set()
    for s in shots:
        if isinstance(s, dict) and s.get("image"):
            fname = s["image"]
            seen_names.add(fname.lower())
            shot_items.append({"shot": s, "fname": fname})

    if folder_path and os.path.isdir(folder_path):
        try:
            for entry in sorted(os.listdir(folder_path)):
                if os.path.splitext(entry)[1].lower() in IMAGE_EXTS and entry.lower() not in seen_names:
                    seen_names.add(entry.lower())
                    shot_items.append({"shot": {"image": entry, "kind": "folder image"}, "fname": entry})
        except OSError:
            pass

    main_pic = meta.get("main_picture") or (shot_items[0]["fname"] if shot_items else "")
    main_src = ""
    shot_srcs: List[Dict[str, Any]] = []
    for item in shot_items:
        fname = item["fname"]
        src = _image_src(folder_path, fname, inline_images)
        if fname == main_pic or not main_src:
            main_src = src
        shot_srcs.append({"shot": item["shot"], "fname": fname, "src": src})

    # Left thumbnails (placed above main stage; reads img src directly to avoid duplicate base64 bloat)
    thumb_buttons = []
    main_idx = 0
    for idx, item in enumerate(shot_srcs):
        fname = item["fname"]
        src = item["src"]
        s = item["shot"]
        if fname == main_pic:
            main_idx = idx
        active_cls = "active" if fname == main_pic else ""
        short_lbl = _esc(s.get("view") or s.get("kind") or fname)
        cap_txt = f"{_esc(fname)} — {_esc(s.get('kind'))}"
        thumb_buttons.append(
            f"<button type='button' class='thumb-btn {active_cls}' data-idx='{idx}' data-caption=\"{cap_txt}\" "
            f"onclick='selectRefShotByIndex({idx})'>"
            f"<img src='{src}' alt='{_esc(fname)}' loading='lazy'/>"
            f"<span class='thumb-cap'>{short_lbl}</span>"
            f"</button>"
        )
    thumbs_html = "".join(thumb_buttons) or "<div class='muted'>No images found.</div>"

    # Visual Shot Gallery cards (Tab 2)
    shot_gallery_cards = []
    for idx, item in enumerate(shot_srcs):
        s = item["shot"]
        fname = item["fname"]
        src = item["src"]
        main_pill = "<span class='main-pill'>MAIN</span>" if fname == main_pic else ""
        face_badge = "<span class='badge green'>Face</span>" if s.get("face_visible") else "<span class='badge'>No Face</span>"
        hands_badge = "<span class='badge green'>Hands</span>" if s.get("hands_visible") else "<span class='badge'>No Hands</span>"
        shot_gallery_cards.append(
            f"<div class='shot-card' onclick='selectAndZoomShot({idx})'>"
            f"<div class='shot-img-box'><img src='{src}' alt='{_esc(fname)}' loading='lazy'/>{main_pill}</div>"
            f"<div class='shot-info'>"
            f"<div class='shot-name'>{_esc(fname)}</div>"
            f"<div class='shot-kind'>{_esc(s.get('kind'))} &bull; {_esc(s.get('view'))}</div>"
            f"<div class='shot-pose'>{_esc(s.get('pose'))}</div>"
            f"<div class='shot-badges'>{face_badge}{hands_badge}</div>"
            f"</div></div>"
        )
    shots_gallery_html = "".join(shot_gallery_cards) or "<div class='muted'>No shots recorded.</div>"

    # Colors
    garment_colors_html = _render_color_bar_and_swatches(garment.get("colors"), "Main Garment Colors")
    upper = _as_dict(garment.get("upper_garment"))
    lower = _as_dict(garment.get("lower_garment"))
    upper_html = _render_color_bar_and_swatches(upper.get("colors"), f"Upper: {upper.get('name', 'Top')}") if upper.get("colors") else ""
    lower_html = _render_color_bar_and_swatches(lower.get("colors"), f"Lower: {lower.get('name', 'Bottom')}") if lower.get("colors") else ""
    best_outfit_html = _render_color_bar_and_swatches(garment.get("best_outfit_colors"), "Best Pairing Colors")

    # Work badges
    work_list = _as_list(garment.get("work"))
    work_badges = "".join(f"<span class='pill'>{_esc(w)}</span>" for w in work_list) or "<span class='muted'>None</span>"

    # Background
    bg_colors_html = _render_color_bar_and_swatches(background.get("colors"), "Background Colors")
    bg_obj_chips = []
    for obj in _as_list(background.get("objects")):
        if isinstance(obj, dict):
            bg_obj_chips.append(
                f"<div class='mini-card'>{_render_color_bar_and_swatches(obj.get('colors'), obj.get('name', 'Object'))}</div>"
            )

    # Accessories (single-row layout: title + details on left, color swatch in the same row on right)
    acc_summary = _as_dict(accessories.get("summary"))
    acc_rows = []
    for key in ("necklace", "earrings", "maang_tikka", "veni", "glasses", "purse", "belt", "watch", "bangles", "bracelet", "ring", "footwear"):
        item = accessories.get(key)
        if not item or not isinstance(item, dict):
            continue
        label_str = key.replace("_", " ").title()
        sub_bits = [f"{_esc(v)}" for k, v in item.items() if k not in ("colors", "stones", "color") and v is not None]
        detail_html = f" <span class='desc-muted'>{' &bull; '.join(sub_bits)}</span>" if sub_bits else ""
        color_list = item.get("colors") if isinstance(item.get("colors"), list) else []
        if color_list:
            color_spans = " ".join(_render_inline_color_span(c) for c in color_list if isinstance(c, dict))
        elif isinstance(item.get("color"), dict):
            color_spans = _render_inline_color_span(item.get("color"))
        else:
            color_spans = "<span class='desc-muted'>—</span>"
        acc_rows.append(
            f"<div class='kv-row acc-row'>"
            f"<span class='acc-left'><strong style='color:var(--text);'>{_esc(label_str)}</strong>{detail_html}</span>"
            f"<span class='acc-right'>{color_spans}</span>"
            f"</div>"
        )
    acc_html = "".join(acc_rows) or "<div class='muted'>No prominent accessories detected.</div>"

    # Makeup (skip null fields so it's super clean and non-text-heavy!)
    makeup_rows = []
    if makeup.get("look"):
        makeup_rows.append(f"<div class='kv-row'><span>Look</span><span>{_esc(makeup.get('look'))}</span></div>")
    for mk_key in ("eyeshadow", "eyeliner", "mascara", "lips", "blush", "highlight", "base", "brows", "bindi"):
        val = makeup.get(mk_key)
        if isinstance(val, dict):
            makeup_rows.append(_render_single_color_pill(mk_key.title(), val))
    makeup_html = "".join(makeup_rows) or "<div class='muted'>No makeup details detected.</div>"

    # Nails
    nails_rows = [
        f"<div class='kv-row'><span>Style</span><span>{_esc(nails.get('shape'))} &bull; {_esc(nails.get('length'))} &bull; {_esc(nails.get('finish'))}</span></div>",
        _render_single_color_pill("Polish Color", nails.get("color")),
        _render_single_color_pill("Base Color", nails.get("base_color")),
    ]
    if nails.get("overall"):
        nails_rows.append(f"<div class='note-box'>{_esc(nails.get('overall'))}</div>")

    # Model & Poses
    poses_html = "".join(
        f"<div class='pose-item'>{_esc(p)}</div>" for p in _as_list(model_info.get("suggested_poses"))
    ) or "<div class='muted'>None</div>"

    pics_used = _as_dict(meta.get("pictures_used"))
    pics_used_rows = "".join(
        f"<div class='kv-row'><span>{_esc(k.title())}</span><span>{_esc(', '.join(str(x) for x in v) if isinstance(v, list) else v)}</span></div>"
        for k, v in pics_used.items()
    )

    pretty_json = html.escape(json.dumps(data, indent=2, ensure_ascii=False))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{pack_id} &mdash; Garment Studio</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --surface: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #4f46e5;
    --accent-soft: #eef2ff;
    --green: #059669;
    --green-soft: #ecfdf5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 18px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 14px;
    line-height: 1.5;
  }}
  .page {{ max-width: 1620px; margin: 0 auto; }}

  /* Header */
  .header {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 22px;
    margin-bottom: 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  .header h1 {{ margin: 0; font-size: 1.25rem; font-weight: 700; color: var(--text); }}
  .header-sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 2px; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .chip {{
    background: var(--surface);
    color: #334155;
    border: 1px solid var(--border);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
  }}
  .chip.brand {{ background: var(--accent-soft); color: var(--accent); border-color: #c7d2fe; }}
  .drive-btn {{
    background: var(--accent);
    color: #ffffff;
    padding: 10px 18px;
    border-radius: 10px;
    text-decoration: none;
    font-weight: 600;
    font-size: 0.86rem;
    white-space: nowrap;
    box-shadow: 0 2px 6px rgba(79,70,229,0.22);
  }}
  .drive-btn:hover {{ background: #4338ca; }}

  /* Split Workspace: Compact Left Reference Gallery + 3-Column Right Tabbed Dashboard (= 4 Columns Total) */
  .workspace {{
    display: grid;
    grid-template-columns: 310px minmax(0, 1fr);
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1024px) {{
    .workspace {{ grid-template-columns: 1fr; }}
  }}
  .left-col {{
    position: sticky;
    top: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .right-col {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }}

  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px 16px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  .card-title {{
    margin: 0 0 12px 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  /* Left Photo Stage & Bottom Thumbnails */
  .left-col > .card {{
    max-height: calc(100vh - 32px);
    overflow-y: auto;
  }}
  .thumbs-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin: 10px 0 0 0;
  }}
  .thumb-btn {{
    background: var(--card);
    border: 2px solid var(--border);
    border-radius: 9px;
    padding: 3px;
    cursor: pointer;
    text-align: center;
    transition: all 0.15s ease;
  }}
  .thumb-btn.active, .thumb-btn:hover {{
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--accent-soft);
  }}
  .thumb-btn img {{
    width: 100%;
    height: 46px;
    object-fit: cover;
    border-radius: 6px;
    display: block;
  }}
  .thumb-cap {{
    display: block;
    font-size: 0.65rem;
    color: var(--muted);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .photo-stage {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    text-align: center;
  }}
  .photo-zoom-btn {{
    display: block;
    width: 100%;
    padding: 0;
    border: none;
    background: #ffffff;
    cursor: zoom-in;
    position: relative;
  }}
  .photo-stage img {{
    width: 100%;
    height: auto;
    max-height: clamp(240px, 46vh, 380px);
    object-fit: contain;
    display: block;
    background: #ffffff;
  }}
  .zoom-hint {{
    position: absolute;
    right: 10px;
    bottom: 10px;
    background: rgba(15, 23, 42, 0.72);
    color: #ffffff;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
    opacity: 0.85;
    transition: opacity 0.15s ease;
    pointer-events: none;
  }}
  .photo-zoom-btn:hover .zoom-hint {{ opacity: 1; }}
  .photo-caption {{
    padding: 7px 12px;
    font-size: 0.78rem;
    color: var(--muted);
    background: var(--surface);
    border-top: 1px solid var(--border);
    font-weight: 600;
  }}

  /* Native Image Lightbox Modal */
  dialog.lightbox:modal {{
    overscroll-behavior: contain;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0;
    max-width: min(92vw, 980px);
    max-height: 92vh;
    width: min(92vw, 760px);
    background: var(--card);
    color: var(--text);
    box-shadow: 0 24px 60px rgba(15, 23, 42, 0.35);
    margin: auto;
  }}
  dialog.lightbox[open] {{
    display: flex;
    flex-direction: column;
  }}
  dialog.lightbox::backdrop {{
    overflow: hidden;
    overscroll-behavior: contain;
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(4px);
  }}
  .lb-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--card);
  }}
  .lb-title {{
    margin: 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text);
  }}
  .lb-close {{
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .lb-close:hover {{ background: #e2e8f0; }}
  .lb-body {{
    padding: 14px;
    background: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: auto;
    min-height: 260px;
  }}
  .lb-body img {{
    max-width: 100%;
    max-height: 70vh;
    object-fit: contain;
    display: block;
    border-radius: 8px;
  }}
  .lb-foot {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    border-top: 1px solid var(--border);
    background: var(--surface);
  }}
  .lb-nav-btn {{
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .lb-nav-btn:hover {{ border-color: var(--accent); color: var(--accent); }}

  /* Tabs */
  .tabs-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 8px;
  }}
  .tab-btn {{
    border: none;
    background: transparent;
    color: var(--muted);
    font-weight: 600;
    font-size: 0.86rem;
    padding: 8px 16px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.15s;
  }}
  .tab-btn:hover {{ background: var(--surface); color: var(--text); }}
  .tab-btn.active {{ background: var(--accent); color: #ffffff; }}
  .tab-pane {{ display: none; flex-direction: column; gap: 14px; }}
  .tab-pane.active {{ display: flex; }}

  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }}
  @media (max-width: 1100px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }}
  .kpi-lbl {{ font-size: 0.72rem; text-transform: uppercase; color: var(--muted); font-weight: 600; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1rem; font-weight: 700; color: var(--text); margin-top: 4px; text-transform: capitalize; }}

  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
  @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; align-items: start; }}
  @media (max-width: 1200px) {{ .grid-3 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 860px) {{ .grid-3 {{ grid-template-columns: 1fr; }} }}

  /* Color Bar Legend & Compact Badges */
  .section-sub {{ font-size: 0.74rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin: 11px 0 5px 0; }}
  .section-sub:first-child {{ margin-top: 0; }}
  .color-bar {{
    display: flex;
    height: 11px;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
    margin-bottom: 6px;
  }}
  .bar-seg {{ height: 100%; }}
  .color-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
    align-items: center;
    margin-bottom: 4px;
  }}
  .color-leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.78rem;
  }}
  .leg-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    border: 1px solid rgba(15,23,42,0.22);
    display: inline-block;
    flex-shrink: 0;
  }}
  .leg-name {{ font-weight: 600; text-transform: capitalize; color: var(--text); }}
  .leg-pct {{ font-size: 0.74rem; font-weight: 700; color: var(--accent); }}
  .color-badges {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .color-badge {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px 8px;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: capitalize;
    color: var(--text);
  }}
  .kv-row {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 7px 0;
    border-bottom: 1px solid var(--surface);
    font-size: 0.86rem;
  }}
  .kv-row:last-child {{ border-bottom: none; }}
  .kv-row > span:first-child {{ color: var(--muted); font-weight: 500; flex-shrink: 0; }}
  .kv-row > span:last-child {{ text-align: right; font-weight: 600; color: var(--text); }}
  .kv-row.acc-row {{ align-items: center; }}
  .kv-row.acc-row > .acc-left {{ text-align: left; flex: 1 1 auto; flex-shrink: 1; min-width: 0; color: var(--text); }}
  .kv-row.acc-row > .acc-right {{ flex-shrink: 0; display: inline-flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }}
  .inline-swatch {{ display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }}
  .mini-dot {{
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 1px solid rgba(15,23,42,0.2);
    display: inline-block;
    flex-shrink: 0;
  }}
  .desc-muted {{ color: var(--muted); font-weight: 400; font-size: 0.82rem; }}
  .pill {{
    display: inline-block;
    background: var(--accent-soft);
    color: var(--accent);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 5px 3px 0;
  }}
  .note-box {{
    background: var(--surface);
    border-radius: 9px;
    padding: 10px 12px;
    font-size: 0.84rem;
    color: #334155;
    margin-top: 8px;
  }}
  .mini-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 10px;
  }}
  .pose-item {{
    background: var(--surface);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 0.82rem;
    margin-bottom: 6px;
    color: #334155;
  }}

  /* Visual Shots Grid */
  .shots-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
    gap: 14px;
  }}
  .shot-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    cursor: pointer;
    transition: transform 0.15s, box-shadow 0.15s;
  }}
  .shot-card:hover {{ transform: translateY(-2px); box-shadow: 0 6px 16px rgba(15,23,42,0.08); }}
  .shot-img-box {{ position: relative; background: var(--surface); height: 220px; }}
  .shot-img-box img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .main-pill {{
    position: absolute;
    top: 8px;
    left: 8px;
    background: var(--green);
    color: #ffffff;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
  }}
  .shot-info {{ padding: 10px 12px; }}
  .shot-name {{ font-weight: 700; font-size: 0.86rem; }}
  .shot-kind {{ font-size: 0.76rem; color: var(--accent); font-weight: 600; margin-top: 2px; }}
  .shot-pose {{ font-size: 0.76rem; color: var(--muted); margin-top: 4px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }}
  .shot-badges {{ display: flex; gap: 5px; margin-top: 8px; }}
  .badge {{ font-size: 0.68rem; padding: 2px 7px; border-radius: 6px; background: var(--surface); color: var(--muted); font-weight: 600; }}
  .badge.green {{ background: var(--green-soft); color: var(--green); }}

  .path-box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.76rem;
    color: var(--muted);
    word-break: break-all;
  }}
  pre.json-box {{
    background: #0f172a;
    color: #f8fafc;
    border-radius: 10px;
    padding: 14px;
    overflow-x: auto;
    font-size: 0.8rem;
    max-height: 520px;
    margin: 0;
  }}
  .copy-btn {{
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 7px;
    padding: 6px 14px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.8rem;
  }}
  .muted {{ color: var(--muted); font-size: 0.84rem; }}
</style>
</head>
<body>
<div class="page">
  <header class="header">
    <div>
      <h1>{pack_id}</h1>
      <div class="header-sub">{image_name}</div>
      <div class="chips">
        <span class="chip brand">{source}</span>
        <span class="chip">{gender}</span>
        <span class="chip">{mood}</span>
        <span class="chip">Ratio {image_ratio}</span>
        <span class="chip">{_esc(meta.get('pictures', len(shot_srcs)))} Images</span>
        <span class="chip">{_esc(meta.get('api_provider') or meta.get('provider') or 'api')} &bull; {_esc(meta.get('model', '-'))}</span>
        <span class="chip">{_esc(meta.get('analysed_at', '-'))}</span>
      </div>
    </div>
    <div>{drive_link_html}</div>
  </header>

  <div class="workspace">
    <!-- LEFT STICKY IMAGE REFERENCE -->
    <aside class="left-col">
      <div class="card">
        <div class="card-title">Garment Reference <span class="muted">{_esc(len(shot_srcs))} photos</span></div>
        <div class="photo-stage">
          <button type="button" class="photo-zoom-btn" onclick="openLightboxCurrent()" aria-label="Open enlarged photo view">
            <img id="mainRefImg" src="{main_src}" alt="{pack_id}" />
            <span class="zoom-hint">Click to enlarge</span>
          </button>
          <div id="mainRefCaption" class="photo-caption">{_esc(main_pic)} &bull; Main Reference</div>
        </div>
        <div class="thumbs-grid">{thumbs_html}</div>
      </div>
    </aside>

    <!-- RIGHT TABBED ANALYTICS -->
    <main class="right-col">
      <nav class="tabs-bar">
        <button type="button" class="tab-btn active" onclick="openTab(event, 'tab-overview')">Overview &amp; Styling</button>
        <button type="button" class="tab-btn" onclick="openTab(event, 'tab-shots')">Shots Gallery ({len(shot_srcs)})</button>
        <button type="button" class="tab-btn" onclick="openTab(event, 'tab-json')">Raw JSON &amp; Drive</button>
      </nav>

      <!-- TAB 1: UNIFIED 3-COL RIGHT (+1 LEFT = 4 COLUMNS) -->
      <section id="tab-overview" class="tab-pane active">
        <div class="grid-3">
          <div class="card">
            <div class="card-title">Garment Summary</div>
            <div class="kv-row"><span>Name</span><span>{_esc(garment.get('name'))}</span></div>
            <div class="kv-row"><span>Category / Family</span><span>{_esc(garment.get('category'))} / {_esc(garment.get('category_family'))}</span></div>
            <div class="kv-row"><span>Fabric / Occasion</span><span>{_esc(garment.get('fabric'))} &bull; {_esc(garment.get('occasion'))}</span></div>
            <div class="kv-row"><span>Pattern / Work Level</span><span>{_esc(garment.get('design_pattern'))} &bull; {_esc(garment.get('work_level'))}</span></div>
            <div class="kv-row"><span>Shown As</span><span>{_esc(garment.get('upload_shows'))}</span></div>
            <div class="note-box">{_esc(garment.get('design_description'))}</div>
            <div class="section-sub">Work &amp; Details</div>
            <div>{work_badges}</div>
            <div class="note-box">{_esc(garment.get('work_description'))}</div>
          </div>

          <div class="card">
            <div class="card-title">Garment Colors, Layers &amp; Background</div>
            {garment_colors_html}
            {best_outfit_html}
            {upper_html}
            {lower_html}
            {bg_colors_html}
            <div class="kv-row"><span>Studio / Env</span><span>{_esc(background.get('environment'))} &bull; {_esc(background.get('type'))}</span></div>
            <div class="kv-row"><span>Lighting</span><span>{_esc(background.get('lighting'))}</span></div>
            {_render_single_color_pill("Accent Color", background.get("accent_color"))}
            {''.join(bg_obj_chips)}
          </div>

          <div class="card">
            <div class="card-title">Accessories, Makeup &amp; Nails</div>
            <div class="section-sub" style="margin-top:0;">Accessories</div>
            <div class="kv-row"><span>Style</span><span>{_esc(acc_summary.get('look'))} &bull; {_esc(acc_summary.get('style'))}</span></div>
            <div class="kv-row"><span>Weight / Metal</span><span>{_esc(acc_summary.get('weight'))} / {_esc(acc_summary.get('metal'))}</span></div>
            <div class="section-sub">Detected Items</div>
            {acc_html}
            <div class="section-sub">Makeup</div>
            {makeup_html}
            <div class="section-sub">Nails</div>
            {''.join(nails_rows)}
          </div>
        </div>

        <div class="card">
          <div class="card-title">Model &amp; Suggested Poses</div>
          <div class="grid-2">
            <div>
              <div class="kv-row"><span>Ethnicity / Skin</span><span>{_esc(model_info.get('ethnicity'))} / {_esc(model_info.get('skin_tone'))}</span></div>
              <div class="kv-row"><span>Body / Age</span><span>{_esc(model_info.get('body_type'))} / {_esc(model_info.get('age_approx'))}</span></div>
              <div class="kv-row"><span>Framing / Angle</span><span>{_esc(model_info.get('framing'))} / {_esc(model_info.get('camera_angle'))}</span></div>
              <div class="kv-row"><span>Main Pose</span><span>{_esc(model_info.get('pose'))}</span></div>
            </div>
            <div>
              <div class="section-sub" style="margin-top:0;">Suggested Poses</div>
              {poses_html}
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 2: SHOTS GALLERY -->
      <section id="tab-shots" class="tab-pane">
        <div class="card">
          <div class="card-title">All Analyzed Shots <span class="muted">Click any card to open large view</span></div>
          <div class="shots-grid">{shots_gallery_html}</div>
        </div>
      </section>

      <!-- TAB 3: RAW JSON & DRIVE -->
      <section id="tab-json" class="tab-pane">
        <div class="card">
          <div class="card-title">Drive Reference &amp; Pictures Used</div>
          <div class="path-box"><b>Folder Path:</b> {folder_disp}</div>
          <div class="kv-row" style="margin-top:8px;"><span>API Provider</span><span>{_esc(meta.get('api_provider') or meta.get('provider'))}</span></div>
          <div class="kv-row"><span>Model Used</span><span>{_esc(meta.get('model'))}</span></div>
          <div class="kv-row"><span>Analysed At</span><span>{_esc(meta.get('analysed_at'))}</span></div>
          <div class="kv-row"><span>Timestamp</span><span>{_esc(meta.get('timestamp'))}</span></div>
          {pics_used_rows}
        </div>
        <div class="card">
          <div class="card-title">
            Raw JSON (garment-analysis.json)
            <button class="copy-btn" onclick="navigator.clipboard.writeText(document.getElementById('rawJson').innerText);this.innerText='Copied!';">Copy JSON</button>
          </div>
          <pre id="rawJson" class="json-box">{pretty_json}</pre>
        </div>
      </section>
    </main>
  </div>
</div>

<dialog id="imageLightbox" class="lightbox" closedby="any" aria-labelledby="lightboxCaption">
  <div class="lb-head">
    <h1 id="lightboxCaption" class="lb-title">{_esc(main_pic)}</h1>
    <form method="dialog">
      <button type="submit" class="lb-close" autofocus aria-label="Close enlarged photo">&times; Close</button>
    </form>
  </div>
  <div class="lb-body">
    <img id="lightboxImg" src="{main_src}" alt="{pack_id}" />
  </div>
  <div class="lb-foot">
    <button type="button" class="lb-nav-btn" onclick="stepLightbox(-1)">&larr; Prev</button>
    <span id="lightboxCounter" class="muted"></span>
    <button type="button" class="lb-nav-btn" onclick="stepLightbox(1)">Next &rarr;</button>
  </div>
</dialog>

<script>
var currentShotIdx = {main_idx};

function getThumbList() {{
  return Array.prototype.slice.call(document.querySelectorAll('.thumb-btn'));
}}

function selectRefShotByIndex(idx) {{
  var thumbs = getThumbList();
  if (!thumbs.length) return;
  if (idx < 0) idx = thumbs.length - 1;
  if (idx >= thumbs.length) idx = 0;
  currentShotIdx = idx;
  var btn = thumbs[idx];
  var img = btn.querySelector('img');
  var src = img ? img.getAttribute('src') : '';
  var caption = btn.getAttribute('data-caption') || '';
  var mainImg = document.getElementById('mainRefImg');
  var cap = document.getElementById('mainRefCaption');
  if (mainImg && src) mainImg.src = src;
  if (cap && caption) cap.innerText = caption;
  thumbs.forEach(function(el) {{ el.classList.remove('active'); }});
  btn.classList.add('active');
  syncLightboxFromIndex(idx);
}}

function syncLightboxFromIndex(idx) {{
  var thumbs = getThumbList();
  var btn = thumbs[idx];
  if (!btn) return;
  var img = btn.querySelector('img');
  var src = img ? img.getAttribute('src') : '';
  var caption = btn.getAttribute('data-caption') || '';
  var lbImg = document.getElementById('lightboxImg');
  var lbCap = document.getElementById('lightboxCaption');
  var lbCnt = document.getElementById('lightboxCounter');
  if (lbImg && src) lbImg.src = src;
  if (lbCap) lbCap.innerText = caption;
  if (lbCnt) lbCnt.innerText = (idx + 1) + ' / ' + thumbs.length;
}}

function openLightboxCurrent() {{
  var lb = document.getElementById('imageLightbox');
  if (!lb) return;
  var thumbs = getThumbList();
  if (thumbs.length) {{
    syncLightboxFromIndex(currentShotIdx);
  }} else {{
    var mainImg = document.getElementById('mainRefImg');
    var cap = document.getElementById('mainRefCaption');
    var lbImg = document.getElementById('lightboxImg');
    var lbCap = document.getElementById('lightboxCaption');
    if (lbImg && mainImg) lbImg.src = mainImg.src;
    if (lbCap && cap) lbCap.innerText = cap.innerText;
  }}
  if (!lb.open && typeof lb.showModal === 'function') lb.showModal();
}}

function selectAndZoomShot(idx) {{
  selectRefShotByIndex(idx);
  openLightboxCurrent();
}}

function stepLightbox(delta) {{
  var thumbs = getThumbList();
  if (!thumbs.length) return;
  selectRefShotByIndex(currentShotIdx + delta);
}}

(function initLightbox() {{
  var lb = document.getElementById('imageLightbox');
  if (!lb) return;
  lb.addEventListener('close', function() {{ lb.returnValue = ''; }});
  lb.addEventListener('keydown', function(e) {{
    if (e.key === 'ArrowLeft') stepLightbox(-1);
    else if (e.key === 'ArrowRight') stepLightbox(1);
  }});
  if (!('closedBy' in HTMLDialogElement.prototype)) {{
    var pressedOutside = false;
    var isOutside = function(e) {{
      var r = lb.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    }};
    lb.addEventListener('pointerdown', function(e) {{ pressedOutside = isOutside(e); }});
    lb.addEventListener('pointerup', function(e) {{ if (pressedOutside && isOutside(e)) lb.close(); }});
  }}
}})();

function openTab(evt, tabId) {{
  document.querySelectorAll('.tab-pane').forEach(function(p) {{ p.classList.remove('active'); }});
  document.querySelectorAll('.tab-btn').forEach(function(b) {{ b.classList.remove('active'); }});
  var target = document.getElementById(tabId);
  if (target) target.classList.add('active');
  if (evt && evt.currentTarget) evt.currentTarget.classList.add('active');
}}
</script>
</body>
</html>
"""
