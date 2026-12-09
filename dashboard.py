import html as html_lib
import inspect
import json
import os
import threading
import time
import gradio as gr

from batch_drive_analyzer import run_batch
from core.garment_engine import DEFAULT_GARMENT_PROMPT, GarmentAnalysisEngine
from core.hermes_adapter import HermesAgentAdapter
from core.html_renderer import render_garment_html
from core.pack_analyzer import DrivePackAnalyzer
from core.rotator import PROVIDER_CONFIGS, MultiKeyRotator
from core.session import SessionManager
from core.telemetry import LiveTelemetry, shared_telemetry

# Initialize core services
rotator = MultiKeyRotator(storage_path="data/keys.json", telemetry=shared_telemetry)
session_manager = SessionManager(db_path="data/sessions.db")
garment_engine = GarmentAnalysisEngine(rotator=rotator, session_manager=session_manager)
pack_analyzer = DrivePackAnalyzer(rotator=rotator)
hermes_adapter = HermesAgentAdapter(rotator=rotator, session_manager=session_manager)

_batch_thread_lock = threading.Lock()
_batch_thread: threading.Thread | None = None

ALL_PROVIDER_CHOICES = ["Auto-Rotate (Best Available)"] + [
    cfg["display_name"] + f" ({pid})" for pid, cfg in PROVIDER_CONFIGS.items()
]


def _extract_provider_id(choice: str) -> str | None:
    if not choice or choice.startswith("Auto-Rotate"):
        return None
    if "(" in choice and choice.endswith(")"):
        return choice.rsplit("(", 1)[-1].rstrip(")").lower()
    return choice.lower()


def _get_live_telemetry_snapshot() -> dict:
    """
    Combines in-process shared_telemetry with persisted data/live_telemetry.json
    so the dashboard shows live progress whether batch runs in-app or via CLI.
    """
    in_proc = shared_telemetry.get_snapshot()
    persisted = LiveTelemetry.read_persisted_snapshot("data/live_telemetry.json")
    if persisted and persisted.get("timestamp", 0) > in_proc.get("timestamp", 0):
        # Reload keys from disk if another process updated them
        rotator._load_keys()
        return persisted
    return in_proc


def get_monitor_data():
    stats = rotator.get_stats()
    snap = _get_live_telemetry_snapshot()

    total = stats["total_keys"]
    active = stats["active_keys"]
    in_flight = stats["in_flight_total"]
    cooldown = stats["cooldown_keys"]
    exhausted = stats["exhausted_keys"]
    total_tokens = stats["total_tokens"]

    # Live batch status banner
    batch = snap.get("batch_state", {})
    active_tasks = snap.get("active_tasks", [])

    if batch.get("running"):
        b_total = batch.get("total", 0)
        b_done = batch.get("processed", 0) + batch.get("skipped", 0) + batch.get("failed", 0)
        pct = (b_done / b_total * 100) if b_total else 0
        running_providers = sorted({t.get("provider", "-") for t in active_tasks})
        prov_str = ", ".join(running_providers) if running_providers else ("Scanning Drive..." if batch.get("scanning") else "Initializing...")
        scan_note = f" | 🔍 **Scanning Drive** ({batch.get('discovered', 0)} found)" if batch.get("scanning") else ""
        banner_md = (
            f"### 🟢 BATCH ANALYSIS RUNNING ({pct:.1f}%){scan_note}\n"
            f"- **Folder:** `{batch.get('root_folder', '-')}`\n"
            f"- **Progress:** `{b_done}/{b_total}` | ✅ Processed: `{batch.get('processed', 0)}` | "
            f"⏩ Skipped: `{batch.get('skipped', 0)}` | ❌ Failed: `{batch.get('failed', 0)}` | "
            f"🧵 Workers: `{batch.get('workers', 0)}`\n"
            f"- **Currently Active Providers:** `{prov_str}`"
        )
    elif active_tasks:
        running_providers = sorted({t.get("provider", "-") for t in active_tasks})
        banner_md = (
            f"### 🟡 ANALYSIS ACTIVE ({len(active_tasks)} task(s) in flight)\n"
            f"- **Active Providers:** `{', '.join(running_providers)}`"
        )
    else:
        banner_md = (
            f"### ⚪ IDLE — Ready for Analysis\n"
            f"- **Loaded Key Pool:** `{total}` keys (`{active}` active, `{cooldown}` cooldown, `{exhausted}` exhausted)"
        )

    # Currently running tasks table
    running_rows = []
    for t in active_tasks:
        running_rows.append(
            [
                t.get("pack_id", "-"),
                t.get("provider", "-"),
                t.get("masked_key", "-"),
                t.get("model", "-"),
                t.get("status", "-"),
                t.get("attempt", 1),
                f"{t.get('elapsed_sec', 0)}s",
            ]
        )

    # Table by provider
    prov_rows = []
    for prov, data in sorted(stats["by_provider"].items()):
        prov_rows.append(
            [
                prov.upper(),
                data.get("total", 0),
                data.get("active", 0),
                data.get("in_flight", 0),
                data.get("cooldown", 0),
                data.get("exhausted", 0),
                data.get("total_requests", 0),
                data.get("successful_requests", 0),
                data.get("failed_requests", 0),
                data.get("tokens_used", 0),
                f"{data.get('avg_latency_sec', 0.0)}s" if data.get("avg_latency_sec", 0.0) else "-",
                f"{data.get('json_success_pct', 100.0)}%",
                data.get("score", 0.0),
            ]
        )

    # Live activity feed
    event_rows = []
    for ev in snap.get("recent_events", [])[:40]:
        event_rows.append(
            [
                ev.get("time", "-"),
                ev.get("level", "-"),
                ev.get("pack_id", "-"),
                ev.get("provider", "-"),
                ev.get("masked_key", "-"),
                ev.get("model", "-"),
                ev.get("message", "-"),
            ]
        )

    # Completed packs table (with clickable Drive links and JSON paths)
    completed_rows = []
    for cp in snap.get("completed_packs", [])[:60]:
        completed_rows.append(
            [
                cp.get("time", "-"),
                cp.get("pack_id", "-"),
                cp.get("images", 0),
                cp.get("provider", "-"),
                cp.get("masked_key", "-"),
                f"{cp.get('elapsed_sec', 0)}s",
                cp.get("json_path", "-"),
                cp.get("drive_url", "-"),
            ]
        )

    # Detailed keys table
    key_rows = []
    for k in stats["keys_list"]:
        key_rows.append(
            [
                k["key_id"],
                k["provider"].upper(),
                k["masked_key"],
                k["status"].upper(),
                k["in_flight"],
                k.get("rpm_current", 0),
                k.get("daily_requests", 0),
                f"{k['cooldown_remaining_sec']}s" if k["cooldown_remaining_sec"] > 0 else "-",
                k["total_requests"],
                k["successful_requests"],
                k["failed_requests"],
                k["tokens_used"],
                k["last_model"],
                k["last_error"][:45] if k["last_error"] else "-",
            ]
        )

    return (
        banner_md,
        total,
        active,
        in_flight,
        cooldown,
        exhausted,
        total_tokens,
        running_rows,
        completed_rows,
        prov_rows,
        event_rows,
        key_rows,
    )


def _wrap_html_iframe(html_doc: str) -> str:
    escaped = html_lib.escape(html_doc, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%;height:780px;border:1px solid #e2e8f0;border-radius:12px;background:#f8fafc;"></iframe>'
    )


def handle_preview_json(json_path_input: str):
    path = (json_path_input or "").strip()
    drive_url = ""
    if not path:
        snap = _get_live_telemetry_snapshot()
        completed = snap.get("completed_packs", [])
        if not completed:
            return "", "<p style='color:#94a3b8'>No completed garment packs yet.</p>", "⚠️ No completed garment packs yet."
        path = completed[0].get("json_path", "")
        drive_url = completed[0].get("drive_url", "")

    if not path or not os.path.exists(path):
        return "", "<p style='color:#f87171'>File not found.</p>", f"❌ File not found: `{path}`"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        content = json.dumps(data, indent=2, ensure_ascii=False)
        folder_path = os.path.dirname(path)
        html_doc = render_garment_html(data, folder_path=folder_path, drive_url=drive_url, inline_images=True)
        html_path = os.path.join(folder_path, "garment-analysis.html")
        status = f"✅ Showing `{path}`"
        if os.path.exists(html_path):
            status += f" | 🌐 HTML saved: `{html_path}`"
        return content, _wrap_html_iframe(html_doc), status
    except Exception as e:
        return "", "", f"❌ Failed to read JSON: {e}"


def handle_completed_row_select(evt: gr.SelectData, completed_data):
    try:
        row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        if completed_data is not None and len(completed_data) > row_idx:
            row = completed_data.iloc[row_idx].tolist() if hasattr(completed_data, "iloc") else completed_data[row_idx]
            json_path = str(row[6])
            drive_url = str(row[7])
            content, html_iframe, status = handle_preview_json(json_path)
            if drive_url and drive_url.startswith("http"):
                status += f" | 🔗 [Open Folder in Google Drive]({drive_url})"
            return json_path, content, html_iframe, status
    except Exception as e:
        return "", "", "", f"⚠️ Could not load row: {e}"
    return "", "", "", "Ready."


def get_provider_config_table():
    rows = []
    for cfg in rotator.get_all_provider_configs():
        rows.append(
            [
                cfg["provider"].upper(),
                cfg["display_name"],
                f"{cfg['active_keys']}/{cfg['total_keys']}",
                cfg["selected_model"] or "-",
                cfg["rpm_limit"],
                cfg["rpd_limit"],
                ", ".join(cfg["model_choices"][:4]) or "-",
            ]
        )
    return rows


def handle_provider_select(provider_id: str):
    pid = (provider_id or "coarena").lower()
    for cfg in rotator.get_all_provider_configs():
        if cfg["provider"] == pid:
            choices = cfg["model_choices"] or [""]
            return (
                gr.update(choices=choices, value=cfg["selected_model"]),
                cfg["rpm_limit"],
                cfg["rpd_limit"],
            )
    return gr.update(choices=[], value=""), 20, 500


def handle_save_provider_config(provider_id: str, selected_model: str, rpm_limit: int, rpd_limit: int):
    pid = (provider_id or "coarena").lower()
    rotator.update_provider_setting(
        provider=pid,
        selected_model=selected_model,
        rpm_limit=int(rpm_limit),
        rpd_limit=int(rpd_limit),
    )
    return (
        f"✅ Saved **{pid.upper()}**: Model=`{selected_model}`, Max RPM=`{int(rpm_limit)}`, Max RPD=`{int(rpd_limit)}`",
        get_provider_config_table(),
    )


def handle_discover_single_provider(provider_id: str):
    pid = (provider_id or "coarena").lower()
    sample_key = next((k for k in rotator.keys if k.provider == pid), None)
    if not sample_key:
        return (
            f"⚠️ No key loaded for **{pid.upper()}**. Import a key first to probe its live `/models` endpoint.",
            gr.update(),
            get_provider_config_table(),
        )
    res = rotator.probe_provider_models(sample_key)
    if not res.get("ok"):
        return (
            f"❌ Failed to query `{pid.upper()}/models` (HTTP {res.get('status')}): {res.get('error', '')[:120]}",
            gr.update(),
            get_provider_config_table(),
        )
    cfg = next((c for c in rotator.get_all_provider_configs() if c["provider"] == pid), None)
    choices = cfg["model_choices"] if cfg else res.get("vision_models", [])
    val = cfg["selected_model"] if cfg else (choices[0] if choices else "")
    return (
        f"✅ Discovered **{res.get('total_models', 0)}** models on **{pid.upper()}**! Vision choices updated.",
        gr.update(choices=choices, value=val),
        get_provider_config_table(),
    )


def handle_bulk_import(raw_text: str, cf_account_id: str, generic_sk_provider: str):
    if not raw_text.strip():
        return "⚠️ Please paste at least one API key.", *get_monitor_data()

    count = rotator.bulk_import_keys(
        raw_text,
        default_cf_account_id=cf_account_id.strip(),
        generic_sk_provider=generic_sk_provider.strip().lower(),
    )
    stats = rotator.get_stats()
    prov_summary = ", ".join(f"{p.upper()}: {d['total']}" for p, d in sorted(stats["by_provider"].items()))
    msg = f"✅ Imported **{count}** new key(s)! Pool summary: `{prov_summary}`"
    return msg, *get_monitor_data()


def handle_probe_providers():
    results = rotator.health_check_providers()
    rows = []
    for r in results:
        rows.append(
            [
                r["provider"],
                r["sample_key"],
                "🟢 ONLINE" if r["reachable"] else "🔴 ERROR",
                r["status"],
                r["vision_models"],
                r["error"][:50] if r["error"] else "-",
            ]
        )
    return rows


def handle_reset_cooldowns():
    rotator.reset_all_cooldowns()
    return "♻️ All cooldowns, disabled, and exhaustion states reset to Active!", *get_monitor_data()


def handle_clear_keys():
    rotator.clear_all_keys()
    return "🗑️ All keys cleared from pool.", *get_monitor_data()


def handle_start_batch(folder_path, workers, source, provider_choice, skip_existing, limit, scan_order="forward", start_from=""):
    global _batch_thread
    if not folder_path or not folder_path.strip():
        return "⚠️ Please enter a target folder path."

    target_dir = folder_path.strip()
    if not os.path.exists(target_dir):
        return f"❌ Folder does not exist: `{target_dir}`"

    if rotator.get_stats()["active_keys"] == 0:
        return "⚠️ No active API keys in pool. Please import keys first in the Key Management tab."

    with _batch_thread_lock:
        if _batch_thread and _batch_thread.is_alive():
            return "⚠️ A batch job is already running! Watch progress in the Live Monitor tab."

        pref_prov = _extract_provider_id(provider_choice)
        lim = int(limit) if limit and int(limit) > 0 else None

        def _worker():
            try:
                run_batch(
                    root_folder=target_dir,
                    workers=int(workers),
                    skip_existing=bool(skip_existing),
                    custom_source=source.strip() if source and source.strip() else None,
                    preferred_provider=pref_prov,
                    limit=lim,
                    rotator=rotator,
                    telemetry=shared_telemetry,
                    scan_order=(scan_order or "forward"),
                    start_from=start_from.strip() if start_from and start_from.strip() else None,
                )
            except Exception as e:
                shared_telemetry.log_event("ERROR", "BATCH", "-", "-", "-", f"Batch failed: {e}")
                shared_telemetry.update_batch_state(running=False)

        _batch_thread = threading.Thread(target=_worker, daemon=True)
        _batch_thread.start()

    return (
        f"🚀 Batch started on `{target_dir}` with **{int(workers)} workers**! "
        "Switch to **📊 Live Monitor** (or watch below) to see active providers & rotations in real time."
    )


def handle_stop_batch():
    shared_telemetry.update_batch_state(stop_requested=True)
    return "⏹️ Stop requested. In-flight packs will finish and remaining queued folders will halt."


def handle_garment_analysis(image, prompt, json_format, preferred_provider, current_session_id):
    if image is None:
        return "⚠️ Please upload an image first.", "{}", "-", current_session_id

    pref_prov = _extract_provider_id(preferred_provider)

    try:
        result = garment_engine.analyze_garment(
            image_input=image,
            custom_prompt=prompt if prompt.strip() else None,
            custom_json_schema=json_format if json_format.strip() else None,
            session_id=current_session_id if current_session_id else None,
            preferred_provider=pref_prov,
        )

        parsed = result["parsed_json"]
        key_rec = result["key_used"]

        summary_md = f"""### 👗 Garment Analysis Summary
- **Category:** `{parsed.get('garment_category', 'N/A')}` ({parsed.get('sub_category', '')})
- **Gender Target:** `{parsed.get('gender_target', 'N/A')}`
- **Primary Color:** `{parsed.get('colors', {}).get('primary', 'N/A')}` (Palette: *{parsed.get('colors', {}).get('palette_family', 'N/A')}*)
- **Estimated Material:** `{parsed.get('fabric_material', {}).get('primary_estimate', 'N/A')}` (Texture: *{parsed.get('fabric_material', {}).get('texture', 'N/A')}*)
- **Fit / Silhouette:** `{parsed.get('style_and_cut', {}).get('fit', 'N/A')}` | Neckline: `{parsed.get('style_and_cut', {}).get('neckline_or_collar', 'N/A')}`
- **Pattern / Print:** `{parsed.get('style_and_cut', {}).get('pattern_print', 'N/A')}`
- **Estimated Condition:** `{parsed.get('condition_and_quality', {}).get('estimated_grade', 'N/A')}`
- **Confidence Score:** `{parsed.get('confidence_score', 'N/A')}`

> **Description:** {parsed.get('summary', 'Analysis completed.')}
"""

        status_info = (
            f"**Provider Used:** `{key_rec['provider'].upper()}` | "
            f"**Key:** `{key_rec['masked_key']}` | "
            f"**Model:** `{result['model_used']}` | "
            f"**Rotation Attempts:** `{result['attempts_used']}`"
        )

        pretty_json = json.dumps(parsed, indent=2)
        return summary_md, pretty_json, status_info, result["session_id"]

    except Exception as e:
        error_msg = f"❌ Analysis Error: {str(e)}"
        return error_msg, json.dumps({"error": str(e)}, indent=2), "Error occurred during execution", current_session_id


def handle_pack_analysis(folder_path, uploaded_files, pack_id, source, save_in_folder, provider_choice):
    target = None
    if folder_path and folder_path.strip():
        target = folder_path.strip()
    elif uploaded_files:
        target = [f.name for f in uploaded_files]
    if not target:
        return "⚠️ Please provide either a folder path or upload image files.", "{}", "<p>No report yet.</p>", "-", []

    pref_prov = _extract_provider_id(provider_choice)

    try:
        res = pack_analyzer.analyze_pack(
            folder_or_files=target,
            pack_id=pack_id.strip() if pack_id and pack_id.strip() else None,
            source=source.strip() if source and source.strip() else "libas",
            save_result=save_in_folder,
            preferred_provider=pref_prov,
        )
        parsed = res["parsed_json"]
        saved_path = res["saved_file_path"]
        key_rec = res["key_used"]

        shots_rows = []
        for s in parsed.get("shots", []):
            shots_rows.append(
                [
                    s.get("image", "-"),
                    s.get("kind", "-"),
                    s.get("view", "-"),
                    s.get("pose", "-"),
                    "Yes" if s.get("face_visible") else "No",
                    "Yes" if s.get("hands_visible") else "No",
                ]
            )

        g = parsed.get("garment", {})
        m = parsed.get("model", {})
        b = parsed.get("background", {})
        summary_md = f"""### 👗 Pack Analysis: `{res['pack_id']}`
- **Source:** `{parsed.get('source', 'libas')}` | **Gender:** `{parsed.get('gender', 'women')}` | **Mood:** `{parsed.get('fashion_mood', '-')}`
- **Garment:** `{g.get('name', '-')}`
- **Category:** `{g.get('category', '-')}` | **Fabric:** `{g.get('fabric', '-')}` | **Occasion:** `{g.get('occasion', '-')}`
- **Design Pattern:** `{g.get('design_pattern', '-')}` ({g.get('design_description', '-')})
- **Work:** `{', '.join(g.get('work', [])) if isinstance(g.get('work'), list) else '-'}` (Level: *{g.get('work_level', '-')}*)
- **Model Pose / View:** `{m.get('view', '-')}` | `{m.get('pose', '-')}`
- **Background:** `{b.get('name', '-')}` ({b.get('environment', '-')}, {b.get('lighting', '-')})
"""
        status_info = (
            f"**Images Inspected:** `{res['total_images']}` | "
            f"**Provider:** `{key_rec['provider'].upper()}` | "
            f"**Key:** `{key_rec['masked_key']}` | "
            f"**Model:** `{res['model_used']}`\n"
        )
        if saved_path:
            status_info += f"\n💾 **Successfully Saved JSON:** `{saved_path}`"
        if res.get("saved_html_path"):
            status_info += f"\n🌐 **Successfully Saved HTML:** `{res['saved_html_path']}`"
        if not saved_path:
            status_info += "\n*(File not saved to disk; output displayed below)*"

        folder_ref = os.path.dirname(saved_path) if saved_path else (target if isinstance(target, str) else None)
        html_doc = render_garment_html(parsed, folder_path=folder_ref, drive_url=res.get("drive_url", ""), inline_images=True)
        return summary_md, json.dumps(parsed, indent=2, ensure_ascii=False), _wrap_html_iframe(html_doc), status_info, shots_rows

    except Exception as e:
        return f"❌ Pack Analysis Error: {str(e)}", json.dumps({"error": str(e)}, indent=2), "<p style='color:#f87171'>Error occurred.</p>", "Error occurred during execution", []


def handle_hermes_chat(user_message, history, current_session_id, preferred_provider):
    if not user_message.strip():
        return history, current_session_id

    pref_prov = _extract_provider_id(preferred_provider)

    try:
        res = hermes_adapter.chat(
            user_message=user_message,
            session_id=current_session_id if current_session_id else None,
            preferred_provider=pref_prov,
        )

        reply = res["response"]
        session_id = res["session_id"]

        history = history or []
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})
        return history, session_id
    except Exception as e:
        history = history or []
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": f"⚠️ Error: {str(e)}"})
        return history, current_session_id


custom_css = """
.header-card {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    padding: 18px 22px;
    border-radius: 10px;
    margin-bottom: 12px;
}
"""


def _is_gradio_6_or_newer() -> bool:
    try:
        major = int(str(getattr(gr, "__version__", "4")).split(".")[0])
        return major >= 6
    except Exception:
        return False


def get_launch_kwargs() -> dict:
    if _is_gradio_6_or_newer():
        return {"css": custom_css, "theme": gr.themes.Soft()}
    return {}


def create_dashboard() -> gr.Blocks:
    blocks_kwargs: dict = {"title": "Hermes-FreeLLM Agent & Garment Studio"}
    if not _is_gradio_6_or_newer():
        blocks_kwargs["css"] = custom_css
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        current_session_state = gr.State("")

        gr.Markdown(
            """
            <div class="header-card">
                <h1>👗 Hermes-FreeLLM: Multi-Provider Key Rotator & Garment Studio</h1>
                <p>Coarena &bull; Infron &bull; Requesty &bull; Groq &bull; Numes &bull; TokenHarbor &bull; Cloudflare &bull; OpenRouter &bull; Gemini</p>
            </div>
            """
        )

        with gr.Tabs():
            # TAB 1: Live Monitor & Running Analysis
            with gr.Tab("📊 Live Monitor & Running Analysis"):
                live_banner = gr.Markdown("### ⚪ Loading live status...")

                with gr.Row():
                    total_box = gr.Number(label="Total Keys", value=0, interactive=False)
                    active_box = gr.Number(label="🟢 Active", value=0, interactive=False)
                    inflight_box = gr.Number(label="⚡ In-Flight Now", value=0, interactive=False)
                    cooldown_box = gr.Number(label="🟡 Cooldown", value=0, interactive=False)
                    exhausted_box = gr.Number(label="🔴 Exhausted", value=0, interactive=False)
                    tokens_box = gr.Number(label="🔢 Tokens Used", value=0, interactive=False)

                with gr.Row():
                    refresh_stats_btn = gr.Button("🔄 Refresh Now", variant="secondary")
                    reset_cooldown_btn = gr.Button("♻️ Reset All Cooldowns", variant="stop")

                gr.Markdown("#### ⚡ Currently Running Analyses (Live Provider & Key)")
                running_tasks_table = gr.Dataframe(
                    headers=["Pack / Task", "Running Provider", "Masked Key", "Model", "Status", "Attempt", "Elapsed"],
                    interactive=False,
                )

                gr.Markdown("#### ✅ Completed Garment Analyses (Click any row to inspect JSON & Drive Folder Link)")
                completed_packs_table = gr.Dataframe(
                    headers=["Time", "Pack ID", "Images", "Provider", "Key", "Duration", "Saved JSON Path", "Google Drive Link"],
                    interactive=False,
                )
                with gr.Accordion("📄 Quick JSON & HTML Visual Report Inspector (Click any completed row above)", open=True):
                    with gr.Row():
                        preview_path_box = gr.Textbox(
                            placeholder="Click any completed row above, or leave empty to preview latest completed pack...",
                            label="garment-analysis.json Path",
                            scale=4,
                        )
                        preview_latest_btn = gr.Button("📄 Preview Latest Report", variant="primary", scale=1)
                    preview_status_md = gr.Markdown("")
                    with gr.Tabs():
                        with gr.Tab("🎨 Visual HTML Dashboard Report"):
                            preview_html_view = gr.HTML("<p style='color:#94a3b8'>Select a completed row or click Preview Latest Report.</p>")
                        with gr.Tab("🧾 Raw JSON"):
                            preview_json_code = gr.Code(label="Saved garment-analysis.json", language="json", lines=18)

                gr.Markdown("#### 🏢 Provider Summary & Quota Stats")
                provider_table = gr.Dataframe(
                    headers=["Provider", "Total Keys", "Active", "In-Flight", "Cooldown", "Exhausted", "Total Req", "Success", "Failed", "Tokens", "Avg Speed", "JSON OK %", "Score"],
                    interactive=False,
                )

                gr.Markdown("#### 📜 Live Rotation & Activity Feed")
                activity_table = gr.Dataframe(
                    headers=["Time", "Level", "Pack / Task", "Provider", "Key", "Model", "Event"],
                    interactive=False,
                )

                gr.Markdown("#### 🔑 Detailed Key Inventory (Masked)")
                keys_table = gr.Dataframe(
                    headers=["Key ID", "Provider", "Masked Key", "Status", "In-Flight", "RPM Now", "Daily Req", "Cooldown Left", "Total Req", "Success", "Failed", "Tokens", "Last Model", "Last Error"],
                    interactive=False,
                )

                monitor_outputs = [
                    live_banner,
                    total_box,
                    active_box,
                    inflight_box,
                    cooldown_box,
                    exhausted_box,
                    tokens_box,
                    running_tasks_table,
                    completed_packs_table,
                    provider_table,
                    activity_table,
                    keys_table,
                ]

                completed_packs_table.select(
                    fn=handle_completed_row_select,
                    inputs=[completed_packs_table],
                    outputs=[preview_path_box, preview_json_code, preview_html_view, preview_status_md],
                )
                preview_latest_btn.click(
                    fn=handle_preview_json,
                    inputs=[preview_path_box],
                    outputs=[preview_json_code, preview_html_view, preview_status_md],
                )

                refresh_stats_btn.click(fn=get_monitor_data, outputs=monitor_outputs)
                reset_cooldown_btn.click(
                    fn=handle_reset_cooldowns,
                    outputs=[gr.Textbox(visible=False), *monitor_outputs],
                )

            # TAB 2: Batch Drive Runner (1000+ Folders)
            with gr.Tab("⚡ Batch Drive Runner (1000+ Folders)"):
                gr.Markdown("### 🚀 Run Unattended Batch Garment Analysis Across Google Drive")
                gr.Markdown(
                    "Processes all garment folders concurrently using your multi-provider key pool, "
                    "and saves `garment-analysis.json` directly into every folder. View live running providers in **📊 Live Monitor**."
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        batch_folder_input = gr.Textbox(
                            value="/content/drive/MyDrive/Gemini/Ecom Photoshoot/ALL IMAGE/Vastralook Saree/libas/libas saree images",
                            label="Google Drive Root Folder Path",
                        )
                        with gr.Row():
                            batch_workers = gr.Slider(minimum=1, maximum=12, step=1, value=4, label="Parallel Workers")
                            batch_limit = gr.Number(value=0, precision=0, label="Max Packs Limit (0 = All)")
                        with gr.Row():
                            batch_source = gr.Textbox(placeholder="Auto-detect (e.g. libas, sudathi)", label="Brand / Source Override")
                            batch_provider = gr.Dropdown(
                                choices=ALL_PROVIDER_CHOICES,
                                value="Auto-Rotate (Best Available)",
                                label="Provider Strategy",
                            )
                        batch_skip = gr.Checkbox(value=True, label="Skip folders that already contain garment-analysis.json or photoshoot.json")
                        with gr.Row():
                            batch_order = gr.Dropdown(
                                choices=["forward", "reverse", "random"],
                                value="forward",
                                label="Multi-Colab Scan Order (use 'reverse' on 2nd Colab)",
                            )
                            batch_start_from = gr.Textbox(
                                placeholder="e.g. 251 (leave blank = auto-skip completed & finish all)",
                                label="Start From Folder / Number (Optional)",
                            )
                        with gr.Row():
                            start_batch_btn = gr.Button("▶️ Start Batch Analysis", variant="primary", size="lg")
                            stop_batch_btn = gr.Button("⏹️ Stop Batch", variant="stop", size="lg")
                        batch_status_md = gr.Markdown("Ready.")

                start_batch_btn.click(
                    fn=handle_start_batch,
                    inputs=[batch_folder_input, batch_workers, batch_source, batch_provider, batch_skip, batch_limit, batch_order, batch_start_from],
                    outputs=[batch_status_md],
                )
                stop_batch_btn.click(fn=handle_stop_batch, outputs=[batch_status_md])

            # TAB 3: Multi-Image Drive Pack Analyzer
            with gr.Tab("📁 Multi-Image Drive Pack Analyzer"):
                gr.Markdown("### 📂 Inspect One Garment Pack (Multiple Shots)")
                with gr.Row():
                    with gr.Column(scale=1):
                        folder_input = gr.Textbox(
                            placeholder="/content/drive/MyDrive/.../0008_70485S163",
                            label="Google Drive / Local Folder Path",
                        )
                        pack_files_upload = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="OR Upload Multiple Images from Device",
                        )
                        with gr.Row():
                            pack_id_input = gr.Textbox(placeholder="Auto-inferred from folder if empty", label="Pack ID")
                            source_input = gr.Textbox(value="libas", label="Brand / Source")

                        pack_provider_choice = gr.Dropdown(
                            choices=ALL_PROVIDER_CHOICES,
                            value="Auto-Rotate (Best Available)",
                            label="Target Provider Strategy",
                        )
                        save_checkbox = gr.Checkbox(value=True, label="💾 Save 'garment-analysis.json' & 'garment-analysis.html' in folder")
                        run_pack_btn = gr.Button("🚀 Analyze Multi-Image Pack", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        pack_exec_status = gr.Markdown("Ready to inspect pack.")
                        pack_summary_display = gr.Markdown("### Pack Summary\n*Select a folder or upload images to begin.*")
                        shots_table = gr.Dataframe(
                            headers=["Image Filename", "Kind", "View", "Pose", "Face Visible", "Hands Visible"],
                            label="📸 Per-Image Shots Breakdown",
                            interactive=False,
                        )
                        with gr.Tabs():
                            with gr.Tab("🎨 Visual HTML Report"):
                                pack_html_display = gr.HTML("<p style='color:#94a3b8'>Run analysis to view HTML report.</p>")
                            with gr.Tab("🧾 Strict JSON"):
                                pack_json_display = gr.Code(label="Strict Garment Analysis JSON Output", language="json", lines=16)

                run_pack_btn.click(
                    fn=handle_pack_analysis,
                    inputs=[folder_input, pack_files_upload, pack_id_input, source_input, save_checkbox, pack_provider_choice],
                    outputs=[pack_summary_display, pack_json_display, pack_html_display, pack_exec_status, shots_table],
                )

            # TAB 4: Single Garment Analysis Studio
            with gr.Tab("👗 Single Garment Studio"):
                with gr.Row():
                    with gr.Column(scale=1):
                        garment_image = gr.Image(type="pil", label="Upload Garment Image (JPG/PNG/WebP)")
                        provider_choice = gr.Dropdown(
                            choices=ALL_PROVIDER_CHOICES,
                            value="Auto-Rotate (Best Available)",
                            label="Target Provider Strategy",
                        )
                        custom_prompt = gr.Textbox(
                            value=DEFAULT_GARMENT_PROMPT,
                            lines=6,
                            label="Analysis Prompt / Instructions (Editable)",
                        )
                        with gr.Accordion("⚙️ Custom JSON Output Schema (Optional)", open=False):
                            custom_schema = gr.Textbox(
                                placeholder="Paste custom JSON schema if you want a specific schema format...",
                                lines=5,
                                label="Custom JSON Schema",
                            )
                        analyze_btn = gr.Button("🚀 Analyze Garment", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        exec_status = gr.Markdown("Ready to analyze.")
                        summary_display = gr.Markdown("### Analysis Summary\n*Upload an image and click analyze.*")
                        json_display = gr.Code(label="Strict Formatted JSON Output", language="json", lines=14)

                analyze_btn.click(
                    fn=handle_garment_analysis,
                    inputs=[garment_image, custom_prompt, custom_schema, provider_choice, current_session_state],
                    outputs=[summary_display, json_display, exec_status, current_session_state],
                )

            # TAB 5: Provider Models & Rate Limits
            with gr.Tab("🎛️ Provider Models & Rate Limits"):
                gr.Markdown("### Configure Free Vision Models, Requests/Min (RPM), and Requests/Day (RPD) Per Provider")
                gr.Markdown(
                    "The rotator automatically paces every key below its RPM cap, switches to another key/provider during cooldown, "
                    "and re-enables the key automatically once the minute window resets."
                )
                provider_cfg_table = gr.Dataframe(
                    headers=["Provider", "Display Name", "Keys (Active/Total)", "Selected Vision Model", "Max RPM", "Max RPD", "Available Free / Vision Models"],
                    interactive=False,
                )
                with gr.Row():
                    cfg_provider_dd = gr.Dropdown(
                        choices=list(PROVIDER_CONFIGS.keys()),
                        value="openrouter",
                        label="Select Provider to Configure",
                    )
                    cfg_model_dd = gr.Dropdown(
                        choices=PROVIDER_CONFIGS["openrouter"]["vision_models"],
                        value=PROVIDER_CONFIGS["openrouter"]["vision_models"][0],
                        allow_custom_value=True,
                        label="Vision Model (Choose or Type Model ID)",
                    )
                with gr.Row():
                    cfg_rpm_box = gr.Number(value=18, precision=0, label="Max Requests Per Minute (RPM per key)")
                    cfg_rpd_box = gr.Number(value=50, precision=0, label="Max Requests Per Day (RPD per key)")
                with gr.Row():
                    save_cfg_btn = gr.Button("💾 Save Model & Rate Limit Settings", variant="primary")
                    discover_cfg_btn = gr.Button("🔍 Discover Live Free Models for This Provider", variant="secondary")
                    refresh_cfg_btn = gr.Button("🔄 Refresh Table")
                cfg_status_md = gr.Markdown("")

                cfg_provider_dd.change(
                    fn=handle_provider_select,
                    inputs=[cfg_provider_dd],
                    outputs=[cfg_model_dd, cfg_rpm_box, cfg_rpd_box],
                )
                save_cfg_btn.click(
                    fn=handle_save_provider_config,
                    inputs=[cfg_provider_dd, cfg_model_dd, cfg_rpm_box, cfg_rpd_box],
                    outputs=[cfg_status_md, provider_cfg_table],
                )
                discover_cfg_btn.click(
                    fn=handle_discover_single_provider,
                    inputs=[cfg_provider_dd],
                    outputs=[cfg_status_md, cfg_model_dd, provider_cfg_table],
                )
                refresh_cfg_btn.click(fn=get_provider_config_table, outputs=[provider_cfg_table])

            # TAB 6: Key Management & Multi-Provider Importer
            with gr.Tab("🔑 Key Management & Importer"):
                gr.Markdown("### Bulk Import Keys Across All Providers")
                gr.Markdown(
                    "Paste keys in **any** format (one per line). Auto-detects prefixes and URL context:\n"
                    "- `coa_...` &rarr; **Coarena** | `rqsty-sk-...` &rarr; **Requesty** | `gsk_...` &rarr; **Groq**\n"
                    "- `sk-numes-...` &rarr; **Numes** | `thk_...` &rarr; **Token Harbor** | `cfut_...` &rarr; **Cloudflare**\n"
                    "- `sk-or-...` &rarr; **OpenRouter** | `AIza...` &rarr; **Gemini** | `csk-...` &rarr; **Cerebras**\n"
                    "- Or prefix explicitly: `infron:sk-...`, `cloudflare:ACCOUNT_ID:cfut_...`"
                )
                with gr.Row():
                    cf_account_input = gr.Textbox(
                        value=rotator.default_cloudflare_account_id,
                        placeholder="32-char Cloudflare Account ID (optional, pairs with cfut_ tokens)",
                        label="Default Cloudflare Account ID",
                    )
                    generic_sk_dropdown = gr.Dropdown(
                        choices=["infron", "openrouter", "numes"],
                        value="infron",
                        label="Default Provider for bare 'sk-...' keys",
                    )
                bulk_input = gr.Textbox(
                    placeholder="coa_...\ninfron:sk-...\nrqsty-sk-...\ngsk_...\nsk-numes-...\nthk_live_...\ncfut_...\nsk-or-v1-...",
                    lines=10,
                    label="Paste Keys (100+ supported — URLs & curl noise are ignored safely)",
                )
                with gr.Row():
                    import_btn = gr.Button("📥 Import Keys to Pool", variant="primary")
                    probe_btn = gr.Button("🔍 Test Keys & Auto-Discover Vision Models", variant="secondary")
                    clear_keys_btn = gr.Button("🗑️ Clear All Keys", variant="stop")

                import_status = gr.Markdown("")
                probe_table = gr.Dataframe(
                    headers=["Provider", "Sample Key", "Status", "HTTP Code", "Discovered Vision Models", "Error"],
                    label="Provider Reachability & Model Discovery",
                    interactive=False,
                )

                import_btn.click(
                    fn=handle_bulk_import,
                    inputs=[bulk_input, cf_account_input, generic_sk_dropdown],
                    outputs=[import_status, *monitor_outputs],
                )
                probe_btn.click(fn=handle_probe_providers, outputs=[probe_table])
                clear_keys_btn.click(fn=handle_clear_keys, outputs=[import_status, *monitor_outputs])

            # TAB 6: Hermes Agent Interactive Chat
            with gr.Tab("🤖 Hermes Agent Chat"):
                gr.Markdown("### Chat with Hermes Agent (Context-Preserved Across Key Rotations)")
                chatbot_kwargs = {"label": "Hermes Conversation"}
                if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                    chatbot_kwargs["type"] = "messages"
                chatbot = gr.Chatbot(**chatbot_kwargs)
                with gr.Row():
                    chat_input = gr.Textbox(placeholder="Ask Hermes anything or inquire about your garment...", scale=4, label="Message")
                    chat_provider = gr.Dropdown(choices=ALL_PROVIDER_CHOICES, value="Auto-Rotate (Best Available)", label="Provider", scale=1)
                with gr.Row():
                    send_btn = gr.Button("Send Message", variant="primary")
                    clear_btn = gr.Button("Clear Chat")

                send_btn.click(
                    fn=handle_hermes_chat,
                    inputs=[chat_input, chatbot, current_session_state, chat_provider],
                    outputs=[chatbot, current_session_state],
                )
                clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, current_session_state])

        # Populate initial stats on load
        demo.load(fn=get_monitor_data, outputs=monitor_outputs)
        demo.load(fn=get_provider_config_table, outputs=[provider_cfg_table])

        # Auto-refresh live monitor every 2 seconds if Gradio Timer is available
        if hasattr(gr, "Timer"):
            timer = gr.Timer(2.0)
            timer.tick(fn=get_monitor_data, outputs=monitor_outputs)

    return demo


if __name__ == "__main__":
    demo = create_dashboard()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True, **get_launch_kwargs())
