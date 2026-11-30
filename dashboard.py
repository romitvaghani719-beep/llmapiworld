import os
import json
import gradio as gr
from PIL import Image

from core.rotator import MultiKeyRotator
from core.session import SessionManager
from core.garment_engine import GarmentAnalysisEngine, DEFAULT_GARMENT_PROMPT
from core.pack_analyzer import DrivePackAnalyzer
from core.hermes_adapter import HermesAgentAdapter

# Initialize core services
rotator = MultiKeyRotator(storage_path="data/keys.json")
session_manager = SessionManager(db_path="data/sessions.db")
garment_engine = GarmentAnalysisEngine(rotator=rotator, session_manager=session_manager)
pack_analyzer = DrivePackAnalyzer(rotator=rotator)
hermes_adapter = HermesAgentAdapter(rotator=rotator, session_manager=session_manager)

def get_monitor_data():
    stats = rotator.get_stats()
    
    total = stats["total_keys"]
    active = stats["active_keys"]
    cooldown = stats["cooldown_keys"]
    exhausted = stats["exhausted_keys"]

    # Table by provider
    prov_rows = []
    for prov, data in stats["by_provider"].items():
        prov_rows.append([
            prov.upper(),
            data.get("total", 0),
            data.get("active", 0),
            data.get("cooldown", 0),
            data.get("exhausted", 0)
        ])

    # Detailed keys table
    key_rows = []
    for k in stats["keys_list"]:
        key_rows.append([
            k["key_id"],
            k["provider"].upper(),
            k["masked_key"],
            k["status"].upper(),
            "Yes" if k["supports_vision"] else "No",
            f"{k['cooldown_remaining_sec']}s" if k["cooldown_remaining_sec"] > 0 else "-",
            k["total_requests"],
            k["successful_requests"],
            k["failed_requests"],
            k["last_error"][:40] if k["last_error"] else "-"
        ])

    return total, active, cooldown, exhausted, prov_rows, key_rows

def handle_bulk_import(raw_text: str):
    if not raw_text.strip():
        return "⚠️ Please paste at least one API key.", *get_monitor_data()
    
    count = rotator.bulk_import_keys(raw_text)
    msg = f"✅ Successfully imported and verified {count} API key(s)!"
    return msg, *get_monitor_data()

def handle_reset_cooldowns():
    rotator.reset_all_cooldowns()
    return "♻️ All cooldowns and exhaustion states have been reset to Active!", *get_monitor_data()

def handle_garment_analysis(image, prompt, json_format, preferred_provider, current_session_id):
    if image is None:
        return "⚠️ Please upload an image first.", "{}", "-", current_session_id

    pref_prov = None if preferred_provider == "Auto-Rotate (Best Available)" else preferred_provider.lower()
    
    try:
        result = garment_engine.analyze_garment(
            image_input=image,
            custom_prompt=prompt if prompt.strip() else None,
            custom_json_schema=json_format if json_format.strip() else None,
            session_id=current_session_id if current_session_id else None,
            preferred_provider=pref_prov
        )

        parsed = result["parsed_json"]
        key_rec = result["key_used"]
        
        # Render visual summary markdown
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
    else:
        return "⚠️ Please provide either a folder path or upload image files.", "{}", "-", []

    pref_prov = None if provider_choice == "Auto-Rotate (Best Available)" else provider_choice.lower()

    try:
        res = pack_analyzer.analyze_pack(
            folder_or_files=target,
            pack_id=pack_id.strip() if pack_id and pack_id.strip() else None,
            source=source.strip() if source and source.strip() else "sudathi",
            save_result=save_in_folder,
            preferred_provider=pref_prov
        )
        parsed = res["parsed_json"]
        saved_path = res["saved_file_path"]
        key_rec = res["key_used"]

        # Build shots table
        shots_rows = []
        for s in parsed.get("shots", []):
            shots_rows.append([
                s.get("image", "-"),
                s.get("kind", "-"),
                s.get("view", "-"),
                s.get("pose", "-"),
                "Yes" if s.get("face_visible") else "No",
                "Yes" if s.get("hands_visible") else "No"
            ])

        # Build summary
        g = parsed.get("garment", {})
        m = parsed.get("model", {})
        b = parsed.get("background", {})
        summary_md = f"""### 👗 Pack Analysis: `{res['pack_id']}`
- **Source:** `{parsed.get('source', 'sudathi')}` | **Gender:** `{parsed.get('gender', 'women')}` | **Mood:** `{parsed.get('fashion_mood', '-')}`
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
            status_info += f"\n💾 **Successfully Saved to:** `{saved_path}`"
        else:
            status_info += "\n*(File not saved to disk; output displayed below)*"

        return summary_md, json.dumps(parsed, indent=2), status_info, shots_rows

    except Exception as e:
        return f"❌ Pack Analysis Error: {str(e)}", json.dumps({"error": str(e)}, indent=2), "Error occurred during execution", []

def handle_hermes_chat(user_message, history, current_session_id, preferred_provider):
    if not user_message.strip():
        return history, current_session_id

    pref_prov = None if preferred_provider == "Auto-Rotate" else preferred_provider.lower()
    
    try:
        res = hermes_adapter.chat(
            user_message=user_message,
            session_id=current_session_id if current_session_id else None,
            preferred_provider=pref_prov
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

# Custom CSS for styling
custom_css = """
.metric-box {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
}
.header-card {
    background: linear-gradient(90deg, #3b82f6, #8b5cf6);
    color: white;
    padding: 20px;
    border-radius: 10px;
    margin-bottom: 15px;
}
"""

def create_dashboard() -> gr.Blocks:
    with gr.Blocks(title="Hermes-FreeLLM Agent & Garment Studio", css=custom_css, theme=gr.themes.Soft()) as demo:
        current_session_state = gr.State("")

        gr.Markdown(
            """
            <div class="header-card">
                <h1>👗 Hermes-FreeLLM: Multi-Key Agent & Garment Analysis</h1>
                <p>100+ Free API Key Rotator &bull; Multi-Image Google Drive Packs &bull; Zero Context Loss Failover &bull; Strict JSON Output</p>
            </div>
            """
        )

        with gr.Tabs():
            # TAB 1: Multi-Image Drive Pack Analyzer
            with gr.Tab("📁 Multi-Image Drive Pack Analyzer"):
                gr.Markdown("### 📂 Google Drive / Local Garment Pack Analyzer")
                gr.Markdown(
                    "Inspect multiple angles of a garment (`..._1.jpg`, `..._2.jpg`, etc.) and combine observations "
                    "into **ONE comprehensive `garment-analysis.json`** matching your exact schema."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        folder_input = gr.Textbox(
                            placeholder="/content/drive/MyDrive/sudathi saree images/0008_70485S163",
                            label="Google Drive / Local Folder Path (Colab: /content/drive/MyDrive/...)"
                        )
                        pack_files_upload = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="OR Upload Multiple Images from Device"
                        )
                        with gr.Row():
                            pack_id_input = gr.Textbox(placeholder="e.g. 0008_70485S163 (Auto-inferred from folder if empty)", label="Pack ID")
                            source_input = gr.Textbox(value="sudathi", label="Brand / Source")
                        
                        pack_provider_choice = gr.Dropdown(
                            choices=["Auto-Rotate (Best Available)", "Gemini", "Groq", "OpenRouter"],
                            value="Auto-Rotate (Best Available)",
                            label="Target Provider Strategy"
                        )
                        save_checkbox = gr.Checkbox(value=True, label="💾 Save 'garment-analysis.json' directly in folder")
                        run_pack_btn = gr.Button("🚀 Analyze Multi-Image Pack (Auto-Rotate Keys)", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        pack_exec_status = gr.Markdown("Ready to inspect pack.")
                        pack_summary_display = gr.Markdown("### Pack Summary\n*Select a folder or upload images to begin.*")
                        shots_table = gr.Dataframe(
                            headers=["Image Filename", "Kind", "View", "Pose", "Face Visible", "Hands Visible"],
                            label="📸 Per-Image Shots Breakdown",
                            interactive=False
                        )
                        pack_json_display = gr.Code(label="Strict Garment Analysis JSON Output", language="json", lines=16)

                run_pack_btn.click(
                    fn=handle_pack_analysis,
                    inputs=[folder_input, pack_files_upload, pack_id_input, source_input, save_checkbox, pack_provider_choice],
                    outputs=[pack_summary_display, pack_json_display, pack_exec_status, shots_table]
                )

            # TAB 2: Single Garment Analysis Studio
            with gr.Tab("👗 Single Garment Studio"):
                with gr.Row():
                    with gr.Column(scale=1):
                        garment_image = gr.Image(type="pil", label="Upload Garment Image (JPG/PNG/WebP)")
                        provider_choice = gr.Dropdown(
                            choices=["Auto-Rotate (Best Available)", "Gemini", "Groq", "OpenRouter", "Mistral"],
                            value="Auto-Rotate (Best Available)",
                            label="Target Provider Strategy"
                        )
                        custom_prompt = gr.Textbox(
                            value=DEFAULT_GARMENT_PROMPT,
                            lines=6,
                            label="Analysis Prompt / Instructions (Editable)"
                        )
                        with gr.Accordion("⚙️ Custom JSON Output Schema (Optional)", open=False):
                            custom_schema = gr.Textbox(
                                placeholder="Paste custom JSON schema if you want a specific schema format...",
                                lines=5,
                                label="Custom JSON Schema"
                            )
                        analyze_btn = gr.Button("🚀 Analyze Garment (Auto-Rotate Keys)", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        exec_status = gr.Markdown("Ready to analyze.")
                        summary_display = gr.Markdown("### Analysis Summary\n*Upload an image and click analyze to see results.*")
                        json_display = gr.Code(label="Strict Formatted JSON Output", language="json", lines=14)

                analyze_btn.click(
                    fn=handle_garment_analysis,
                    inputs=[garment_image, custom_prompt, custom_schema, provider_choice, current_session_state],
                    outputs=[summary_display, json_display, exec_status, current_session_state]
                )

            # TAB 3: Key & Quota Monitor
            with gr.Tab("📊 Key & Quota Monitor"):
                gr.Markdown("### Real-Time API Key Pool & Health Dashboard")
                with gr.Row():
                    total_box = gr.Number(label="Total Keys", value=0, interactive=False)
                    active_box = gr.Number(label="🟢 Active Keys", value=0, interactive=False)
                    cooldown_box = gr.Number(label="🟡 In Cooldown", value=0, interactive=False)
                    exhausted_box = gr.Number(label="🔴 Exhausted", value=0, interactive=False)

                with gr.Row():
                    refresh_stats_btn = gr.Button("🔄 Refresh Stats", variant="secondary")
                    reset_cooldown_btn = gr.Button("♻️ Reset All Cooldowns", variant="stop")

                gr.Markdown("#### Provider Summary")
                provider_table = gr.Dataframe(
                    headers=["Provider", "Total Keys", "Active", "Cooldown", "Exhausted"],
                    interactive=False
                )

                gr.Markdown("#### Detailed Key Inventory (Masked)")
                keys_table = gr.Dataframe(
                    headers=["Key ID", "Provider", "Masked Key", "Status", "Vision", "Cooldown Left", "Total Req", "Success", "Failed", "Last Error"],
                    interactive=False
                )

                refresh_stats_btn.click(
                    fn=get_monitor_data,
                    outputs=[total_box, active_box, cooldown_box, exhausted_box, provider_table, keys_table]
                )
                reset_cooldown_btn.click(
                    fn=handle_reset_cooldowns,
                    outputs=[gr.Textbox(visible=False), total_box, active_box, cooldown_box, exhausted_box, provider_table, keys_table]
                )

            # TAB 4: Bulk Key Management
            with gr.Tab("🔑 Key Management & Importer"):
                gr.Markdown("### Bulk Import 100+ Free API Keys")
                gr.Markdown(
                    "Paste your API keys below (one per line). Format can be `provider:api_key` or bare keys "
                    "(keys starting with `AIza` are recognized as **Gemini**, `gsk_` as **Groq**, `sk-or-` as **OpenRouter**, `csk-` as **Cerebras**)."
                )
                bulk_input = gr.Textbox(
                    placeholder="gemini:AIzaSy...\ngroq:gsk_...\nopenrouter:sk-or-...\ncerebras:csk-...",
                    lines=8,
                    label="Paste Keys (100+ supported)"
                )
                import_btn = gr.Button("📥 Import Keys to Pool", variant="primary")
                import_status = gr.Markdown("")

                import_btn.click(
                    fn=handle_bulk_import,
                    inputs=[bulk_input],
                    outputs=[import_status, total_box, active_box, cooldown_box, exhausted_box, provider_table, keys_table]
                )

            # TAB 5: Hermes Agent Interactive Chat
            with gr.Tab("🤖 Hermes Agent Chat"):
                gr.Markdown("### Chat with Hermes Agent (Context-Preserved Across Key Rotations)")
                chatbot = gr.Chatbot(label="Hermes Conversation", type="messages")
                with gr.Row():
                    chat_input = gr.Textbox(placeholder="Ask Hermes anything or inquire about your garment...", scale=4, label="Message")
                    chat_provider = gr.Dropdown(choices=["Auto-Rotate", "Gemini", "Groq", "OpenRouter"], value="Auto-Rotate", label="Provider", scale=1)
                with gr.Row():
                    send_btn = gr.Button("Send Message", variant="primary")
                    clear_btn = gr.Button("Clear Chat")

                send_btn.click(
                    fn=handle_hermes_chat,
                    inputs=[chat_input, chatbot, current_session_state, chat_provider],
                    outputs=[chatbot, current_session_state]
                )
                clear_btn.click(
                    fn=lambda: ([], ""),
                    outputs=[chatbot, current_session_state]
                )

        # Populate initial stats on load
        demo.load(
            fn=get_monitor_data,
            outputs=[total_box, active_box, cooldown_box, exhausted_box, provider_table, keys_table]
        )

    return demo

if __name__ == "__main__":
    demo = create_dashboard()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
