# 👗 Hermes-FreeLLM: Multi-Key Agent & Google Drive Garment Studio

> **Combines Nous Research Hermes Agent with FreeLLMAPI's Multi-Provider Rotation.**  
> Aggregate 100+ free API keys, eliminate 429 quota disruptions with zero-context-loss failovers, and perform multi-image Google Drive garment pack analysis with strict JSON extraction and automatic saving inside Google Colab.

---

## 🌟 Key Highlights

- **100+ Free API Key Rotator**: Seamlessly manages massive pools of keys across **Google Gemini Free Tier**, **Groq**, **OpenRouter**, **Cerebras**, **Mistral**, and **Together AI**.
- **Context-Preserving Failover**: When an API key hits rate limits (RPM/TPM) or daily exhaustion (RPD), the request is automatically retried on the next available key **without losing conversation history, session memory, or image context**.
- **Multi-Image Google Drive Pack Analyzer**:
  - Automatically scans garment folders (e.g. `sudathi saree images/0008_70485S163`) containing multiple shots (`..._1.jpg`, `..._2.jpg`, `..._6.jpg`, etc.).
  - Combines observations from all angles into **ONE comprehensive `garment-analysis.json`**.
  - **Saves the resulting `garment-analysis.json` directly back into that same Drive folder!**
- **Strict JSON Schema Compliance**:
  - Generates exact fields for `garment`, `upper_garment`, `lower_garment`, `background` (environment, objects, colors), `accessories` (necklace, earrings, bangles, rings), `makeup`, `nails`, `model` (poses, view, framing), `shots` breakdown, and `_meta`.
- **Live Health & Quota Dashboard**: Real-time Gradio dashboard displaying active vs. exhausted keys, per-provider token counts, remaining cooldown timers, and a side-by-side garment inspection studio.
- **Google Colab 1-Click Launch**: Includes a pre-configured Jupyter Notebook (`notebooks/hermes_garment_colab.ipynb`) with Google Drive mounting and public `gradio.live` link.

---

## 🏗️ Architecture

```
                                  +-----------------------------+
                                  |   User Browser / Colab UI   |
                                  +--------------+--------------+
                                                 |
                                                 v
                      +----------------------------------------------------+
                      |            Gradio / FastAPI Web Dashboard          |
                      |   [Drive Pack Analyzer] [Key Monitor] [Chat]       |
                      +--------------------------+-------------------------+
                                                 |
                                                 v
                      +----------------------------------------------------+
                      |       Session & Context Manager (SQLite Store)     |
                      |    (Preserves multi-turn chat & image history)     |
                      +--------------------------+-------------------------+
                                                 |
                                                 v
                      +----------------------------------------------------+
                      |         Smart Multi-Key Rotator Gateway            |
                      |  - 429 / Daily Quota Detection                     |
                      |  - Least-Used & Round-Robin Balancing              |
                      |  - Vision Model Filtering                          |
                      +--------------------------+-------------------------+
                                                 |
                 +-------------------------------+-------------------------------+
                 |                               |                               |
                 v                               v                               v
    +-------------------------+     +-------------------------+     +-------------------------+
    |  Google AI Studio Pool  |     |        Groq Pool        |     |     OpenRouter Pool     |
    | (Gemini 2.5/2.0 Flash)  |     |  (Llama 3.2 11B Vision) |     |  (Qwen 2.5 VL 72B Free) |
    |      (40+ Keys)         |     |       (20+ Keys)        |     |       (20+ Keys)        |
    +-------------------------+     +-------------------------+     +-------------------------+
```

---

## 🚀 Quick Start in Google Colab

### 1. Mount Google Drive and Run Dashboard
Open `notebooks/hermes_garment_colab.ipynb` in Colab, or run in a cell:

```python
# Mount your Drive
from google.colab import drive
drive.mount('/content/drive')

# Clone & Install
!git clone https://github.com/romitvaghani719-beep/llmapiworld.git
%cd llmapiworld
!pip install -r requirements.txt

# Launch Dashboard with public URL
!python main.py --mode both --share
```

### 2. Batch Process Entire Drive Folders (Automated)
To automatically analyze all garment folders in your Google Drive and save `garment-analysis.json` in each:

```bash
!python batch_drive_analyzer.py --folder "/content/drive/MyDrive/sudathi saree images"
```
- It automatically skips packs where `garment-analysis.json` is already present.
- It rotates through all your free keys automatically when rate limits (429) occur.

---

## 🔑 Managing Your 100+ API Keys

Inside the Dashboard:
1. Navigate to the **"Key Management & Importer"** tab.
2. Paste all your keys in bulk (one per line). The parser auto-detects:
   - `AIzaSy...` &rarr; Google Gemini
   - `gsk_...` &rarr; Groq
   - `sk-or-...` &rarr; OpenRouter
   - `csk-...` &rarr; Cerebras
   - Or prefix explicitly: `provider:your_key` (e.g. `gemini:AIzaSy...`).
3. Click **"Import Keys to Pool"**.
4. Check the **"Key & Quota Monitor"** tab to see your active key counts and cooldown trackers.

---

## 👗 Reference JSON Schema (`garment-analysis.json`)

```json
{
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
    "upper_garment": { ... },
    "lower_garment": { ... },
    "colors": [ ... ],
    "design_pattern": "floral",
    "work": ["embroidery", "zari"],
    "work_level": "medium",
    "best_outfit_colors": [ ... ]
  },
  "background": { ... },
  "accessories": { ... },
  "makeup": { ... },
  "nails": { ... },
  "model": { ... },
  "shots": [
    {
      "image": "70485S163_1.jpg",
      "kind": "garment detail",
      "image_ratio": "4:5",
      "view": null,
      "face_visible": false,
      "hands_visible": false
    },
    ...
  ],
  "_meta": {
    "path": "0008_70485S163",
    "model": "gemini-2.5-flash",
    "pictures": 5,
    "main_picture": "70485S163_2.jpg",
    "pictures_used": { ... }
  }
}
```

---

## 📄 License
MIT License. Inspired by [Nous Research Hermes Agent](https://github.com/nousresearch/hermes-agent) and [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi).
