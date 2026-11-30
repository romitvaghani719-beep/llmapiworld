# 👗 Hermes-FreeLLM: Multi-Key Agent & Garment Analysis Studio

> **Combines Nous Research Hermes Agent with FreeLLMAPI's Multi-Provider Rotation.**  
> Aggregate 100+ free API keys, eliminate 429 quota disruptions with zero-context-loss failovers, and perform automated multimodal garment analysis with strict JSON extraction inside Google Colab.

---

## 🌟 Key Highlights

- **100+ Free API Key Rotator**: Seamlessly manages massive pools of keys across **Google Gemini Free Tier**, **Groq**, **OpenRouter**, **Cerebras**, **Mistral**, and **Together AI**.
- **Context-Preserving Failover**: When an API key hits rate limits (RPM/TPM) or daily exhaustion (RPD), the request is automatically retried on the next available key **without losing conversation history, session memory, or image context**.
- **Specialized Garment Analysis Engine**: Accepts fashion apparel and textile images (JPG, PNG, WebP), extracts fine-grained attributes (category, material composition, silhouette, neckline, patterns, colors, care, defects), and outputs **strictly validated JSON**.
- **Live Health & Quota Dashboard**: Real-time Gradio dashboard displaying active vs. exhausted keys, per-provider token counts, remaining cooldown timers, and a side-by-side garment inspection studio.
- **Google Colab 1-Click Launch**: Includes a pre-configured Jupyter Notebook (`notebooks/hermes_garment_colab.ipynb`) that launches a public `gradio.live` link directly from a free Colab VM.
- **Built-in OpenAI-Compatible Gateway**: Exposes a local `/v1/chat/completions` proxy so any external tool or Hermes Agent CLI can connect natively.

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
                      |   [Garment Studio] [Key Monitor] [Hermes Chat]     |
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

## 🚀 Quick Start (Google Colab)

### Option 1: Using the Colab Notebook
1. Open Google Colab: [colab.research.google.com](https://colab.research.google.com).
2. Upload and open [`notebooks/hermes_garment_colab.ipynb`](notebooks/hermes_garment_colab.ipynb).
3. Run the cells in order. The last cell will output a public URL:
   ```
   Running on local URL: http://0.0.0.0:7860
   Running on public URL: https://xxxxxxxx.gradio.live
   ```
4. Click the link to open your live dashboard!

### Option 2: Running via Colab Terminal / Code Cell
```bash
!git clone https://github.com/YOUR_USERNAME/llmapiworld.git
%cd llmapiworld
!pip install -r requirements.txt
!python main.py --mode both --share
```

---

## 💻 Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/llmapiworld.git
   cd llmapiworld
   ```

2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Dashboard:**
   ```bash
   python main.py --mode both
   ```
   Open `http://localhost:7860` in your browser.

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

## 👗 Garment Analysis Output Schema

The engine outputs structured JSON matching industry apparel specifications:

```json
{
  "garment_category": "Blazer",
  "sub_category": "Double-breasted Tailored Blazer",
  "gender_target": "Women",
  "colors": {
    "primary": "Navy Blue",
    "secondary": ["Gold"],
    "palette_family": "Monochrome / Classic"
  },
  "fabric_material": {
    "primary_estimate": "Wool Blend with Silk Lining",
    "texture": "Smooth, Structured Weave",
    "weight_feel": "Medium"
  },
  "style_and_cut": {
    "fit": "Tailored",
    "neckline_or_collar": "Peaked Lapel",
    "sleeve_type": "Long Sleeve with button cuffs",
    "closure_type": "Double-breasted Gold Buttons",
    "pattern_print": "Solid",
    "hemline": "Mid-hip straight hem"
  },
  "occasions": ["Business Formal", "Evening Cocktail"],
  "care_instructions_estimate": ["Dry Clean Only"],
  "condition_and_quality": {
    "estimated_grade": "Pristine / New",
    "visible_defects": ["None"],
    "craftsmanship_notes": "Clean pick-stitching along lapels and functioning sleeve buttons"
  },
  "confidence_score": 0.98,
  "summary": "High-end navy tailored double-breasted blazer featuring gold-tone engraved buttons and peak lapels."
}
```

---

## 📦 Pushing to GitHub

To push this project to your new GitHub repository:

```bash
git init
git add .
git commit -m "Initial commit: Hermes Agent + FreeLLM multi-key rotator and garment studio"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

---

## 📄 License
MIT License. Incorporates components inspired by [Nous Research Hermes Agent](https://github.com/nousresearch/hermes-agent) and [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi).
