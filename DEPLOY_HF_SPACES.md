# Deploying Traversal Online to Hugging Face Spaces (Free Tier)

Follow these steps to publish your free public Traversal website on Hugging Face Spaces using the **Gradio SDK · Blank · ZeroGPU (Free)** option shown on the New Space page.

---

## 1. Create the Space on Hugging Face

On the **Create a new Space** form:
1. **Space name:** e.g. `traversal-ai`
2. **Select the Space SDK:** **Gradio** → choose **Blank** template *(Docker SDK is paid; `sdk: gradio` runs `app.py` on port `7860` for free)*
3. **Space hardware:** **ZeroGPU (Free)** *(Free accounts on Gradio run on ZeroGPU without requiring PRO for `CPU Basic`. Live bot play & 1v1 rooms run on CPU so visitors don't burn your daily ZeroGPU quota, while `/gradio` wires `@spaces.GPU` for ZeroGPU startup compatibility and on-demand GPU opening analysis)*
4. **Visibility:** **Public**
5. Click **Create Space**

---

## 2. Build the Minimal Space Bundle Locally

If you haven't already exported the compact weights (`11.42 MB` total), run:

```bash
.venv/bin/python prepare_online_bots.py --export --threads 2
```

Then package the clean Space directory (`hf_space_dist/`):

```bash
.venv/bin/python prepare_hf_space.py --out-dir hf_space_dist
```

This creates a lean ~12 MB folder containing:
- `README.md` (`sdk: gradio`, `python_version: "3.12"`, `app_file: app.py`)
- `.gitattributes` (Git LFS rules for `*.pt` model files)
- `requirements.txt` (ZeroGPU-safe unpinned `torch` + Numba + FastAPI + Uvicorn + WebSockets)
- `app.py`, `web_server.py`, `visualizer.py`, `online_bots.py`, `traversal_env.py`, `encoder.py`, `model.py`, `mcts.py`, `train.py`, `elo_system.py`
- `static/` and `deploy_models/` (`train_v8/best.pt` + `train_v6/best.pt`)

---

## 3. Push to Your Hugging Face Space

```bash
cd hf_space_dist
git init
git lfs install
git branch -M main
git remote add origin https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
git add .
git commit -m "Deploy Traversal Online (continuous 3D + bots + 1v1 links)"
git push -u origin main
```

> **Tip:** A freshly created Hugging Face Space already contains an initial `README.md` commit on `main`. If `git push -u origin main` rejects with a non-fast-forward error, run `git pull --rebase origin main` (or `git push -f origin main` to overwrite the starter template) and then push again.

*(Note: Hugging Face requires a **User Access Token with Write permissions** when pushing via HTTPS, and `git-lfs` installed for the `5.71 MB` `.pt` weights.)*

---

## 4. Play & Share

Once the Space builds (~1–2 minutes):
- Open `https://<your-username>-<space-name>.hf.space/` (or the full-page embed link `https://<your-username>-<space-name>.hf.space/?__theme=dark`) to play Solo vs. any of the 8 curated bots immediately.
- Click **`1v1 Friend`** in the top bar to generate and copy a `?room=<code>` link — send it to any friend to play live over WebSockets!
- On the Free ZeroGPU tier, the Space sleeps after inactivity and wakes up automatically when someone opens the link (the UI shows a live waking-up banner while connecting).
