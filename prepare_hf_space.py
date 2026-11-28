"""
Packages a clean, minimal folder (`hf_space_dist/`) ready to push directly
to a Hugging Face Space (`Gradio` SDK -> Blank template -> ZeroGPU Free tier,
or CPU Basic on PRO).

Usage:
  .venv/bin/python prepare_hf_space.py --out-dir hf_space_dist
"""

from __future__ import annotations

import argparse
import os
import shutil
from typing import Tuple

RUNTIME_FILES: Tuple[str, ...] = (
    "app.py",
    "web_server.py",
    "visualizer.py",
    "online_bots.py",
    "elo_system.py",
    "traversal_env.py",
    "encoder.py",
    "model.py",
    "mcts.py",
    "train.py",
)

SPACE_README = """---
title: Traversal AlphaZero
emoji: ⛰️
colorFrom: gray
colorTo: blue
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

# Traversal — 3D Strategy Board Game & AlphaZero AI

Interactive continuous-3D Traversal board featuring:
- **Solo vs. Curated Bots:** 8 difficulty tiers from Heuristic Blitz (~1241 Elo) up to AlphaZero v8 Master (~1903 Elo).
- **1v1 Friend Matches:** Create a private room and share the `?room=<code>` invite link for real-time play with a friend, plus post-game MCTS analysis.
- **ZeroGPU Diagnostics:** Optional `@spaces.GPU` opening analysis wired into Gradio while live gameplay runs on CPU so daily ZeroGPU quota is preserved.
"""

GITATTRIBUTES_LFS = """*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
"""


def build_hf_space_bundle(
    src_root: str,
    out_dir: str,
    models_dir: str = "deploy_models",
) -> str:
    abs_src = os.path.abspath(src_root)
    abs_out = os.path.abspath(out_dir)

    if os.path.exists(abs_out):
        for entry in os.listdir(abs_out):
            if entry == ".git":
                continue
            entry_path = os.path.join(abs_out, entry)
            if os.path.isdir(entry_path) and not os.path.islink(entry_path):
                shutil.rmtree(entry_path)
            else:
                os.unlink(entry_path)
    os.makedirs(abs_out, exist_ok=True)

    for rel in RUNTIME_FILES:
        src_path = os.path.join(abs_src, rel)
        if not os.path.isfile(src_path):
            raise FileNotFoundError(f"Missing required runtime file: {src_path}")
        shutil.copy2(src_path, os.path.join(abs_out, rel))

    req_src = os.path.join(abs_src, "requirements-space.txt")
    if not os.path.isfile(req_src):
        raise FileNotFoundError(f"Missing {req_src}")
    shutil.copy2(req_src, os.path.join(abs_out, "requirements.txt"))

    static_src = os.path.join(abs_src, "static")
    if not os.path.isdir(static_src):
        raise FileNotFoundError(f"Missing static directory: {static_src}")
    shutil.copytree(static_src, os.path.join(abs_out, "static"))

    models_src = os.path.join(abs_src, models_dir)
    if not os.path.isdir(models_src):
        raise FileNotFoundError(
            f"Missing {models_src}. Run `python prepare_online_bots.py --export` first."
        )
    shutil.copytree(models_src, os.path.join(abs_out, "deploy_models"))

    with open(os.path.join(abs_out, "README.md"), "w", encoding="utf-8") as f:
        f.write(SPACE_README)

    with open(os.path.join(abs_out, ".gitattributes"), "w", encoding="utf-8") as f:
        f.write(GITATTRIBUTES_LFS)

    total_bytes = 0
    for root, dirs, files in os.walk(abs_out):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in files:
            total_bytes += os.path.getsize(os.path.join(root, fn))

    print(f"[HF Space Bundle] Built cleanly at {abs_out} ({total_bytes / 1e6:.2f} MB total)")
    return abs_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Traversal Online for Hugging Face Spaces")
    parser.add_argument("--src-root", type=str, default=".", help="Repository root")
    parser.add_argument("--out-dir", type=str, default="hf_space_dist", help="Output bundle directory")
    parser.add_argument("--models-dir", type=str, default="deploy_models", help="Exported models folder")
    args = parser.parse_args()

    build_hf_space_bundle(args.src_root, args.out_dir, models_dir=args.models_dir)


if __name__ == "__main__":
    main()
