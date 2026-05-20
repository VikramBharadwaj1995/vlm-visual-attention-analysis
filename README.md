# VLM Visual Attention Analysis

A hands-on notebook probing **how Vision-Language Models (VLMs) internally "read" text in images**, built up from NumPy fundamentals to a full LLaVA inference and attention visualization pipeline.

---

## What's Inside

| Section | Description |
|---------|-------------|
| **1 — Foundations from Scratch** | Linear regression + XOR neural net using only NumPy to ground gradient-descent intuition before any framework |
| **2 — Text → Noisy Image Pipeline** | Renders a paragraph as an image; applies rotation, shear, perspective warp, blur, and Gaussian noise to simulate a bad scan or mobile photo |
| **3 — ViT Attention Probing** | `vit_base_patch16_224` (ImageNet) on clean/noisy text images — per-head attention maps, attention rollout (CLS→patches), and PCA of patch encoder outputs |
| **4 — LLaVA Trained-Projector Analysis** | Full `llava-interleave-qwen-0.5b-hf` pipeline with generated answer-token attention projected back onto the visual patch grid |

---

## Key Findings

### ImageNet ViT has no concept of text
The pretrained ViT-B/16 attends to edges and corners rather than character regions. Its CLS-token rollout scatters energy around the image border — a useful baseline showing that **task-relevant attention requires task-relevant training**.

![ViT Visualization](assets/vit_visualization.png)

### LLaVA's mid-layers do the actual "reading"
After asking the model to *"Output verbatim the text present in the image"*, we run a teacher-forced forward pass on `prompt + generated answer` and slice the **generated answer-token rows** against the **visual patch columns**.

- **Early layers (layer 1)**: sparse vertical stripes — positional cues dominate.
- **Mid layers (~layer 13)**: a diagonal band forms, loosely tracking text lines left-to-right / top-to-bottom in sync with the generated tokens. This is where the OCR-like reading happens.
- **Late layers (layer 24)**: diffuse global attention — final layers do routing, not lookup.

![LLaVA Visualization](assets/vlm_trained_projector_visualization.png)

### Projector norms reveal semantic grounding
The trained MLP projector amplifies patches that carry text information; the norm heatmap shows brighter activations over text regions compared to background, confirming the projector has learned to emphasise OCR-relevant content.

---

## Method — Answer-Token Attention

Most VLM attention analyses look at *prompt-token attention*, which is often weak and visually dark. This notebook uses a cleaner signal:

1. **Generate** the model's greedy response (`model.generate`).
2. **Re-run** teacher-forced on the full `prompt + generated_answer` sequence with `output_attentions=True` and `attn_implementation="eager"` (required — SDPA does not return attention tensors).
3. **Slice** rows `answer_start:answer_end` × columns `vis_start:vis_end` from each layer's mean-head attention matrix.
4. **Reshape** the flat 729-index visual dimension back to the 27 × 27 SigLIP patch grid.
5. **Enhance** for display with `sqrt(normalize(x))` to lift the numerically small attention values.

---

## Model Architecture

```
llava-hf/llava-interleave-qwen-0.5b-hf  (~1 B params)
├── Vision tower    SigLipVisionModel  (patch-only, 729 patches = 27×27 @ 384×384)
├── Projector       Trained 2-layer MLP  SigLIP-dim → 896 (Qwen2 hidden)
└── LLM             Qwen2-0.5B  (24 layers, 896-d hidden, 14 attention heads)
```

**Important quirks handled in the code**:
- SigLIP has **no CLS token** → rollout uses mean-over-tokens instead of the CLS row.
- The processor **expands** the `<image>` placeholder into 729 consecutive token IDs inside `input_ids` — slicing must detect `img_tok_start`/`img_tok_end` dynamically.
- `CLIPProcessor` (older API) breaks on `tokenizers >= 0.22` → replaced with `CLIPImageProcessor`.

---

## Environment

```
Python 3.11
torch 2.6.0+cu124
transformers 5.3.0
tokenizers 0.22.2
timm >= 0.9
scikit-learn
matplotlib
pillow
accelerate
```

Tested on **NVIDIA RTX 3070 (8 GB VRAM)**, CUDA 12.1.

---

## Quick Start

```bash
git clone https://github.com/vikrambharadwaj/vlm-visual-attention-analysis
cd vlm-visual-attention-analysis
pip install -r requirements.txt
jupyter notebook vlm_visual_attention_analysis.ipynb
```

Run the cells top-to-bottom. Sections 3 and 4 each save a PNG to the project root.

---

## Repository Structure

```
vlm-visual-attention-analysis/
├── vlm_visual_attention_analysis.ipynb   # main notebook
├── requirements.txt
├── assets/
│   ├── vit_visualization.png             # ViT attention output
│   └── vlm_trained_projector_visualization.png  # LLaVA attention output
└── README.md
```
