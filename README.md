<div align="center">

<img src="assets/banner.png" alt="FlexiSR-Diff Hero Banner" width="100%" />

# FlexiSR-Diff: Flexible Diffusion for Multi-Modal Medical Image Fusion & Super-Resolution

*One unified diffusion model to jointly fuse and super-resolve 2- or 3-modal low-resolution medical scans (×2, ×4, ×8) — no cascaded SR branches, no retraining per modality count.*

[![Pattern Recognition 2026](https://img.shields.io/badge/Pattern%20Recognition%202026-10.1016%2Fj.patcog.2026.114291-0b5cab?style=flat-square&logo=elsevier&logoColor=white)](https://doi.org/10.1016/j.patcog.2026.114291)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch >=2.1.2](https://img.shields.io/badge/PyTorch-%E2%89%A52.1.2-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)

<p>
  <a href="#highlights">Highlights</a> •
  <a href="#why-flexisr-diff">Why FlexiSR-Diff?</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#visual-results">Visual Results</a> •
  <a href="#repo-tour">Repo Tour</a> •
  <a href="#citation">Citation</a> •
  <a href="#related-works">Related Works</a>
</p>

</div>

> **TL;DR** — Clinical imaging routinely produces low-resolution scans with variable modality availability (e.g., 2-modal CT–MRI or 3-modal T1–T2–PET), forcing conventional pipelines into slow, fixed-input `SR → Fusion` cascades. **FlexiSR-Diff** recasts joint fusion and super-resolution as posterior diffusion sampling: a context-mixing dynamic denoiser (**ContMixNet**) supplies clean anatomical priors while a trainable **Learnable Correction & Reconstruction (LCR)** module replaces analytic EM updates inside the reverse loop, handling 2- and 3-modal inputs through a single shared network. Pretrained weights ship directly in `weights/` so you can run `×2`, `×4`, and `×8` inference right after cloning.

---

<a id="highlights"></a>
## 🔥 News & Highlights

- **`[2026.06]`** Accepted and published in ***Pattern Recognition***, Vol. 180 (2026), Article 114291 ([DOI](https://doi.org/10.1016/j.patcog.2026.114291)).
- **`[2026]`** Official PyTorch implementation and ready-to-run checkpoints (`weights/prior_final.pt`, `weights/lcr_final.pt`) released.

**Why try FlexiSR-Diff?**

- **Single Model for 2-Modal & 3-Modal Inputs:** Unifies variable modality combinations (e.g., CT–MRI, MRI–PET/SPECT, SPECT–T1–T2, PET–T1–T2) via a zero-filled missing-modality slot seen during training—zero architectural branching and constant compute when scaling from 2 to 3 modalities.
- **Joint Fusion & Super-Resolution (`×2`, `×4`, `×8`):** Exploits cross-modal complementary cues *during* spatial reconstruction instead of upsampling each modality independently and compounding artifacts across stages.
- **Context-Mixing Dynamic Diffusion Prior (`ContMixNet`):** Uses neighborhood-attention dynamic convolutions with parallel small and large receptive fields, capturing long-range anatomical context with strong inductive bias and lower cost than Transformer denoisers.
- **Decoupled Training, Zero-Friction Inference:** The diffusion prior and LCR module are trained independently via one-step flexible EM supervision and connected cleanly in the reverse sampling loop.

---

<a id="why-flexisr-diff"></a>
## 💡 Why FlexiSR-Diff?

Most multimodal medical image fusion models assume two things that rarely hold simultaneously in clinical workflows: high-resolution inputs and a fixed number of modalities. When given low-resolution scans, standard solutions bolt a separate super-resolution model onto every modality first (`SR → Fusion`). That throws away cross-modal structural cues during upsampling, multiplies SR overhead with each added modality, and passes reconstruction errors downstream.

Recent diffusion + EM frameworks (such as DDFM and [FlexiD-Fuse](https://github.com/XylonXu01/FlexiD-Fuse)) relax fixed-modality constraints by alternating unconditional denoising with analytic likelihood updates. However, hand-crafted EM steps minimize pixel-level residuals and lack data-driven structural priors—they cannot reliably bridge severe `×4` or `×8` resolution gaps on their own.

**FlexiSR-Diff** closes both gaps inside a single 100-step reverse diffusion loop:

1. **ContMixNet (Unconditional Structural Prior):** Learns the distribution of clean medical images using context-mixing dynamic kernels and Squeeze-and-Excitation reweighting, steering every reverse step toward sharp, anatomically coherent structures.
2. **LCR Module (Learnable Likelihood Correction & Reconstruction):** Replaces the iterative analytic E-step/M-step with a trainable encoder–decoder correction network supervised by one-step flexible EM targets, jointly enforcing cross-modal fidelity and high-resolution detail recovery.
3. **Flexible Input Unification:** Three-modal inputs are stacked directly as `[I₁, I₂, I₃]`; two-modal inputs pad the absent third slot with zeros `[I₁, I₂, 0]` during both training and inference so the zero channel is an in-distribution condition rather than an edge case.

<div align="center">
  <img src="assets/framework.png" alt="FlexiSR-Diff Framework Overview" width="82%" />
  <br />
  <sub>
    <b>Framework overview</b> (Fig. 2 in the paper).
    <b>(a) Inference:</b> two-modal or tri-modal low-resolution inputs are concatenated and iteratively refined through the diffusion loop with LCR posterior correction.
    <b>(b) LCR Training:</b> decoupled from the prior, LCR learns single-step correction and reconstruction from one-step flexible EM pseudo-labels.
  </sub>
</div>

---

<a id="quick-start"></a>
## ⚡ 3-Minute Quick Start

> **Pure fusion without super-resolution?** If you need flexible multi-modal medical image fusion at native input resolution (without super-resolution), please use our companion repository: [**FlexiD-Fuse**](https://github.com/XylonXu01/FlexiD-Fuse).

### 1. Environment Setup

Clone the repository and install dependencies (Python 3.10, PyTorch `>=2.1.2`):

```bash
git clone https://github.com/XylonXu01/FlexiSR-Diff.git
cd FlexiSR-Diff
pip install -r requirements.txt
```

> **Note:** Pretrained checkpoints (`weights/prior_final.pt`, `weights/lcr_final.pt`) and ready-to-run sample slices (`examples/`) are already included in the repository. Installing [`natten`](https://github.com/SHI-Labs/NATTEN) is optional—`flexisr/contmix.py` automatically uses `natten` when available and falls back to pure PyTorch otherwise.

### 2. Instant Inference (Single Case)

The [examples](examples/) include four cases at three scales, yielding 12 inference inputs and 40 PNG files including the high-resolution (HR) source images.

| Cases | ×2 | ×4 | ×8 | HR |
|---|---|---|---|---|
| Two modalities (CT–MRI, PET–MRI) | [×2](examples/2-Modal/x2/) | [×4](examples/2-Modal/x4/) | [×8](examples/2-Modal/x8/) | [HR](examples/HR/2-Modal/) |
| Three modalities (T1–T2–PET, T2–Gad–SPECT) | [×2](examples/3-Modal/x2/) | [×4](examples/3-Modal/x4/) | [×8](examples/3-Modal/x8/) | [HR](examples/HR/3-Modal/) |

Pass 2 or 3 spatially aligned input images in `mod1 mod2 [mod3]` order. For functional modalities (PET/SPECT), place the colored functional image in the **2nd slot (`mod2`)** and add `--color` to restore chroma onto the fused luminance. You can copy-paste and run any of these directly on the bundled `examples/`:

```bash
# Two-modal grayscale (CT–MRI at ×4)
python -m flexisr.infer \
  examples/2-Modal/x4/mod1/CT-MRI-32012.png \
  examples/2-Modal/x4/mod2/CT-MRI-32012.png \
  --scale 4 --provided --out runs/ct_mri_x4.png

# Two-modal with functional color (PET–MRI at ×4)
python -m flexisr.infer \
  examples/2-Modal/x4/mod1/PET-MRI-30080.png \
  examples/2-Modal/x4/mod2/PET-MRI-30080.png \
  --scale 4 --provided --color --out runs/pet_mri_x4.png

# Tri-modal with functional color (T1–T2–PET at ×4)
python -m flexisr.infer \
  examples/3-Modal/x4/mod1/16-T1-T2-PET.png \
  examples/3-Modal/x4/mod2/16-T1-T2-PET.png \
  examples/3-Modal/x4/mod3/16-T1-T2-PET.png \
  --scale 4 --provided --color --out runs/trimodal_x4.png
```

Key CLI flags in [`flexisr/infer.py`](flexisr/infer.py):
- `--scale {2,4,8}` — Target super-resolution factor (required).
- `--provided` — Use when inputs are pre-upsampled `256×256` benchmark LR images (as in `examples/`); omit `--provided` if passing raw downscaled LR images.
- `--steps 100` — Reverse diffusion steps in `[2, 100]` (default: `100`).
- `--run weights` — Checkpoint directory containing `prior_final.pt` and `lcr_final.pt` (default: `weights`).

### 3. Multi-GPU Batch Inference

For benchmark evaluation across `2-Modal` and `3-Modal` splits at `×2`, `×4`, and `×8`, use the restartable parallel runner [`batch_infer.py`](batch_infer.py):

```bash
# Run immediately on the bundled examples/ (GPU 0)
python batch_infer.py --data examples --output outputs/examples_pred --gpus 0

# Full multi-GPU batch inference on a complete dataset (skips completed images on restart)
python batch_infer.py --data Dataset --output outputs/pred --gpus 0 1 --workers-per-gpu 2
```

<details>
<summary><b>📂 Dataset Preparation &amp; Expected Directory Structure</b></summary>

Experiments in the paper use registered multimodal slices from the [Harvard Whole Brain Atlas](http://www.med.harvard.edu/AANLIB/home.html) (two-modal MRI/CT, MRI/PET, MRI/SPECT; tri-modal MR-T2/MR-Gad/PET, CT/MR-T2/SPECT, MR-T1/MR-T2/PET, MR-T2/MR-Gad/SPECT, MR-T1/MR-T2/SPECT).

Arrange your full dataset under `Dataset/` (or pass a custom path to `train.sh` / `batch_infer.py`) with identical `.png` filenames across modalities in each group:

```text
Dataset/
├── HR/
│   ├── 2-Modal/
│   │   ├── mod1/*.png        # Modality 1 (structural, e.g., MRI)
│   │   └── mod2/*.png        # Modality 2 (functional / structural, e.g., PET / SPECT / CT)
│   └── 3-Modal/
│       ├── mod1/*.png        # Modality 1 (e.g., T2 MRI)
│       ├── mod2/*.png        # Modality 2 (functional chroma source when --color)
│       └── mod3/*.png        # Modality 3 (e.g., T1 / Gad / CT)
├── 2-Modal/
│   ├── x2/{mod1,mod2}/*.png
│   ├── x4/{mod1,mod2}/*.png
│   └── x8/{mod1,mod2}/*.png
└── 3-Modal/
    ├── x2/{mod1,mod2,mod3}/*.png
    ├── x4/{mod1,mod2,mod3}/*.png
    └── x8/{mod1,mod2,mod3}/*.png
```

> **Tip:** `batch_infer.py` reads `2-Modal/x{2,4,8}` and `3-Modal/x{2,4,8}` directly, automatically saving `CT-MRI-*` two-modal pairs in grayscale and preserving chroma from `mod2` for functional modalities.

</details>

<details>
<summary><b>🏋️ Training from Scratch (Decoupled Two-Stage Pipeline)</b></summary>

[`train.sh`](train.sh) orchestrates the full training recipe—Stage 1 (`prior`: ContMixNet) followed by Stage 2 (`lcr`: base + refinement):

```bash
# 1. Verify end-to-end training & inference immediately using bundled examples/ (1-epoch smoke test)
bash train.sh --smoke runs/smoke examples

# 2. Full training on a single GPU
bash train.sh runs/experiment Dataset

# 3. Full training with 2-GPU DDP refinement
SHARP_DDP=1 CUDA_VISIBLE_DEVICES=0,1 bash train.sh runs/experiment Dataset

# 4. Run refinement stage only from a completed base checkpoint
bash train.sh --refine-only runs/experiment Dataset
```

You can also invoke either stage directly via `python -m flexisr.train prior ...` or `python -m flexisr.train lcr ...` (run `python -m flexisr.train --help` for all split, model, and hyperparameter flags, including `--resume` to continue an interrupted run).

</details>

---

<a id="visual-results"></a>
## 🖼️ Visual Results

### Two-Modal Fusion & Super-Resolution (`×2`, `×4`, `×8`)

Across SPECT–MRI (`×2`), PET–MRI (`×4`), and CT–MRI (`×8`), **FlexiSR-Diff** preserves sharper anatomical edges and cleaner functional color distributions than two-stage `Fusion + SR3` pipelines—holding crisp structural integrity even under extreme `×8` magnification.

<div align="center">
  <img src="assets/results_2modal.png" alt="Two-modal fusion and super-resolution visual comparison at x2, x4, and x8" width="100%" />
  <br />
  <sub>
    Two-modal fusion &amp; super-resolution on the Harvard dataset at <b>×2</b> (SPECT–MRI), <b>×4</b> (PET–MRI), and <b>×8</b> (CT–MRI).
  </sub>
</div>

### Tri-Modal Fusion & Super-Resolution (`×4` & `×8`)

Using the **same unified model** without dedicated tri-modal branches, **FlexiSR-Diff** integrates complementary anatomical and metabolic cues across SPECT–T1–T2 (`×4`) and PET–T1–T2 (`×8`) with fewer noise artifacts and less blurring than both sequential baselines and dedicated tri-modal methods.

<div align="center">
  <img src="assets/results_3modal.png" alt="Tri-modal fusion and super-resolution visual comparison at x4 and x8" width="100%" />
  <br />
  <sub>
    Selected tri-modal fusion &amp; super-resolution comparisons on the Harvard dataset at <b>×4</b> (SPECT–T1–T2) and <b>×8</b> (PET–T1–T2).
  </sub>
</div>

---

<a id="repo-tour"></a>
## 🧭 Repo Tour

```text
FlexiSR-Diff/
├── assets/                   # Hero banner and paper visual assets
├── examples/                 # Bundled 2-modal & 3-modal sample slices (ready to run)
├── weights/                  # Released paired checkpoints (prior_final.pt, lcr_final.pt)
├── flexisr/
│   ├── model.py              # ContMixNet prior, LCR network, and 100-step reverse Schedule
│   ├── contmix.py            # Context-mixing dynamic convolution block (PyTorch + optional NATTEN)
│   ├── detail.py             # Scale/time conditioning, skip attention, and Haar detail modules
│   ├── ops.py                # Sinusoidal timestep embeddings & Fourier residual solver
│   ├── data.py               # Paired Harvard loader, 2/3-modal zero padding, EM target generator
│   ├── objective.py          # Multi-scale structural, edge, frequency, and perceptual losses
│   ├── strategy.py           # EMA tracking, difficulty-weighted sampling, reverse trajectory replay
│   ├── metrics.py            # Differentiable 7×7 SSIM evaluation helper
│   ├── train.py              # Decoupled stage-wise training CLI (prior | lcr, single-GPU & DDP)
│   └── infer.py              # Single-case inference CLI and YCrCb chroma restoration
├── batch_infer.py            # Parallel, restartable multi-GPU batch inference runner
├── train.sh                  # End-to-end training & smoke-test shell driver
├── requirements.txt          # Minimal Python dependencies
└── THIRD_PARTY_NOTICES.md    # Attribution and third-party license notices
```

- **Want to customize the denoiser or LCR backbone?** Start in [`flexisr/model.py`](flexisr/model.py) and [`flexisr/contmix.py`](flexisr/contmix.py).
- **Want to adjust the loss terms or EM target construction?** Check [`flexisr/objective.py`](flexisr/objective.py), [`flexisr/data.py`](flexisr/data.py), and [`flexisr/ops.py`](flexisr/ops.py).
- **Want to change sampling steps or color post-processing?** See `Schedule.sample` in [`flexisr/model.py`](flexisr/model.py) and `colorize` in [`flexisr/infer.py`](flexisr/infer.py).

---

<a id="citation"></a>
## 📖 Citation

If you find **FlexiSR-Diff** helpful in your research, please cite our *Pattern Recognition* paper:

```bibtex
@article{xu2026flexisrdiff,
  title   = {FlexiSR-Diff: Flexible diffusion for multi-modal medical image fusion \& super-resolution},
  author  = {Xu, Yushen and Li, Xiaosong and Wang, Gao and Liu, Yang and Ye, Tao and Wang, Yuchun and Li, Huafeng},
  journal = {Pattern Recognition},
  volume  = {180},
  pages   = {114291},
  year    = {2026},
  issn    = {0031-3203},
  doi     = {10.1016/j.patcog.2026.114291}
}
```

## 🙏 Acknowledgments

This codebase adapts components from [OverLoCK](https://github.com/LMMMEng/OverLoCK) (Apache-2.0), OpenAI [guided-diffusion](https://github.com/openai/guided-diffusion) (MIT), and builds on the diffusion–EM formulation of [DDFM](https://github.com/Zhaozixiang1228/MMIF-DDFM). Full attributions and license texts are provided in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). We also thank the maintainers of the [Harvard Whole Brain Atlas](http://www.med.harvard.edu/AANLIB/home.html).

---

<a id="related-works"></a>
## 🔗 Related Works by Our Team

Explore our team's related open-source works on **flexible-input** and **tri-modal medical image fusion**:

- **FlexiD-Fuse** (*Expert Systems with Applications*, 2026) — Flexible-input multi-modal medical image fusion without super-resolution.
  [[Code](https://github.com/XylonXu01/FlexiD-Fuse)] [[Paper](https://www.sciencedirect.com/science/article/pii/S0957417425025126)] [[arXiv](https://arxiv.org/abs/2509.09456)]
  <details>
  <summary>BibTeX</summary>

  ```bibtex
  @article{XU2026128895,
    title   = {FlexiD-Fuse: Flexible number of inputs multi-modal medical image fusion based on diffusion model},
    author  = {Xu, Yushen and Li, Xiaosong and Wang, Yuchun and Cheng, Xiaoqi and Li, Huafeng and Tan, Haishu},
    journal = {Expert Systems with Applications},
    volume  = {296},
    pages   = {128895},
    year    = {2026},
    issn    = {0957-4174},
    doi     = {10.1016/j.eswa.2025.128895}
  }
  ```

  </details>

- **TFS-Diff** (*MICCAI*, 2024) — Preliminary conference version: simultaneous tri-modal medical image fusion and super-resolution using a conditional diffusion model.
  [[Code](https://github.com/XylonXu01/TFS-Diff)] [[arXiv](https://arxiv.org/abs/2404.17357)]
  <details>
  <summary>BibTeX</summary>

  ```bibtex
  @inproceedings{xu2024simultaneous,
    title        = {Simultaneous Tri-Modal Medical Image Fusion and Super-Resolution using Conditional Diffusion Model},
    author       = {Xu, Yushen and Li, Xiaosong and Jie, Yuchan and Tan, Haishu},
    booktitle    = {International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
    pages        = {635--645},
    year         = {2024},
    organization = {Springer}
  }
  ```

  </details>

- **PRRGAN** (*IEEE JBHI*, 2024) — Generative adversarial network for tri-modal medical image fusion using primitive relationship reasoning.
  [[Code](https://github.com/JasonWong30/PRRGAN)]
  <details>
  <summary>BibTeX</summary>

  ```bibtex
  @article{huang2024generative,
    title     = {Generative Adversarial Network for Trimodal Medical Image Fusion using Primitive Relationship Reasoning},
    author    = {Huang, Jingxue and Li, Xiaosong and Tan, Haishu and Cheng, Xiaoqi},
    journal   = {IEEE Journal of Biomedical and Health Informatics},
    year      = {2024},
    publisher = {IEEE}
  }
  ```

  </details>

- **BitonicX** (*IEEE TIM*, 2023) — Tri-modal medical image fusion and denoising based on bitonicX filtering.
  [[Code](https://github.com/JEI981214/Tri-modal-bitonicX-based)]
  <details>
  <summary>BibTeX</summary>

  ```bibtex
  @article{jie2023tri,
    title     = {Tri-Modal Medical Image Fusion and Denoising Based on BitonicX Filtering},
    author    = {Jie, Yuchan and Li, Xiaosong and Zhou, Fuqiang and Ye, Tao},
    journal   = {IEEE Transactions on Instrumentation and Measurement},
    volume    = {72},
    pages     = {1--15},
    year      = {2023},
    publisher = {IEEE}
  }
  ```

  </details>

- **CTSR** (*Measurement*, 2022) — Tri-modal medical image fusion based on adaptive energy choosing scheme and sparse representation.
  [[Code](https://github.com/JEI981214/Tri-modal-image-fusion)]
  <details>
  <summary>BibTeX</summary>

  ```bibtex
  @article{jie2022tri,
    title     = {Tri-modal medical image fusion based on adaptive energy choosing scheme and sparse representation},
    author    = {Jie, Yuchan and Zhou, Fuqiang and Tan, Haishu and Wang, Gao and Cheng, Xiaoqi and Li, Xiaosong},
    journal   = {Measurement},
    volume    = {204},
    pages     = {112038},
    year      = {2022},
    publisher = {Elsevier}
  }
  ```

  </details>
