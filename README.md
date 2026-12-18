# VVC-RL (`WM-MPC-CS`): Standard-Compliant VVC Optimization for Machine Vision via Cold-Start World Model MPC

[![CPU Contracts & Native Mechanics](https://github.com/youngan2810/VVC_RL/actions/workflows/contracts.yml/badge.svg)](https://github.com/youngan2810/VVC_RL/actions/workflows/contracts.yml)

**Detector-free, standard-compliant VVC (`VVenC`) control for object detection (`YOLOv5n`) under extreme low-bitrate streaming (`50–200 kbps`) using Cold-Start Model-Based Reinforcement Learning (`WM-MPC-CS`).**

> **Headline Result (BDD100K Held-out Test-30, 150 clip-rate pairs, Anchor = `VVenC QPA-ON`):**  
> Trained strictly **from scratch (`0.00%` Cold-Start, no Warm-Start `F12`)** in just **`5` updates (`320` GOPs — `4×` fewer samples than PPO-CS)**, **`WM-MPC-CS`** achieves **`-25.42%` BD-Rate (`AP50:95`)**, **`+0.834 pp` BD-AP₅₀:₉₅**, **`-22.64%` BD-Rate (`AP50`)**, and **`-24.18%` BD-Rate (`F1@0.25`)**, while encoding **`-5.3%` faster** than standard `VVenC (QPA-ON)` with **`0.95 ms/frame`** MPC planning overhead and **`100%` bit-exact `vvdecapp` decoding parity**.
>
> **Zero-Shot Cross-Dataset Result (BDD100K → KITTI Tracking, 13 sequences, 0% KITTI training):**  
> Without any retraining or fine-tuning, the exact same frozen `WM-MPC-CS` checkpoint generalizes across regions and cameras to achieve **`-32.18%` BD-Rate (`AP50:95`)**, **`+3.985 pp` BD-AP₅₀:₉₅**, **`65/65` Strict Cap**, and **`-10.5%` faster encoding** — outperforming **all 6/6 competitors with statistical significance** (`p = 0.00024` vs `QPA-ON` with `13/13` sequence wins, `p = 0.00122` vs `PPO-CS`, `p = 0.00171` vs `SAC-CS`, and **`p = 0.01343`** vs `Saliency ROI-QP` with `-12.55%` direct BD-Rate savings).
>
> **Static-Camera Boundary Stress Test (BDD100K → UA-DETRAC, 15 sequences, 0% fine-tuning):**  
> On overhead stationary traffic surveillance (where VVC Skip/Merge naturally zeros static background bits), `WM-MPC-CS` exhibits **zero negative transfer** (unlike `QPA-OFF +3.23%` and `SAC-CS +1.07%`), leads in **`BD-R50` (`-8.84%`)**, **`BD-AP50:95` (`+0.316 pp`)**, **`75/75` Strict Cap**, and runs fastest (`-5.6%` vs `PPO-CS +3.4%`), yielding a **3-Domain Mean of `-20.57%` BD-R₅₀:₉₅ (`-22.39%` BD-R₅₀) at `-7.1%` faster encoding**.

---

## 1. Key Contributions & Architecture

1. **Detector-Free Semantic Importance Estimator (`ImportanceNetV2QG64`):**
   - Lightweight QG64-level (`5×8 = 40` quantization groups per `480×320` frame) spatial saliency predictor (`sha256: cc20a8c8...`, `~13 ms/frame` on CPU), eliminating any object detector from the encoding loop at inference time.
2. **Cold-Start World Model MPC (`WM-MPC-CS`) with Decoupled RD-Lagrangian:**
   - **Joint 3-Axis Per-GOP VVenC Control (`2,160` joint actions):**
     - **QP Offset (`60` combinations):** `(roi_lo ∈ {-4,-2,0,+2,+4}, bg_lo ∈ {-2,0,+2,+4,+6}, bg_hi ∈ {0,+4,+6})`
     - **CU Partition Control (`4` combinations):** selective deep QT/MT depth activation `(p_roi_lo, p_bg_hi)`
     - **Selective In-Loop Filter (`9` combinations):** per-tier `ALF` / `SAO` bypass `(default, alf_off, alf_sao_off)`
   - **Probabilistic Ensemble World Model:** 3-member heteroscedastic **Beta-NLL** dynamics ensemble predicting decoupled distortion (`ΔAP`) and rate usage (`ΔU%`) independently, avoiding the proxy-reward exploitation (*Goodhart's Law*) seen in model-free off-policy RL (`SAC-CS`).
   - **Calibrated LCB-MPC Lookahead:** Selectively evaluates joint actions once per 32-frame GOP (`0.95 ms/frame` amortized).

```text
Raw YUV Frame ──▶ ImportanceNetV2QG64 (5×8 QG Map, Detector-Free) + Encoder State
                         │
                         ▼ (Once per 32-frame GOP)
              WM-MPC-CS Ensemble (Beta-NLL + Decoupled RD-Lagrangian)
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
   QG64 ΔQP         Partition Depth   In-Loop Filter
  (ROI/BG Tiers)    (ROI/BG QT/MT)    (ALF / SAO Tiers)
        │                │                │
        └────────────────┼────────────────┘
                         ▼
       Instrumented VVenC (--preset medium, 10-bit GOP32)
                         │
                         ▼ (Standard Annex-B Bitstream)
       vvdecapp (Independent Parity) ──▶ YOLOv5n-v7-FP32 (COCO AP50:95 / AP50)
```

---

## 2. Official Held-out Test-30 Benchmark Results

All results below are evaluated strictly on the **locked BDD100K Held-out Test-30 split (`30` unseen videos × `5` target rates `50, 80, 120, 160, 200 kbps` = `150` pairs)** under identical settings (`480×320 @ 30 fps`, `256` frames, `VVenC --preset medium`, 10-bit GOP32, `pycocotools==2.0.11`, strict bitrate cap `bits <= 1.02 * min(budget, qpa_bits)`). **Common Anchor across all 3 tables = `VVenC (QPA-ON)` (`0.00%`).**

### Table 1: Comparison Against Literature VCM Baselines

| Method | Reference / Mechanism | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-AP₅₀ ↑ | BD-RF1@0.25 ↓ | Strict Cap /150 ↑ | ΔPSNR (dB) | ΔT_enc ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | Standard VVenC *[Wieckowski ICIP'21]* | `0.00%` | `+0.000 pp` | `0.00%` | `+0.000 pp` | `0.00%` | `137/150` | `+0.000` | `0.0%` |
| **VVenC (QPA-OFF)** | Disable perceptual QPA *[Kim JVET-AC0079'23]* | `-7.90%` | `+0.266 pp` | `-7.42%` | `+0.622 pp` | `-6.65%` | `141/150` | `+0.363` | `-1.3%` |
| **VVenC + No-ILF** | Disable global `ALF=0, SAO=0` *[Fischer ICIP'20]* | `-7.08%` | `+0.239 pp` | `-7.53%` | `+0.631 pp` | `-5.03%` | `139/150` | `-0.040` | **`-8.3%`** |
| **VVenC + Saliency ROI-QP** | Static saliency QP (`-2/+4`) *[Choi ICASSP'18 / Fischer ICASSP'21]* | `-22.87%` | `+0.753 pp` | `-21.84%` | `+1.802 pp` | `-20.76%` | `138/150` | `-0.172` | `-1.2%` |
| **VVenC + WM-MPC-CS (Ours)** | Cold-Start 3-Act World Model MPC (`Upd 5`) | **`-25.42%`** | **`+0.834 pp`** | **`-22.64%`** | **`+1.894 pp`** | **`-24.18%`** | **`143/150`** | `-0.323` | `-5.3%` |

- Statistically significant `ΔAP50:95` gains across 30 videos (two-sided Wilcoxon signed-rank): vs `QPA-ON` (`24/30` wins, `p = 0.00046`), vs `QPA-OFF` (`19/30` wins, `-18.07%` direct BD-Rate, `p = 0.0066`), vs `No-ILF` (`19/30` wins, `-19.18%` direct BD-Rate, `p = 0.0164`).
- Even against `Saliency ROI-QP` (which uses our own `ImportanceNetV2QG64`), `WM-MPC-CS` saves an additional **`-2.95%` BD-R₅₀:₉₅** and **`-4.68%` BD-RF1** (strongest at `50 kbps`: `12.29%` vs `11.89%` AP₅₀:₉₅) while encoding **`~4.1%` faster**.

---

### Table 2: Action-Space Ablation (`QP` → `QP + Partition` → `QP + Partition + In-Loop Filter`)

| Step / Variant (`WM-MPC-CS`) | Joint Actions | Best Iter (Val-4) | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-AP₅₀ ↑ | BD-RF1@0.25 ↓ | Strict Cap /150 ↑ | ΔPSNR (dB) | ΔT_enc ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | `—` | `—` | `0.00%` | `+0.000 pp` | `0.00%` | `+0.000 pp` | `0.00%` | `137/150` | `+0.000` | `0.0%` |
| **Step 1: `QP`** | `60` | `15` | `-22.80%` | `+0.737 pp` | **`-23.71%`** | **`+1.895 pp`** | **`-27.05%`** | **`145/150`** | `-0.247` | `-1.1%` |
| **Step 2: `QP + Partition`** | `240` | `5` | `-18.40%` | `+0.650 pp` | `-17.33%` | `+1.533 pp` | `-20.30%` | `144/150` | `-0.235` | `+0.8%` |
| **Step 3: `QP + Partition + ILF` (Ours)** | `2,160` | **`5`** | **`-25.42%`** | **`+0.834 pp`** | `-22.64%` | `+1.894 pp` | `-24.18%` | `143/150` | `-0.323` | **`-5.3%`** |

- **Codec Synergy (`Partition ↔ In-Loop Filter`):** Opening `Partition` alone (`Step 2`) activates deep ROI splitting (`97.4%`) which slows encoding (`+0.8%`) and spends signaling bits at low rates while default `ALF/SAO` smooths the recovered edges (`-18.40%`). Adding selective `In-Loop Filter` bypass (`Step 3`) preserves those sharp boundaries, jumping BD-R₅₀:₉₅ from `-18.40%` to **`-25.42%`** (`-6.44%` direct BD-Rate gain vs Step 2, `-3.65%` vs Step 1) while cutting encode time to **`-5.3%`** and converging **3× faster** than `QP`-only (`Upd 5` vs `Upd 15`).

---

### Table 3: Cold-Start RL Comparison (`PPO` vs `SAC` vs `WM-MPC-CS`, Full 3-Action Space)

*(Identical `16 train / 4 val` split, identical `0.00%` Cold-Start init, `20` updates = `1,280` GOP total budget)*

| RL Method | Family | Best Iter (GOPs Used) | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-AP₅₀ ↑ | BD-RF1@0.25 ↓ | Strict Cap /150 ↑ | ΔPSNR (dB) | ΔT_enc ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | Standard VVC | `—` | `0.00%` | `+0.000 pp` | `0.00%` | `+0.000 pp` | `0.00%` | `137/150` | `+0.000` | `0.0%` |
| **VVenC + PPO-CS** | Model-Free On-Policy | `20` (`1,280` GOPs) | `-19.21%` | `+0.604 pp` | `-20.09%` | `+1.565 pp` | `-19.60%` | `141/150` | `-0.125` | `+1.9%` |
| **VVenC + SAC-CS** | Model-Free Off-Policy | `15` (`960` GOPs) | `-14.57%` | `+0.496 pp` | `-13.52%` | `+1.153 pp` | `-20.18%` | **`147/150`** | `-0.550` | `-1.8%` |
| **VVenC + WM-MPC-CS (Ours)** | Model-Based World Model + MPC | **`5` (`320` GOPs)** | **`-25.42%`** | **`+0.834 pp`** | **`-22.64%`** | **`+1.894 pp`** | **`-24.18%`** | `143/150` | `-0.323` | **`-5.3%`** |

- **`4×` Sample Efficiency & Significant Generalization Gains:** `WM-MPC-CS` beats `PPO-CS` by **`-7.31%` direct BD-Rate** (`23/30` wins, Wilcoxon `p = 0.0050`) and beats `SAC-CS` by **`-12.50%` direct BD-Rate** (`24/30` wins, `p = 0.0076`), using `4×` fewer training GOPs than `PPO-CS`.
- **Why `SAC-CS` degrades on Test-30 (`-25.19%` Val-4 → `-14.57%` Test-30):** Off-policy entropy maximization overexploited the proxy `rate_save_coef = 0.08` shaping bonus (`bg_qp = +5.99/+5.90`, `ΔPSNR = -0.550 dB`), whereas `WM-MPC-CS` learns genuine ROI protection (`roi_qp = -3.13`) via decoupled RD-Lagrangian targets.

---

### Table 4: Zero-Shot Cross-Dataset Generalization (`BDD100K → KITTI Tracking`, 0% Fine-Tuning)

*(Evaluated strictly zero-shot across **`13` KITTI Tracking sequences** `>= 256` frames, `2,815` Car GT boxes, `65` pairs/method using aspect-preserving `16:9` crop → `480×320` BT.709 TV `yuv420p`)*

| Method | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-RF1@0.25 ↓ | Strict Cap /65 ↑ | ΔT_enc ↓ | Wilcoxon *p* (`WM` vs opp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | `0.00%` | `+0.000 pp` | `0.00%` | `0.00%` | `64/65` | `0.0%` | `0.00024` (`13/13` wins) |
| **VVenC (QPA-OFF)** *(Kim'23)* | `-0.93%` | `+0.135 pp` | `+0.64%` | `+2.31%` | `63/65` | `-3.5%` | `0.00049` (`12/13` wins) |
| **VVenC + No-ILF** *(Fischer'20)* | `-6.77%` | `+0.794 pp` | `-8.68%` | `-4.23%` | **`65/65`** | `-9.0%` | `0.00342` (`10/13` wins) |
| **VVenC + PPO-CS** *(Zero-Shot)* | `-17.26%` | `+1.974 pp` | `-21.35%` | `-19.02%` | **`65/65`** | `+0.1%` | `0.00122` (`12/13` wins) |
| **VVenC + SAC-CS** *(Zero-Shot)* | `-18.89%` | `+2.394 pp` | `-19.72%` | `-18.19%` | **`65/65`** | `+4.6%` | `0.00171` (`12/13` wins) |
| **VVenC + Saliency ROI-QP** | `-22.85%` | `+2.651 pp` | `-25.67%` | `-22.61%` | `64/65` | `+2.2%` | `0.01343` (`10/13` wins) |
| **VVenC + WM-MPC-CS (Ours)** | **`-32.18%`** | **`+3.985 pp`** | **`-35.68%`** | **`-31.76%`** | **`65/65`** | **`-10.5%`** | **Reference** |

- **Why Model-Based Planning Outperforms Under Domain Shift:** Under KITTI's bit-starved daytime scenes (`27.23 dB` mean `QPA-ON` PSNR vs `35.63 dB` on BDD100K), model-free `PPO-CS` and `SAC-CS` remain locked into their BDD100K policies and fall behind static `Saliency ROI-QP`, whereas online `WM-MPC-CS` automatically tightens `bg_hi` (`+4.75 → +5.54`), cuts redundant ROI/BG partitioning (`62.8% → 39.0%`, `12.8% → 0.8%`), and increases high-rate `ALF+SAO` bypass (`46.6% → 71.0%`), saving **`-12.55%` direct BD-Rate over `Saliency ROI-QP` (`p = 0.0134`)** while running fastest overall (`-10.5%`).

---

### Table 5: Static-Camera Boundary Stress Test (`BDD100K → UA-DETRAC`) & 3-Domain Summary

*(15 `DETRAC-Test` overhead sequences across 4 weather conditions, `8,484` Car GT boxes, `75` pairs/method, `960×540 → 480×320` BT.709 TV, `0%` fine-tuning)*

| Dataset / Camera Domain | `QPA-OFF` | `No-ILF` | `Saliency ROI-QP` | `SAC-CS` | `PPO-CS` | **`WM-MPC-CS` (Ours)** | `WM` Cap | `WM` `ΔT_enc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BDD100K Test-30** *(US Dashcam — In-Domain)* | `-7.90%` | `-7.08%` | `-22.87%` | `-14.57%` | `-19.21%` | **`-25.42%`** *(BD-R₅₀ `-22.64%`)* | `143/150` | **`-5.3%`** |
| **KITTI Tracking** *(EU Autonomous — Zero-Shot)* | `-0.93%` | `-6.77%` | `-22.85%` | `-18.89%` | `-17.26%` | **`-32.18%`** *(BD-R₅₀ `-35.68%`)* | **`65/65`** | **`-10.5%`** |
| **UA-DETRAC** *(Asia Static Overhead — Stress Test)* | `+3.23%` | `-4.04%` | `-3.47%` | `+1.07%` | **`-4.15%`** | `-4.11%` *(BD-R₅₀ **`-8.84%`**)* | **`75/75`** | **`-5.6%`** |
| **3-Domain Mean (`BD-R₅₀:₉₅` / `BD-R₅₀`)** | `-1.87%` | `-5.96%` | `-16.40%` | `-10.80%` | `-13.54%` | **`-20.57%` / `-22.39%`** | `283/290` | **`-7.1%`** |

For complete per-rate breakdowns (`50–200 kbps`), `Val-4` learning trajectories, 3-axis control telemetry, KITTI & UA-DETRAC cross-domain statistics, and per-frame latency decomposition, see [docs/RESULTS_REPORT.md](docs/RESULTS_REPORT.md).

---

## 3. Repository Structure

```text
VVC_RL/
├── vvcrl/                  # Core Python package (World Model MPC, PPO, SAC, VVenC IPC, COCO metrics)
├── native/                 # C++ integration patches & SHA-256 manifests for VVenC & VVdeC
├── vendor/vvenc/           # Pinned VVenC upstream tree (1a4f83bd) + native hooks
├── scripts/                # Build, Kaggle setup, verification, Test-30, KITTI & UA-DETRAC zero-shot, qualitative visuals
├── tests/                  # 22 unit & integration test suites (205 CPU contract & mechanics tests)
├── notebooks/              # 14 pinned Kaggle notebooks (5 Train20, 6 Test-30, 2 Zero-Shot, 1 Qualitative)
├── docs/RESULTS_REPORT.md  # Full Vietnamese report covering BDD100K, KITTI & UA-DETRAC
├── requirements.txt        # Pinned Python dependencies
└── upstream_tree.json      # Cryptographic verification tree for vendored VVenC blobs
```

---

## 4. Reproducibility & Kaggle Notebooks

BDD100K Held-out Test-30 experiments are pinned to functional source fingerprint `a21980084cd4a6c2449b806d1128702a33108af42bdc4aa2d1cc10a204db39c2` (from commit `9d39ad1` / `4f6cbf4`), and the Zero-Shot KITTI Tracking evaluation is pinned to commit `a2ead5a` (`654ee1d540f209638055e7df0080f96cfa683dc2c67fade2093317695e82a19a`).

| Track | Train20 Notebook | Held-out Test-30 / Zero-Shot Notebook | Best `best_validation.pt` SHA-256 (short) |
|---|---|---|---|
| **Paper VCM Baselines** *(Eval-Only)* | `—` | [PaperBaselines Test-30](notebooks/VVC_RL_D8_PaperBaselines_Heldout_Test30_Kaggle.ipynb) | `—` |
| **WM-MPC-CS (Full 3-Act)** | [WM-MPC-CS Train20](notebooks/VVC_RL_D8_WM_MPC_ColdStart_Train20_Kaggle.ipynb) | [WM-MPC-CS Test-30](notebooks/VVC_RL_D8_WM_MPC_ColdStart_Heldout_Test30_Kaggle.ipynb) | `d9144977` *(Upd 5)* |
| **WM-MPC-CS (`QP-only`)** | [WM-QP Train20](notebooks/VVC_RL_D8_WM_MPC_CS_QP_Train20_Kaggle.ipynb) | [WM-QP Test-30](notebooks/VVC_RL_D8_WM_MPC_CS_QP_Heldout_Test30_Kaggle.ipynb) | `04aaca81` *(Upd 15)* |
| **WM-MPC-CS (`QP + Partition`)** | [WM-QPPart Train20](notebooks/VVC_RL_D8_WM_MPC_CS_QPPart_Train20_Kaggle.ipynb) | [WM-QPPart Test-30](notebooks/VVC_RL_D8_WM_MPC_CS_QPPart_Heldout_Test30_Kaggle.ipynb) | `5157f2f4` *(Upd 5)* |
| **PPO-CS (3-Act)** | [PPO-CS Train20](notebooks/VVC_RL_D8_PPO_ColdStart_Train20_Kaggle.ipynb) | [PPO-CS Test-30](notebooks/VVC_RL_D8_PPO_ColdStart_Heldout_Test30_Kaggle.ipynb) | `4053a37c` *(Upd 20)* |
| **SAC-CS (3-Act)** | [SAC-CS Train20](notebooks/VVC_RL_D8_SAC_ColdStart_Train20_Kaggle.ipynb) | [SAC-CS Test-30](notebooks/VVC_RL_D8_SAC_ColdStart_Heldout_Test30_Kaggle.ipynb) | `cf007462` *(Upd 15)* |
| **KITTI Tracking Zero-Shot (7 Methods)** | `—` *(Zero-Shot)* | [KITTI Zero-Shot 7-Methods](notebooks/VVC_RL_D8_KITTI_ZeroShot_7Methods_Kaggle.ipynb) | Paired `wm/ppo/sac` pins |
| **UA-DETRAC Zero-Shot (7 Methods)** | `—` *(Zero-Shot)* | [UA-DETRAC Zero-Shot 7-Methods](notebooks/VVC_RL_D8_UADETRAC_ZeroShot_7Methods_Kaggle.ipynb) | Paired `wm/ppo/sac` (`2d444b1`) |
| **Qualitative PNG & MP4 Showcase** | `—` *(Visuals)* | [Qualitative Visuals](notebooks/VVC_RL_D8_Qualitative_Visuals_Kaggle.ipynb) | `d9144977` (`0cbded7`) |

### Local Verification

```bash
pip install -r requirements.txt
python scripts/verify_source.py
python scripts/verify_notebook.py --scope runtime
python -m unittest discover -s tests -v
```

> **Branch Policy:** `main` is the single consolidated thesis release branch on GitHub, containing the verified core codebase, all 14 Cold-Start / Zero-Shot / Qualitative Kaggle notebooks, and the complete commit history preserved in Git.
