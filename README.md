# H3 Relay Hires — v2 (Complete 2D Anime Pipeline for MiniMax H3)

Turn **MiniMax H3** renders into crisp, broadcast-style **1920×1088 2D anime** — with **39% faster 1 MP renders (zero turbo LoRA in Pass 1)**, un-smeared fast motion, sharp distant faces, authentic 2s/3s cel timing with silky 1s camera moves, and GPU compositing polish.

> **Looking for the original v1 docs & historical benchmarks?** Archived cleanly at [`docs/README_v1_archive.md`](docs/README_v1_archive.md), and superseded v1 JSONs live in [`example_workflows/deprecated/`](example_workflows/deprecated/).

### Full Pipeline Breakdown Video (`5m 04s`)

[![H3 Anime Pipeline Update Breakdown — click to watch full 5m 04s video with audio](assets/h3_anime_update_breakdown_preview.webp)](https://github.com/tazmannner/ComfyUI-H3-AnimeCadence/blob/main/assets/h3_anime_update_breakdown.mp4)

*Watch the full narrated walkthrough covering the 39% speedup, the 0.5 MP vs 1.0 MP ink-line lesson, Anime Cadence v2 + the 4-frame VAE lip-sync fix, Anime Satsuei Finish, the 7-group FL2VA & Ref2VA full-stack workflows, and 15 s low-VRAM/RAM fixes.*

---

## What Each Feature Does (Quick Introduction)

MiniMax H3 is remarkably strong at composition, acting, and synced audio, but out of the box it has four distinctly "AI / CG" giveaways on 2D anime: slow 1 MP sampling, fast-motion smearing, soft distant faces, and 24-fps floaty motion. This stack solves each one cleanly in modular stages:

| Stage | Node / Pack | What It Solves | When It Runs |
| :--- | :--- | :--- | :--- |
| **1. Pass 1 (`FastTail16 + Sol-Attn`)** | `H3FastTailSampler` + ComfyUI `BlockSparseAttention` (`sol-attn`, `start_percent=0.76`) | H3 decides layout, acting, and audio in its first 12 steps (`sigma >= 0.79`). Keeping those 12 steps dense Euler and running only the 4 smooth DPM++ 2M tail steps with native `sol-attn` cuts **25–29% off Pass 1** (saving ~2 min on 10 s 1 MP) with the **exact same take and audio** — zero turbo LoRA. | Always (approve your take here before finishing!) |
| **2. Fast De-rope (`motion_gate = 0.05`)** | [ComfyUI-H3-FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope) | Fixes H3's **fast-motion smear / melt** (sprints, sword swings, spins, flying projectiles) by converting only fast bursts into static 2-step DMAD tokens so H3 draws crisp 2D poses instead of motion blur. **Auto-skips calm shots.** | Finish group (only redraws fast bursts) |
| **3. FaceDetail** | [ComfyUI-H3-FaceDetail](https://github.com/tazmannner/ComfyUI-H3-FaceDetail) | Fixes **small / distant faces** on wide and medium-wide shots by packing detected faces into a `512 px` atlas, redrawing crisp eyes and expressions in 4 DMAD steps, and stitching them back with `fidelity_gate`. **Auto-skips close-ups.** | Finish group (only redraws small faces) |
| **4. 1080p Upscale (`0.5 MP` vs `1.0 MP`)** | `H3RelayHires` (`animesr_v1` + 1 DMAD `Sol-Attn`) **or** `RelayVSR x2 (d=0.75)` | **0.5 MP route:** `animesr_v1` thins 0.5 MP's 2× thick lines (`2.78 px`) and 1 DMAD step reconstructs crisp detail. **1.0 MP route:** 1 MP already has clean ink & eyes, so 1-step `RelayVSR x2` finishes in **8–16 s** with thinner lines (`2.66–3.09 px`) and **zero 16-px sky grid**. | Finish group |
| **5. Anime Cadence v2 (`camera=follow`)** | [ComfyUI-H3-AnimeCadence](https://github.com/tazmannner/ComfyUI-H3-AnimeCadence) | Holds character drawings on authentic **2s / 3s** while keeping camera pans gliding smoothly on **1s** via GPU `RAFT-Small` flow + Lanczos4 pan-warping (`~2×` sharper panning faces), a **3D zoom/parallax guard** (zero background pulsation), **hard-cut locking**, and a **4-frame VAE anti-stutter guard** for smooth 12 fps lip sync. | Finish group (at `1920×1088`) |
| **6. Anime Satsuei Finish** | [ComfyUI-H3-AnimeCadence](https://github.com/tazmannner/ComfyUI-H3-AnimeCadence) | Anime's compositing stage in ~2.4 s of pure PyTorch GPU code: subtle ink darkening (`0.08`, zero bright halos), calibrated multi-scale T-filter highlight bloom (`threshold=0.85` lights up sparks/skies while keeping sunlit skin crisp), and fine monochromatic Blu-ray grain (`0.012`). | Final step (at `1920×1088`) |

> **Recommended interactive workflow:** Run **Pass 1 Preview** first with the Finish group bypassed. Once you love the take and audio, un-bypass the Finish group — ComfyUI reuses Pass 1 directly from RAM cache without re-sampling it.

---

## Which Route Should I Use? (`0.5 MP` vs `1.0 MP`)

[![Base H3 train platform: 0.5 MP Flagship (94 s) vs 1.0 MP Flagship (126 s)](assets/train_v7_base_05mp_vs_1mp.webp)](assets/train_v7_base_05mp_vs_1mp.mp4)

*Plain base H3 (no LoRA), seed 7, Japanese dialogue + cut at 1.5 s. Left: **0.5 MP (`94 s`)**. Right: **1.0 MP (`126 s`)**. Click for full sequential audio + 0.5× slow-mo.*

[![Frieren LoRA train platform: 0.5 MP Flagship (96 s) vs 1.0 MP Flagship (126 s)](assets/train_v7_frieren_05mp_vs_1mp.webp)](assets/train_v7_frieren_05mp_vs_1mp.mp4)

*Same prompt & seed with a Frieren style LoRA (`step 4200`). 1.0 MP delivers `-1.0 px` thinner ink lines (`3.09 px` vs `4.10 px`) and a grid-free sky (`g16 = 0.994`) for only +30 s.*

| Route | Folder | 5 s / 10 s (Calm → Full Action, RTX 5090) | Best For | Why Each Upscaler Wins Here |
| :--- | :--- | :--- | :--- | :--- |
| **0.5 MP (`960×544`) → `H3RelayHires` (`animesr_v1` + 1 DMAD `Sol-Attn`)** | [`example_workflows/0.5mp/`](example_workflows/0.5mp/) | **~94–165 s** / **~190–350 s** | Fastest take-hunting, rapid iteration, long 10–15 s clips, lower VRAM | H3 draws ~2 px ink lines at every resolution, so 0.5 MP starts 2× too thick when doubled. `animesr_v1` thins lines to **`2.78 px`** before 1 DMAD step redraws crisp small faces (`RelayVSR` at 0.5 MP thickens lines to `3.42 px`). |
| **1.0 MP (`1344×768`) → `RelayVSR x2 (d=0.75)` → `1920×1088`** | [`example_workflows/1mp/`](example_workflows/1mp/) | **~125–210 s** / **~312–530 s** *(was 512 s calm, **-39%**)* | **Best overall 2D anime quality** (hero shots, action fights, LoRAs, Ref2VA) | 1 MP Pass 1 already has thinner lines, cleaner acting, and sharper eyes; `FastTail16 + Sol-Attn` cuts Pass 1 by ~29%, `FastDerope + FaceDetail` clean smears and wide faces, and `RelayVSR d=0.75` finishes in **8–16 s** with zero 16-px sky grid. |

### Complete 1.0 MP Full-Stack Action Showcases (`+FastDerope +FaceDetail +RelayVSR +Cadence v2 +Satsuei`)

*All four play inline as animated WebPs — click any clip for the full-audio MP4. Each example highlights how the 6 stages work together on real H3 stress tests (zero turbo LoRA in Pass 1):*

| **Vespa House (`5 s` · Golden Boy LoRA · `205 s`)** | **Bunny Rocket Cuts2 (`5 s` · Edgerunners LoRA · `228 s`)** |
| :---: | :---: |
| [![Vespa House 1MP Full Stack](assets/showcase_1mp_vespa_house.webp)](assets/showcase_1mp_vespa_house.mp4) | [![Bunny Rocket Cuts2 1MP Full Stack](assets/showcase_1mp_rocket_cuts2.webp)](assets/showcase_1mp_rocket_cuts2.mp4) |
| **`FastDerope (thr=0.035)`** catches both the Vespa flyby and her localized sprint past the static house with zero melt; **`FaceDetail`** sharpens her distant face (87 frames); **`Cadence v2`** holds crisp 2s cels. | **`FastDerope`** un-smears all 124 high-speed frames (crisp missile rivets & kiosk splinters); **`Cadence v2`** locks all 5 hard cuts; **`Satsuei`** blooms the rocket exhaust and impact flash. |

| **Kung Fu Beach Resort Fight (`10 s` · Base H3 · `536 s`)** | **Casino Blackjack Dealer (`10 s` · Base H3 · `516 s`)** |
| :---: | :---: |
| [![Kung Fu Beach Resort Fight 1MP Full Stack](assets/showcase_1mp_kungfu_beach.webp)](assets/showcase_1mp_kungfu_beach.mp4) | [![Casino Blackjack Dealer 1MP Full Stack](assets/showcase_1mp_casino_dealer.webp)](assets/showcase_1mp_casino_dealer.mp4) |
| Plain base H3, 5 cuts: **`FastDerope`** keeps mid-air leaps, ducking dodges, and backflips smear-free; **`FaceDetail`** keeps wide fighting faces sharp; **`RelayVSR`** keeps the sky grid-free. | Fast 360° spin & card throws stay crisp via **`FastDerope (thr=0.05)`**; **`Cadence v2`** locks all 5 cuts; **`Satsuei (bloom_threshold=0.85)`** softly blooms the warm chandeliers without hazing her skin. |

---

## Workflows (Cleanly Organized by Route)

![1.0 MP Recommended Full-Stack ComfyUI Layout](assets/workflow_1mp_full_overview.png)

*All four Recommended Full-Stack workflows are organized into **7 non-overlapping color-coded ComfyUI groups** (`SETTINGS`, `0. Models & Loaders`, `1. Pass 1 Preview`, `2. Fast De-Rope`, `3. FaceDetail`, `4. Upscale`, `5. Anime Cadence v2 + Satsuei -> Final 1920`). Right-click Groups **2–5** → **Bypass Group Nodes** to approve Pass 1 fast, then un-bypass to finish straight from RAM cache. Every recommended full-stack workflow also includes **2 bypassed optional LoRA slots** (`Ctrl+B` to enable style/character LoRAs consistently across all stages).*

### 1. Recommended 1.0 MP Workflows — [`example_workflows/1mp/`](example_workflows/1mp/)

| Workflow | What's Inside | Typical 5 s Time (RTX 5090) | Use When |
| :--- | :--- | :--- | :--- |
| ⭐ **[`1mp_RECOMMENDED_full_stack.json`](example_workflows/1mp/1mp_RECOMMENDED_full_stack.json)** | **Complete 1 MP Stack (FL2VA / T2VA):** Pass 1 Preview (`FastTail16 + Sol-Attn 0.76`) + 2 bypassed LoRA slots + **`FastDerope (thr=0.05)`** + **`FaceDetail`** + **`RelayVSR x2 (d=0.75)`** + **`AnimeCadence v2 (follow)`** + **`AnimeSatsueiFinish`** | **~125 s** (calm) / **~180–215 s** (fast action) | **Default pick for best 2D anime quality** — handles calm dialogue, fast action, and wide faces automatically. |
| ⭐ **[`1mp_RECOMMENDED_ref2va_full_stack.json`](example_workflows/1mp/1mp_RECOMMENDED_ref2va_full_stack.json)** | **Complete 1 MP Ref2VA Stack (Character Sheets + Optional Voice Ref):** `minimax_h3_ref2va` + 2 bypassed LoRA slots + character sheet wired into **Pass 1, Fast De-Rope** *(with Pass-1 frame-0 `MiniMaxH3AddGuide` pin)*, and **FaceDetail** *(with Pass-1 context pin)* + **`RelayVSR x2 (d=0.75)`** + **`AnimeCadence v2`** + **`AnimeSatsueiFinish`** | **~135 s** (calm) / **~200–235 s** (fast action) | **Character-sheet / voice-ref scenes** — locks character identity through De-Rope and FaceDetail so fast motion and distant faces stay strictly on-model. |
| [`1mp_fast_cadence_satsuei.json`](example_workflows/1mp/1mp_fast_cadence_satsuei.json) | `Pass 1 (FastTail16 + Sol-Attn)` → `RelayVSR x2 (d=0.75)` → `AnimeCadence v2 (follow)` → `AnimeSatsueiFinish` | **~125 s** | Calm dialogue & close-up shots where you want a lightweight graph without `FastDerope`/`FaceDetail`. |
| [`1mp_fast_relayvsr_only.json`](example_workflows/1mp/1mp_fast_relayvsr_only.json) | Minimal `Pass 1 (FastTail16 + Sol-Attn)` → `RelayVSR x2 (d=0.75)` → `1920×1088` | **~118 s** | Raw 24 fps 1080p upscale with minimum dependencies. |

### 2. Recommended 0.5 MP Workflows — [`example_workflows/0.5mp/`](example_workflows/0.5mp/)

| Workflow | What's Inside | Typical 5 s Time (RTX 5090) | Use When |
| :--- | :--- | :--- | :--- |
| ⭐ **[`0.5mp_RECOMMENDED_full_stack.json`](example_workflows/0.5mp/0.5mp_RECOMMENDED_full_stack.json)** | **Complete 0.5 MP Stack (FL2VA / T2VA):** Pass 1 Preview (`FastTail16 + Sol-Attn 0.76`) + 2 bypassed LoRA slots + **`FastDerope (thr=0.05)`** + **`FaceDetail`** + **`H3RelayHires (animesr_v1 + Sol-Attn)`** + **`AnimeCadence v2 (follow)`** + **`AnimeSatsueiFinish`** | **~100 s** (calm) / **~165 s** (full action + faces) | **Default pick for fastest high-quality 0.5 MP → 1080p** full anime pipeline. |
| ⭐ **[`0.5mp_RECOMMENDED_ref2va_full_stack.json`](example_workflows/0.5mp/0.5mp_RECOMMENDED_ref2va_full_stack.json)** | **Complete 0.5 MP Ref2VA Stack (Character Sheets + Optional Voice Ref):** `minimax_h3_ref2va` + 2 bypassed LoRA slots + character sheet wired into **Pass 1, Fast De-Rope** *(+ Pass-1 frame-0 pin)*, **FaceDetail**, and **`H3RelayHires`** + **`AnimeCadence v2`** + **`AnimeSatsueiFinish`** | **~110 s** (calm) / **~180 s** (full action + faces) | **Fastest Ref2VA character-sheet → 1080p** route for rapid iteration or longer 10–15 s clips. |
| [`0.5mp_fast_relay_only.json`](example_workflows/0.5mp/0.5mp_fast_relay_only.json) | `Pass 1 (FastTail16 + Sol-Attn)` → `H3RelayHires (animesr_v1 + Sol-Attn)` | **~87 s** | Fastest clean 20-step-equivalent take upscale. |
| [`0.5mp_relay_derope.json`](example_workflows/0.5mp/0.5mp_relay_derope.json) | + `FastDerope` | **~106 s** | Fast action without `FaceDetail`. |
| [`0.5mp_relay_derope_facedetail.json`](example_workflows/0.5mp/0.5mp_relay_derope_facedetail.json) | + `FastDerope` + `FaceDetail` | **~159 s** | Full action + faces without `AnimeCadence`/`Satsuei`. |
| [`0.5mp_pika6step_full_stack.json`](example_workflows/0.5mp/0.5mp_pika6step_full_stack.json) | **Pika H3 Flex** 6-step turbo Pass 1 + full stack *(renders Pika's own take)* | **~143 s** | Max-speed rapid prototyping when you don't need base H3's exact take. |

### 3. Deprecated v1 Workflows — [`example_workflows/deprecated/`](example_workflows/deprecated/)
Older v1 workflows (`1`–`4`, `1_B`, `4_B_LOWRAM`, `4_SOLVAE`, `8`) are preserved in [`example_workflows/deprecated/`](example_workflows/deprecated/) for backwards compatibility.

---

## Non-Anime / Painterly Looks (`upscale_model` Input)

`animesr_v1` is trained specifically for flat-cel 2D anime ink lines. For painterly, 3D, or realistic takes, connect any standard ComfyUI **Load Upscale Model** (e.g. **`RealESRGAN_x2plus`**) into `H3RelayHires`'s optional `upscale_model` input to preserve skin texture, brush strokes, and fine filigree.

![AnimeSR vs Lanczos vs 4x-UltraSharp vs RealESRGAN x2](assets/upscaler_painterly_crops.jpg)

---

## Nodes Included in This Pack

| Node | Purpose |
| :--- | :--- |
| **H3 Relay Hires** | One-node 0.5 MP → 1920 hires relay (`animesr_v1` or optional `upscale_model` → `taeh3` encode → 1 DMAD step with pinned Pass-1 audio). Supports optional `assist_vae` (Sol-H3 VAE) to eliminate 4-frame brightness shimmer. |
| **H3 VSR Decode + Resize** | Low-RAM fused RelayVSR Flash decoder + GPU `area` downscaler: resizes each decoded frame on GPU before streaming to host RAM, cutting `~18 GB` peak host RAM and ~25% decode+resize time on 15 s 1 MP → 1920 clips (100% pixel-identical to `VSRDecode + ImageScale`). |
| **H3 Fast Tail Sampler** | Drop-in Pass-1 sampler: runs decision steps (`sigma >= 0.79`) as exact dense Euler, then finishes the tail in 4 second-order `dpmpp_2m_flow` steps (~20% faster, bit-identical layout/audio; pairs cleanly with `BlockSparseAttention sol-attn` at `start_percent = 0.76`). |
| **H3 Relay Upscale (AnimeSR)** | Standalone AnimeSR upscaler (`models/animesr_v1.safetensors`, included) for 1.4×–2.1× anime upscaling. |
| **H3 Relay Window Attention** | Temporal window attention with shared anchor frames for long clips on older ComfyUI builds without `sol-attn`. |

---

## Requirements

- **ComfyUI** with **`comfy-kitchen >= 0.2.41`** (for native MiniMax H3 `BlockSparseAttention` / `sol-attn`).
- **Base Models:** MiniMax H3 (`minimax_h3_fl2va_pruned_int8_convrot` and/or `minimax_h3_ref2va_pruned_int8_convrot` for Ref2VA, `qwen3vl_32b_minimax_h3_int8_convrot`, `minimax_h3_video_vae_fp16`, `minimax_h3_sol_vae_int8_convrot`, `minimax_h3_audio_vae_fp32`), `DMAD 4-step` LoRA, and `taeh3(1).safetensors`.
- **For `1mp/` workflows:** LightX2V `relayvsr_x2_lightx2v_int8_convrot.safetensors` + `relayvsr_flash_vae_x2_fp32.safetensors`.
- **Companion Custom Node Packs (for the Recommended Full-Stack workflows):**
  - [ComfyUI-H3-FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope) + [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes)
  - [ComfyUI-H3-FaceDetail](https://github.com/tazmannner/ComfyUI-H3-FaceDetail)
  - [ComfyUI-H3-AnimeCadence](https://github.com/tazmannner/ComfyUI-H3-AnimeCadence) (includes `AnimeCadence v2` + `AnimeSatsueiFinish`)
  - [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) + `comfyui_essentials` (`SimpleMath+`)

## License

MIT
