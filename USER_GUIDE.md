# AI Mask & Depth OFX (v2.0) — User Guide (Lightworks & OpenFX)

This guide shows how to use **AI Mask & Depth** (`VFX → Key → AI Mask & Depth`) inside Lightworks' node-based **VFX Routing** graph.

---

## 1. First-Time Model Setup
1. Apply **AI Mask & Depth** to a clip.
2. Open the **`AI & Cache`** section and click **Browse Models…** to choose the folder containing your `.onnx` model(s) — or click **Browse Model…** to pick a single `.onnx` file directly:
   - **People (RVM Video) — Fastest for Humans:** `rvm_mobilenetv3_fp32.onnx` (Robust Video Matting, recurrent video memory, ~41 fps live at 4K 16-bit!). Falls back automatically to `BiRefNet`/`RMBG` if RVM is not installed.
   - **3D Depth (DA2 / DA3):** Auto-prefers fast small models (`depth_anything_v2_small_fp16.onnx` or `da3-small*.onnx`, ~33 fps live at 4K 16-bit!), and seamlessly supports `da3-metric-large.onnx` with sky-to-far blending.
   - **Subject (BiRefNet / RMBG):** High-precision general object cutout (`*birefnet*.onnx`, `*rmbg*.onnx`, `*isnet*.onnx`, `*u2net*.onnx`).
3. Click **Verify Model** — the top **`Engine Status`** line confirms the active GPU/CPU pipeline, live per-frame timing (`GPU(EGL) ... ms`), and loaded model.

> **Shared Models Folder:** If you already use **Kinema Effects Suite** or **Greycard**, point both plugins to the exact same models folder (`~/.cache/greycard/models`) — zero duplicate `.onnx` files needed!

---

## 2. Practical Lightworks VFX Routing Recipes

### Recipe 1 — Selective Color Grading, Blur, or Debanding (Using `Masked Blend`)
Apply any Lightworks effect (Colour Correction, Blur, Color Debanding, Sharpen, etc.) **only** to the subject or **only** to the background:
```text
Clip ──┬──► Effect (e.g., Colour Correction / Color Debanding / Blur) ──► [fg] Masked Blend ──► Output
       ├──► (Original)                                                  ──► [bg]
       └──► AI Mask & Depth (Output = "B&W Matte")                      ──► [Mask]
```
- Enable **`Invert`** inside `Matte` whenever you want the effect applied to the *background* instead of the foreground subject (for example: debanding a flat wall/sky while leaving a person's skin 100% untouched).

### Recipe 2 — Put Titles or Graphics Behind a Person (Real-Time!)
1. Place your **Title** effect on a track/node over the original clip (`Clip → Title`).
2. Branch the original `Clip` into **AI Mask & Depth** with:
   - **`Mode`** = **`People (RVM Video)`** (fastest for people!) or **`Subject (BiRefNet)`** (for non-human objects)
   - **`Output`** = **`RGBA Premultiplied`**
3. Connect the `RGBA Premultiplied` output into the **`fg`** input of a **Blend** node on top of your titled clip (`bg`). The person now cleanly walks *in front* of the text!

### Recipe 3 — Flicker-Free 3D Depth Masks & Atmospheric Separation
- Set **`Mode`** = **`3D Depth (DA2/DA3)`** and **`Output`** = **`B&W Matte`**.
- Turn on **`Cinema 3P`** (Cinema 3-Plane Depth) to keep the foreground subject sharp while smoothing noisy background clutter (gym racks, trees, wires) and anchoring the floor plane.
- Keep **`Temporal`** around **`0.40–0.65`** — the video-motion-gated EMA stabilizer locks static walls completely flicker-free while moving subjects update instantaneously with zero ghosting and automatic scene-cut resets.
- Use **`Near Cut`**, **`Far Cut`**, and **`Gamma`** to isolate a specific depth zone, then plug into **Masked Blend**.

---

## 3. Dialing In Clean Edges & Maximum Speed
1. Switch **`Output`** → **`Red Overlay`** while adjusting edge parameters.
2. **`Edge Snap (0.50–0.80)`:** Runs a ~0.2 ms **GPU Fast Guided Filter** that snaps low-res AI matte edges pixel-accurately to 4K video edges (ideal for hair, shoulders, and high-contrast edges).
3. **`Choke (px)`:** Pull slightly negative (`-1` to `-3 px`) if a bright background fringe appears; push slightly positive (`+1` to `+3 px`) for soft atmospheric masks. Runs on GPU!
4. **`Feather (px)`:** Use `0–1.5 px` for sharp cutouts, or `4–12 px` for invisible color-grading transitions. Runs on GPU!
5. **`AI Quality` (`AI & Cache`):** Use **`Fast (364/384px)`** for the fastest exports and timeline playback (GPU `Edge Snap` keeps 4K edges sharp!), **`Balanced (504/448px)`** as the default all-rounder, or **`High (644/512px)`** for intricate fine detail.
6. **Instant Slider Tuning & Zero Disk Wear:** Raw AI mattes are cached in RAM (up to 600 frames, keyed by perceptual frame hash) with zero disk cache writes. Adjusting `Near/Far Cut`, `Gamma`, `Edge Snap`, `Choke`, `Feather`, `Invert`, or `Output` runs entirely on the GPU at ~48–65 fps at 4K 16-bit without re-running the neural network.

---

## 4. Troubleshooting
- **Check GPU acceleration:** Look at the top **`Engine Status`** line — `GPU(EGL) ... ms [up ... + AI ... + gpu ... + rd ...]` confirms hardware OpenGL offload is active.
- **Upside-down matte:** Toggle **`Flip Y`** inside `AI & Cache` (keep **On** for Lightworks).
- **Sharing with others:** Run `./install.sh --bundle-runtime --ort-dir=/path/to/ort/lib` to copy `libonnxruntime.so` + `libwebgpu_dawn.so` directly inside `AIMaskDepth.ofx.bundle` so recipients only need to copy the bundle into `/usr/OFX/Plugins/` and point the UI to their `.onnx` models folder.
