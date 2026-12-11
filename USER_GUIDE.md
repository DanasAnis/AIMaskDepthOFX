# AI Mask & Depth OFX — User Guide (Lightworks & OpenFX)

This guide shows how to use **AI Mask & Depth** (`VFX → Key → AI Mask & Depth`) inside Lightworks' node-based **VFX Routing** graph.

---

## 1. First-Time Model Setup
1. Apply **AI Mask & Depth** to a clip.
2. Click **Browse Models Folder…** and select a directory containing your `.onnx` model(s) — or click **Browse .onnx File…** to pick a single `.onnx` file directly:
   - **Subject Cutout:** `BiRefNet-lite` (`*birefnet*.onnx`), `RMBG` (`*rmbg*.onnx`), `IS-Net` (`*isnet*.onnx`), or `U2-Net` (`*u2net*.onnx`).
   - **3D Depth Map:** `Depth Anything 3 Metric Large` (`*da3*metric*.onnx`) or `Depth Anything V2` (`*depth_anything*.onnx`).
3. Click **Load / Verify Model** — the **Status** line confirms the active GPU/CPU provider and loaded model filename.

---

## 2. Practical Lightworks VFX Routing Recipes

### Recipe 1 — Selective Color Grading, Blur, or Debanding (Using `Masked Blend`)
Apply any Lightworks effect (Color Correction, Blur, Color Debanding, Sharpen, etc.) **only** to the subject or **only** to the background:
```text
Clip ──┬──► Effect (e.g., Colour Correction / Color Debanding / Blur) ──► [fg] Masked Blend ──► Output
       ├──► (Original)                                                  ──► [bg]
       └──► AI Mask & Depth (Output = "B&W Matte")                      ──► [Mask]
```
- Enable **`Invert Matte`** inside **AI Mask & Depth** whenever you want the effect applied to the *background* instead of the foreground subject (for example: debanding a flat wall/sky while leaving a person's skin 100% untouched).

### Recipe 2 — Put Titles or Graphics Behind a Person
1. Place your **Title** effect on a track/node over the original clip (`Clip → Title`).
2. Branch the original `Clip` into **AI Mask & Depth** with:
   - `AI Model Mode` = **`Subject Cutout (BiRefNet / RMBG)`**
   - `Output Mode` = **`RGBA Cutout (Premultiplied)`**
3. Connect the `RGBA Cutout` into the **`fg`** input of a **Blend** node on top of your titled clip (`bg`). The person now cleanly walks *in front* of the text!

### Recipe 3 — Clean Depth-Driven Custom Looks
- Set `AI Model Mode` = **`3D Depth Map (Depth Anything)`** and `Output Mode` = **`B&W Matte`**.
- Use **`Low / Near Cutoff`**, **`High / Far Cutoff`**, and **`Matte Gamma`** to isolate a specific depth zone (e.g., only the distant background beyond the midground).
- Plug the resulting matte into **Masked Blend** to drive any custom Lightworks `.fx` shader or color grade purely by 3D scene distance.

---

## 3. Dialing In Clean Edges & Reducing Shimmer
1. Switch **`Output Mode`** → **`Overlay Preview (Red Tint)`** while adjusting edge parameters.
2. **`Guided Edge Snap (0.50–0.80)`:** Aligns the AI model's matte boundary cleanly to the full-resolution edges of your footage (great for hair, shoulders, and high-contrast edges).
3. **`Edge Choke / Grow (px)`:** Pull slightly negative (`-1` to `-3 px`) if a bright background fringe appears around a cutout; push slightly positive (`+1` to `+3 px`) for soft atmospheric masks.
4. **`Edge Feather (px)`:** Use `0–1.5 px` for sharp cutouts, or `4–12 px` for invisible color-grading transitions.
5. **`Temporal Smooth (0.30–0.60)`:** Smooths slight frame-to-frame AI edge jitter on cached frames while rejecting motion ghosting.
6. **Instant Slider Tuning:** Raw AI mattes are cached in RAM (up to 600 frames), so once a frame has rendered once, adjusting `Cutoff`, `Gamma`, `Choke`, `Feather`, `Invert`, and `Output Mode` updates immediately without re-running the neural network.

---

## 4. Troubleshooting
- **Upside-down matte:** Toggle **`Vertical Flip Fix (Host Y)`** (keep **On** for Lightworks).
- **Sharing with others:** Run `./install.sh --bundle-runtime --ort-dir=/path/to/ort/lib` to copy `libonnxruntime.so` + `libwebgpu_dawn.so` directly inside `AIMaskDepth.ofx.bundle` so recipients only need to copy the bundle into `/usr/OFX/Plugins/` and point the UI to their `.onnx` models folder.
