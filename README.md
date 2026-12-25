# AI Mask & Depth OFX — GPU-Accelerated Standalone AI Matte & 3D Depth Plugin for OpenFX

**AI Mask & Depth** (v2.0) is a lightweight, real-time, GPU-accelerated Linux OpenFX plugin (`AIMaskDepth.ofx.bundle`) focused on one job and doing it cleanly: bringing **local AI People Video Matting**, **AI Subject Cutouts**, and **flicker-free AI 3D Depth Maps** into Lightworks and other OpenFX video editors.

> **Philosophy:** Not every edit needs a full multi-effect finishing suite. Sometimes you simply want a fast, rock-solid **AI foreground matte** or **3D depth map** that plugs directly into your editor's native node graph — letting you place titles behind a person, apply color grading or debanding strictly to a background wall/sky, or drive any built-in Lightworks effect through **Masked Blend**.

---

## Features (v2.0)
- **Three Dedicated Local AI Modes:**
  - **People (RVM Video):** Ultra-fast recurrent **Robust Video Matting** (`rvm_mobilenetv3_fp32.onnx`, ~8 ms @ 384px, **~41 fps live at 4K 16-bit!**) with automatic scene-cut recurrent memory resets.
  - **3D Depth (DA2 / DA3):** Auto-prefers fast small depth models (**Depth Anything V2 Small** / **DA3-Small**, ~14 ms @ 504px, **~33 fps live at 4K 16-bit!**) with automatic inverse-disparity normalization, while seamlessly supporting **Depth Anything 3 Metric Large** + sky-to-infinity blending.
  - **Subject (BiRefNet / RMBG):** High-precision general foreground/object cutout (`BiRefNet`, `RMBG`, `IS-Net`, `U2-Net`).
- **Headless Hardware GPU Pipeline (Real-Time 4K 16-bit in Lightworks):**
  - Spawns a dedicated persistent headless **EGL OpenGL 3.3 Core** GPU worker thread (`dlopen()` on `libEGL.so.1` & `libGL.so.1` — zero extra shared-library dependencies, skips software `llvmpipe`) with a **2-slot VRAM texture pool** so AI inference never stalls concurrent GPU threads.
  - Runs **GPU Downsampling**, **GPU Fast Guided Filter (`Edge Snap`)**, **GPU Elliptical Choke/Grow**, **GPU Separable Gaussian Feather**, and **GPU Compositing** in ~0.4–5 ms at 4K (`~65 fps` cached slider drags, `33–41 fps` live uncached 4K U16!), with a 1:1 parity CPU fallback (`meanAbs < 0.0006`).
- **Flicker-Free Video Stabilization & Cinema 3-Plane Depth:**
  - **Temporally Locked Depth Bounds:** 5th–95th percentile normalization + gentle EMA bounds with instant scene-cut resets eliminate global depth pumping when limbs or objects enter the frame.
  - **Video-Motion-Gated Temporal EMA (`Temporal`):** Locks static backgrounds 100% shimmer-free while moving subjects update immediately with zero ghosting and instant scene-cut resets.
  - **Cinema 3-Plane Depth (`Cinema 3P`):** Optional depth simplification that keeps the foreground subject razor-sharp while calming noisy far-background clutter and stabilizing the floor plane.
- **Bring-Your-Own Models & Side-by-Side Coexistence:**
  - Built-in **Browse Models…** and **Browse Model…** buttons (`kdialog` / `zenity`) with a 5s in-memory model-scan cache (zero disk thrashing on slider drags), a **4-session warm ONNX pool** (run Subject + Depth nodes simultaneously without reloading!), and automatic `CUDA → WebGPU → CPU` acceleration.
  - Shares a process-wide ONNX Runtime / WebGPU bridge (`SharedOrtBridge`) so `AIMaskDepth` coexists safely side-by-side with **Kinema Effects Suite** and **LightFlow Stabilizer** in the same Lightworks project while remaining 100% standalone.
  - Compact 600-frame RAM LRU cache keyed by perceptual frame hash (zero SSD/HDD disk cache writes).
- **Flexible Compositing Outputs:**
  - `B&W Matte` — drive any Lightworks effect via **Masked Blend**.
  - `RGBA Premultiplied` / `RGBA Straight` — direct foreground compositing & titles behind subjects.
  - `Red Overlay` — inspect silhouette alignment directly over your footage.
  - `Pass-Through` — zero-cost bypass.

---

## Building & Installing (Linux)

### Dependencies
- CMake ≥ 3.16, C++17 compiler (GCC / Clang)
- OpenCV development headers (`core`, `imgproc` — e.g. `sudo apt install libopencv-dev`)
- `kdialog` or `zenity` (for native folder/file browsing)
- ONNX Runtime (`libonnxruntime.so` + optional `libwebgpu_dawn.so`)

### Build & Install
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
chmod +x install.sh

# Local install (symlinks ONNX Runtime -> 0 extra MB on disk, atomic unlink-and-replace):
./install.sh --ort-dir=/path/to/onnxruntime/lib

# Self-contained shareable bundle (copies ONNX Runtime into bundle):
./install.sh --bundle-runtime --ort-dir=/path/to/onnxruntime/lib
```

Restart Lightworks and open **VFX → Key → AI Mask & Depth**.

---

## Documentation
- See **[USER_GUIDE.md](USER_GUIDE.md)** for recommended `.onnx` models, Lightworks VFX Routing examples (Masked Blend, selective color grading/debanding, placing titles behind a person), and flicker-free matte tips.

## Contributing
Contributions, bug reports, model compatibility improvements, and platform ports are very welcome! Feel free to open an issue or pull request.

## Support This Project

AI Mask & Depth OFX is completely free and open-source. Building, testing, and refining these plugins takes meaningful time and resources — if this tool helps your editing workflow and you would like to support ongoing development, any contribution via **[PayPal](https://paypal.me/DanasAnis)** is deeply appreciated. Thank you!

## License & Third-Party Notices
- AI Mask & Depth OFX source code is licensed under the **[MIT License](LICENSE)**.
- OpenFX API headers in `third_party/openfx/include/` are licensed under the **[BSD-3-Clause License](third_party/openfx/LICENSE)** by the OpenFX project.
- Uses **OpenCV** (Apache-2.0), and dynamically loads **OpenGL/EGL**, **ONNX Runtime** (MIT), and **Dawn WebGPU** (BSD-3-Clause) at runtime.
- Individual `.onnx` model weights brought by the user remain subject to their respective authors' licenses.

## Disclaimer

> This project was created with AI assistance (Google Gemini) to solve my own video-editing workflow needs and is shared publicly in the hope that others find it useful and may want to improve it. All code and tools are provided "as is" under the MIT License, without warranty of any kind. Use at your own risk — please back up important projects before testing.
