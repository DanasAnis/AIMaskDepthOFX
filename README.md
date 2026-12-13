# AI Mask & Depth OFX — Standalone AI Matte & 3D Depth Plugin for OpenFX

**AI Mask & Depth** is a lightweight, standalone Linux OpenFX plugin (`AIMaskDepth.ofx.bundle`) focused on one job and doing it cleanly: bringing **local GPU-accelerated AI Subject Cutouts** and **AI 3D Depth Maps** into Lightworks and other OpenFX video editors.

> **Philosophy:** Not every edit needs a full multi-effect finishing suite. Sometimes you simply want a clean **AI foreground matte** or **3D depth map** that plugs directly into your editor's native node graph — letting you place titles behind a person, apply color grading or debanding strictly to a background wall/sky, or drive any built-in Lightworks effect through **Masked Blend**.

---

## Features
- **Two Dedicated AI Modes:**
  - **Subject Cutout:** Automatic foreground/person isolation with crisp hair & silhouette edges (`BiRefNet`, `RMBG`, `IS-Net`, `U2-Net`).
  - **3D Depth Map:** Smooth near-to-far monocular depth estimation with optional sky-to-infinity blending (`Depth Anything 3`, `Depth Anything V2`).
- **Bring-Your-Own Models UI:** Built-in **Browse Models Folder…** and **Browse .onnx File…** buttons (`kdialog` / `zenity`) let you point to any `.onnx` directory on disk — zero hardcoded paths, zero duplicated model files.
- **Standalone Cross-Vendor GPU Runtime:** Dynamically loads `libonnxruntime.so` + `libwebgpu_dawn.so` beside `AIMaskDepth.ofx` (`$ORIGIN`) for GPU acceleration via **WebGPU (Vulkan)** on NVIDIA, AMD, and Intel, with automatic multi-core CPU fallback. Includes a process-wide shared ONNX Runtime / WebGPU bridge so `AIMaskDepth` coexists safely side-by-side with **Kinema Effects Suite** and GPU plugins like **LightFlow Stabilizer** in the same project while staying 100% standalone.
- **Clean Video Matte Controls:** Guided-filter full-resolution edge snapping (`Guided Edge Snap`), `Low/High Cutoff`, `Matte Gamma`, `Edge Choke / Grow`, `Edge Feather`, `Invert Matte`, motion-adaptive `Temporal Smooth`, and a 600-frame RAM LRU cache so tweaking matte sliders is instantaneous.
- **Flexible Compositing Outputs:**
  - `B&W Matte (For Masked Blend)` — drive any Lightworks effect mask input.
  - `RGBA Cutout (Premultiplied)` / `RGBA Cutout (Straight Alpha)` — direct foreground compositing & titles behind subjects.
  - `Overlay Preview (Red Tint)` — inspect silhouette alignment directly over your footage.

---

## Building & Installing (Linux)

### Dependencies
- CMake ≥ 3.16, C++17 compiler (GCC / Clang)
- OpenCV development headers (`core`, `imgproc` — e.g. `sudo apt install libopencv-dev`)
- `kdialog` or `zenity` (for native folder/file browsing)
- ONNX Runtime (`libonnxruntime.so` + `libwebgpu_dawn.so`)

### Build & Install
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
chmod +x install.sh

# Local install (symlinks ONNX Runtime -> 0 extra MB on disk):
./install.sh --ort-dir=/path/to/onnxruntime/lib

# Self-contained shareable bundle (copies ONNX Runtime into bundle):
./install.sh --bundle-runtime --ort-dir=/path/to/onnxruntime/lib
```

Restart Lightworks and open **VFX → Key → AI Mask & Depth**.

---

## Documentation
- See **[USER_GUIDE.md](USER_GUIDE.md)** for Lightworks VFX Routing examples (Masked Blend, selective color grading/debanding, placing titles behind a person, and matte edge cleanup tips).

## Contributing
Contributions, bug reports, model compatibility improvements, and platform ports are very welcome! Feel free to open an issue or pull request.

## Support This Project

AI Mask & Depth OFX is completely free and open-source. Building, testing, and refining these plugins takes meaningful time and resources — if this tool helps your editing workflow and you would like to support ongoing development, any contribution via **[PayPal](https://paypal.me/DanasAnis)** is deeply appreciated. Thank you!

## License & Third-Party Notices
- AI Mask & Depth OFX source code is licensed under the **[MIT License](LICENSE)**.
- OpenFX API headers in `third_party/openfx/include/` are licensed under the **[BSD-3-Clause License](third_party/openfx/LICENSE)** by the OpenFX project.
- Uses **OpenCV** (Apache-2.0), and dynamically loads **ONNX Runtime** (MIT) and **Dawn WebGPU** (BSD-3-Clause) at runtime.
- Individual `.onnx` model weights brought by the user remain subject to their respective authors' licenses.

## Disclaimer

> This project was created with AI assistance (Google Gemini) to solve my own video-editing workflow needs and is shared publicly in the hope that others find it useful and may want to improve it. All code and tools are provided "as is" under the MIT License, without warranty of any kind. Use at your own risk — please back up important projects before testing.
