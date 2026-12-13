#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUNDLE_NAME="AIMaskDepth.ofx.bundle"
ARCH_DIR="Linux-x86-64"
SRC_BUNDLE="${BUILD_DIR}/${BUNDLE_NAME}"
DST_DIR="/usr/OFX/Plugins"
DST_BUNDLE="${DST_DIR}/${BUNDLE_NAME}"

MODE="symlink"
ORT_LIB_DIR=""

for arg in "$@"; do
    case "$arg" in
        --bundle-runtime) MODE="copy" ;;
        --symlink-runtime) MODE="symlink" ;;
        --ort-dir=*) ORT_LIB_DIR="${arg#*=}" ;;
        *) echo "Usage: $0 [--symlink-runtime | --bundle-runtime] [--ort-dir=/path/to/ort/lib]"; exit 1 ;;
    esac
done

if [[ ! -d "${SRC_BUNDLE}" ]]; then
    echo "Error: ${SRC_BUNDLE} not found. Build first:"
    echo "  cmake -S \"${SCRIPT_DIR}\" -B \"${BUILD_DIR}\" -DCMAKE_BUILD_TYPE=Release && cmake --build \"${BUILD_DIR}\" -j"
    exit 1
fi

# Locate libonnxruntime.so if not explicitly provided
if [[ -z "${ORT_LIB_DIR}" ]]; then
    for candidate in \
        "${HOME}/.local/lib" \
        "/usr/local/lib" \
        "/usr/lib"; do
        if [[ -e "${candidate}/libonnxruntime.so" ]]; then
            REAL_ORT="$(readlink -f "${candidate}/libonnxruntime.so")"
            ORT_LIB_DIR="$(dirname "${REAL_ORT}")"
            break
        fi
    done
fi

BIN_DIR="${SRC_BUNDLE}/Contents/${ARCH_DIR}"
if [[ -n "${ORT_LIB_DIR}" && -f "${ORT_LIB_DIR}/libonnxruntime.so" ]]; then
    echo "Attaching ONNX Runtime from ${ORT_LIB_DIR} (mode=${MODE})..."
    for lib in libonnxruntime.so libwebgpu_dawn.so; do
        if [[ -f "${ORT_LIB_DIR}/${lib}" ]]; then
            rm -f "${BIN_DIR}/${lib}"
            if [[ "${MODE}" == "copy" ]]; then
                cp -v "${ORT_LIB_DIR}/${lib}" "${BIN_DIR}/${lib}"
            else
                ln -sv "${ORT_LIB_DIR}/${lib}" "${BIN_DIR}/${lib}"
            fi
        fi
    done
else
    echo "Warning: libonnxruntime.so not auto-located. Pass --ort-dir=/path/to/lib to attach it."
fi

echo "Installing ${BUNDLE_NAME} -> ${DST_BUNDLE} (atomic unlink-and-replace)"
STAGE_BUNDLE="${DST_DIR}/.${BUNDLE_NAME}.tmp.$$"
if [[ -w "${DST_DIR}" ]]; then
    rm -rf "${STAGE_BUNDLE}"
    cp -a "${SRC_BUNDLE}" "${STAGE_BUNDLE}"
    chmod -R a+rX "${STAGE_BUNDLE}"
    rm -rf "${DST_BUNDLE}"
    mv -f "${STAGE_BUNDLE}" "${DST_BUNDLE}"
else
    sudo mkdir -p "${DST_DIR}"
    sudo rm -rf "${STAGE_BUNDLE}"
    sudo cp -a "${SRC_BUNDLE}" "${STAGE_BUNDLE}"
    sudo chmod -R a+rX "${STAGE_BUNDLE}"
    sudo rm -rf "${DST_BUNDLE}"
    sudo mv -f "${STAGE_BUNDLE}" "${DST_BUNDLE}"
fi

if pgrep -x ntcardvt >/dev/null 2>&1; then
    echo "Note: Lightworks is currently running (old plugin stays safely mapped until restart)."
fi
echo "Installed successfully! Restart Lightworks and look under Key -> AI Mask & Depth."
