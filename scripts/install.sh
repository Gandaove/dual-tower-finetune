#!/usr/bin/env bash
# 依赖安装脚本 (默认 GPU 版，可选 CPU 版)
# 用法:
#   ./scripts/install.sh [gpu|cpu] [options...]
# 示例:
#   ./scripts/install.sh gpu
#   ./scripts/install.sh cpu
#   ./scripts/install.sh gpu --cuda cu126 --deploy --qlora
set -euo pipefail

cd "$(dirname "$0")/.."

# ==================== 外显可调参数 ====================
DEVICE="gpu"                          # 安装版本: gpu (默认) | cpu
CUDA_TAG=""                           # 可选 PyTorch CUDA wheel 标签, 如: cu124 / cu126 / cu128 (留空使用 PyPI 默认 CUDA 版)
EDITABLE=1                            # 1: pip install -e . (可编辑安装) | 0: pip install .
INSTALL_QLORA=0                       # 1: 安装 bitsandbytes (4-bit QLoRA, 仅 GPU)
INSTALL_ONNX=0                        # 1: 安装 onnx / onnxscript / onnxruntime(-gpu)
INSTALL_DEPLOY=0                      # 1: 安装 TensorRT + ModelOpt PTQ + ONNX GPU 部署栈 (仅 GPU)
PYTHON_BIN="${PYTHON_BIN:-python}"    # Python 解释器路径
# ========================================================

usage() {
    cat <<'EOF'
Usage: ./scripts/install.sh [gpu|cpu] [options]

Positional argument:
  gpu                 Install GPU PyTorch build (default)
  cpu                 Install CPU-only PyTorch build

Options:
  --gpu               Same as positional 'gpu'
  --cpu               Same as positional 'cpu'
  --cuda <tag>        Specify PyTorch CUDA wheel tag (e.g. cu124, cu126, cu128)
  --qlora             Install QLoRA dependency (bitsandbytes, GPU only)
  --onnx              Install ONNX export/runtime dependencies
  --deploy            Install TensorRT + ModelOpt PTQ + ONNX GPU dependencies
  --all               Install all optional dependencies (qlora + deploy on GPU, onnx on CPU)
  --no-editable       Install as a regular package instead of editable (-e)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        gpu|--gpu)
            DEVICE="gpu"
            shift
            ;;
        cpu|--cpu)
            DEVICE="cpu"
            shift
            ;;
        --cuda)
            if [[ $# -lt 2 ]]; then
                echo "[Error] --cuda requires a value (e.g. cu124, cu126, cu128)" >&2
                exit 1
            fi
            CUDA_TAG="$2"
            DEVICE="gpu"
            shift 2
            ;;
        --qlora)
            INSTALL_QLORA=1
            shift
            ;;
        --onnx)
            INSTALL_ONNX=1
            shift
            ;;
        --deploy)
            INSTALL_DEPLOY=1
            shift
            ;;
        --all)
            INSTALL_QLORA=1
            INSTALL_ONNX=1
            INSTALL_DEPLOY=1
            shift
            ;;
        --no-editable)
            EDITABLE=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[Error] Unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        echo "[Error] Python interpreter not found." >&2
        exit 1
    fi
fi

echo "[Install] Python        : $($PYTHON_BIN --version) ($(command -v "$PYTHON_BIN"))"
echo "[Install] DEVICE        : ${DEVICE}${CUDA_TAG:+ (cuda=${CUDA_TAG})}"
echo "[Install] EDITABLE      : ${EDITABLE}"
echo "[Install] INSTALL_QLORA : ${INSTALL_QLORA}"
echo "[Install] INSTALL_ONNX  : ${INSTALL_ONNX}"
echo "[Install] INSTALL_DEPLOY: ${INSTALL_DEPLOY}"

# 1. 按所选设备模式先安装 PyTorch & torchvision
if [[ "$DEVICE" == "cpu" ]]; then
    if [[ "$INSTALL_QLORA" -eq 1 || "$INSTALL_DEPLOY" -eq 1 ]]; then
        echo "[Warning] --qlora and --deploy require CUDA GPU; skipping GPU-only extras in CPU mode."
        INSTALL_QLORA=0
        INSTALL_DEPLOY=0
    fi
    "$PYTHON_BIN" -m pip install --upgrade pip
    "$PYTHON_BIN" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
    "$PYTHON_BIN" -m pip install --upgrade pip
    if [[ -n "$CUDA_TAG" ]]; then
        "$PYTHON_BIN" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
    else
        "$PYTHON_BIN" -m pip install torch torchvision
    fi
fi

# 2. 组装 pyproject.toml 可选扩展
EXTRAS=()
if [[ "$INSTALL_QLORA" -eq 1 ]]; then
    EXTRAS+=("qlora")
fi
if [[ "$INSTALL_DEPLOY" -eq 1 ]]; then
    EXTRAS+=("deploy")
elif [[ "$INSTALL_ONNX" -eq 1 ]]; then
    if [[ "$DEVICE" == "cpu" ]]; then
        EXTRAS+=("onnx")
    else
        EXTRAS+=("onnx-gpu")
    fi
fi

TARGET="."
if [[ ${#EXTRAS[@]} -gt 0 ]]; then
    IFS=","; TARGET=".[${EXTRAS[*]}]"; unset IFS
fi

# 3. 通过 pyproject.toml 安装项目其余依赖
if [[ "$EDITABLE" -eq 1 ]]; then
    echo "[Install] Running: $PYTHON_BIN -m pip install -e \"$TARGET\""
    "$PYTHON_BIN" -m pip install -e "$TARGET"
else
    echo "[Install] Running: $PYTHON_BIN -m pip install \"$TARGET\""
    "$PYTHON_BIN" -m pip install "$TARGET"
fi

echo "[Install] Done! Verify with:"
echo "  $PYTHON_BIN -c \"import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())\""
