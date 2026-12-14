#!/usr/bin/env bash
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1

# Turnkey RunPod Real-GPU Validation Runner for ArXiv Frontier Lab.
#
# Usage:
#   bash runpod/run_all_on_runpod.sh            # Full validation (~15 min on 1x RTX 4090)
#   bash runpod/run_all_on_runpod.sh --quick    # Fast smoke run (~5 min on 1x RTX 4090)
#
# Outputs:
#   runpod_results/treecode_gpu_results.json
#   runpod_results/vlm_question_first_results.json
#   runpod_results/bol_real_results.json
#   runpod_results/patch_verify.log
#   runpod_results/nvidia_smi.txt
#   runpod_results.tar.gz  (ready to scp back to your laptop)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${REPO_ROOT}/runpod_results"
UPSTREAM_DIR="${REPO_ROOT}/upstream_clones"

QUICK=0
SKIP_INSTALL=0
LLM_MODEL="Qwen/Qwen2.5-7B-Instruct"
VLM_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
SEQ_LEN=8192
VLM_ITEMS=30
VLM_DATASET="builtin"
BOL_SEEDS=10

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      QUICK=1
      LLM_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
      SEQ_LEN=4096
      VLM_ITEMS=12
      BOL_SEEDS=5
      shift
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    --model-llm)
      LLM_MODEL="$2"
      shift 2
      ;;
    --model-vlm)
      VLM_MODEL="$2"
      shift 2
      ;;
    --seq-len)
      SEQ_LEN="$2"
      shift 2
      ;;
    --vlm-dataset)
      VLM_DATASET="$2"
      shift 2
      ;;
    --vlm-items)
      VLM_ITEMS="$2"
      shift 2
      ;;
    --bol-seeds)
      BOL_SEEDS="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash runpod/run_all_on_runpod.sh [--quick] [--skip-install] [--model-llm ID] [--model-vlm ID] [--seq-len N] [--vlm-dataset builtin|aokvqa|mmstar]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${RESULTS_DIR}" "${UPSTREAM_DIR}"
cd "${REPO_ROOT}"

echo "======================================================================"
echo "  ArXiv Frontier Lab — RunPod Real-GPU Validation Suite"
echo "  Mode:        $([[ ${QUICK} -eq 1 ]] && echo 'QUICK (~5 min)' || echo 'FULL (~15 min)')"
echo "  LLM Model:   ${LLM_MODEL} (seq_len=${SEQ_LEN})"
echo "  VLM Model:   ${VLM_MODEL} (dataset=${VLM_DATASET}, n=${VLM_ITEMS})"
echo "  BOL Seeds:   ${BOL_SEEDS}"
echo "======================================================================"

echo "[1/5] Checking NVIDIA GPU & CUDA environment..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on a CUDA-enabled RunPod GPU Pod." >&2
  exit 1
fi
nvidia-smi | tee "${RESULTS_DIR}/nvidia_smi.txt"
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')" | tee -a "${RESULTS_DIR}/nvidia_smi.txt"

if [[ ${SKIP_INSTALL} -eq 0 ]]; then
  echo "[2/5] Installing Python dependencies (preserving RunPod PyTorch/CUDA)..."
  python3 -m pip install --upgrade --quiet pip
  python3 -m pip install --quiet \
    "transformers>=4.49.0,<5.2.0" \
    "accelerate>=0.34.0" \
    "qwen-vl-utils>=0.0.8" \
    "pillow>=10.0.0" \
    "scipy>=1.11.0" \
    "numpy>=1.24.0" \
    "datasets>=2.18.0"
  python3 -c "import triton; print('Triton:', triton.__version__)" 2>/dev/null || python3 -m pip install --quiet "triton>=3.0.0"
else
  echo "[2/5] Skipping pip install (--skip-install)."
fi

echo "[3/5] Cloning upstream repositories & applying verified patches..."
: > "${RESULTS_DIR}/patch_verify.log"

TC_DIR="${UPSTREAM_DIR}/treecode-attention"
if [[ ! -d "${TC_DIR}/.git" ]]; then
  git clone --depth 1 https://gitlab.inria.fr/bramas/treecode-attention.git "${TC_DIR}"
else
  git -C "${TC_DIR}" checkout -- .
fi
git -C "${TC_DIR}" apply --check "${SCRIPT_DIR}/patches/treecode_outlier_guard.patch"
git -C "${TC_DIR}" apply "${SCRIPT_DIR}/patches/treecode_outlier_guard.patch"
echo "treecode-attention: treecode_outlier_guard.patch APPLIED OK" | tee -a "${RESULTS_DIR}/patch_verify.log"
git -C "${TC_DIR}" diff --stat | tee -a "${RESULTS_DIR}/patch_verify.log"

LWS_DIR="${UPSTREAM_DIR}/looking-without-seeing"
if [[ ! -d "${LWS_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/Mahyar-GH79/looking-without-seeing.git "${LWS_DIR}"
else
  git -C "${LWS_DIR}" checkout -- .
  rm -f "${LWS_DIR}/experiments/question_first_knockout.py"
fi
git -C "${LWS_DIR}" apply --check "${SCRIPT_DIR}/patches/looking_without_seeing_question_first.patch"
git -C "${LWS_DIR}" apply "${SCRIPT_DIR}/patches/looking_without_seeing_question_first.patch"
echo "looking-without-seeing: looking_without_seeing_question_first.patch APPLIED OK" | tee -a "${RESULTS_DIR}/patch_verify.log"
python3 -m py_compile "${LWS_DIR}/experiments/question_first_knockout.py"

echo "[4/5] Running all 3 real-GPU / real-dataset validation benchmarks..."

echo "--- [4a] Treecode Attention (1-Float Outlier Guard + 4-Bit P2P + Patched Triton Kernel) ---"
python3 "${SCRIPT_DIR}/01_validate_treecode_gpu.py" \
  --model "${LLM_MODEL}" \
  --seq-len "${SEQ_LEN}" \
  --upstream-treecode-dir "${TC_DIR}" \
  --output "${RESULTS_DIR}/treecode_gpu_results.json" \
  2>&1 | tee "${RESULTS_DIR}/01_treecode_gpu.log"

echo "--- [4b] Question-First vs Image-First VLM KV Eviction (Qwen2.5-VL) ---"
python3 "${SCRIPT_DIR}/02_validate_question_first_vlm.py" \
  --model "${VLM_MODEL}" \
  --dataset "${VLM_DATASET}" \
  --n-items "${VLM_ITEMS}" \
  --output "${RESULTS_DIR}/vlm_question_first_results.json" \
  2>&1 | tee "${RESULTS_DIR}/02_vlm_question_first.log"

echo "--- [4c] BOL-Adapt/Div/AdaptDiv on Real Scientific/Tabular Datasets ---"
python3 "${SCRIPT_DIR}/03_validate_bol_real_datasets.py" \
  --n-seeds "${BOL_SEEDS}" \
  --output "${RESULTS_DIR}/bol_real_results.json" \
  2>&1 | tee "${RESULTS_DIR}/03_bol_real_datasets.log"

echo "[5/5] Packaging runpod_results.tar.gz..."
tar -czf "${REPO_ROOT}/runpod_results.tar.gz" -C "${REPO_ROOT}" runpod_results
ls -lh "${REPO_ROOT}/runpod_results.tar.gz" "${RESULTS_DIR}"

echo "======================================================================"
echo "  ALL VALIDATIONS COMPLETE!"
echo "  Archive ready: ${REPO_ROOT}/runpod_results.tar.gz"
echo "======================================================================"
