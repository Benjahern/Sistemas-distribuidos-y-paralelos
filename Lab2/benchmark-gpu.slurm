#!/bin/bash
#SBATCH --job-name=lab2-cuda
#SBATCH --partition=GPU
#SBATCH --gres=gpu:A30:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=lab2-gpu-%j.out
#SBATCH --error=lab2-gpu-%j.err

# ==============================================================================
# Script Slurm para Laboratorio 2: Filtrado 2D y Detección de Bordes (CUDA)
# Partición confirmada en clúster DIINF (xi.diinf.usach.cl):
#   Partitions=GPU, Gres=gpu:A30:2 (NVIDIA A30 24GB HBM2, Ampere sm_80)
# ==============================================================================

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

if [ -d /usr/local/cuda/bin ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi
if [ -d /usr/local/cuda/lib64 ]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

export MPLBACKEND=Agg
BUILD_DIR="build-job-${SLURM_JOB_ID}"
RESULTADOS="$PWD/results/job-${SLURM_JOB_ID}"
NVCC_FLAGS="-O3 -std=c++17 -arch=sm_80 -Xcompiler -Wall -Xcompiler -Wextra"
mkdir -p "$RESULTADOS"

{
    echo "=== METADATOS DE EJECUCIÓN EN CLÚSTER DIINF (SLURM) ==="
    echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
    echo "SLURM_JOB_PARTITION: ${SLURM_JOB_PARTITION:-GPU}"
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-N/A}"
    echo "HOSTNAME: $(hostname)"
    echo "DATE_UTC: $(date -u)"
    echo "GIT_COMMIT: $(git rev-parse HEAD 2>/dev/null || echo 'N/A')"
    echo "NVCC_PATH: $(command -v nvcc || echo 'NOT FOUND')"
    echo "GPP_VERSION: $(g++ --version | head -n 1)"
    echo "--- NVIDIA-SMI ---"
    nvidia-smi || {
        echo "[WARN] nvidia-smi falló (posible mismatch de NVML); registrando driver del kernel y hardware:"
        cat /proc/driver/nvidia/version 2>/dev/null || true
        lspci 2>/dev/null | grep -i nvidia || true
    }
    echo "--- NVCC VERSION ---"
    nvcc --version
    echo "NVCCFLAGS: ${NVCC_FLAGS}"
} | tee "$RESULTADOS/cluster_run.log"

make BUILD_DIR="$BUILD_DIR" clean
make BUILD_DIR="$BUILD_DIR" NVCCFLAGS="$NVCC_FLAGS" all
make BUILD_DIR="$BUILD_DIR" NVCCFLAGS="$NVCC_FLAGS" test
make BUILD_DIR="$BUILD_DIR" NVCCFLAGS="$NVCC_FLAGS" demo OUTPUT="$RESULTADOS"
make BUILD_DIR="$BUILD_DIR" NVCCFLAGS="$NVCC_FLAGS" benchmark OUTPUT="$RESULTADOS" REPS=10
make plots OUTPUT="$RESULTADOS"
rm -rf "$BUILD_DIR"

