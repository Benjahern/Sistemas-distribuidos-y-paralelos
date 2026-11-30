# Estado y Pendientes para el 100% — Roles 1 y 5 (Laboratorio 2)

Este documento detalla el estado actual de los **Roles 1 (Imagen y I/O)** y **5 (Calidad, CI y Visualización)** a cargo de **Mateo Valle**, tras la integración completa de los **Roles 2, 3 y 4** en el repositorio.

---

## 🖼️ Rol 1: Imagen y I/O (`ImageBuffer.h/.cpp`) — ✅ 100% COMPLETADO

* **Buffer host $(H \times W)$ en `float` (*row-major*):** Implementado en [`ImageBuffer.h`] y [`ImageBuffer.cpp`] con indexación `i * W + j`.
* **Lectura y escritura PGM (`P2` ASCII y `P5` binario) y `.dat`:** Normalización automática al rango declarado $[0.0, 1.0]$ y exportación con soporte de reescalado min–max para mapas de gradiente ($G_x, G_y, G$).
* **Generadores sintéticos deterministas:** Impulso unitario centrado/configurable, escalón vertical, escalón horizontal, kernels de Blur normalizados ($\sum k = 1$ para $s \in \{3, 5, 7\}$) y ruido reproducible con semilla fija para todos los tamaños solicitados ($8^2, 16^2, 32^2, 512^2, 1024^2, 2048^2, 4096^2$).
* **Imagen real PGM en el repositorio (Sección 9):** Incluida en [`Lab2/data/sample.pgm`].
* **Identificación de doble rol en `README.md` (Sección 3):** Registrado **Mateo Valle (Rol 1 + 5)** y documentada la separación de interfaces en [`Lab2/README.md`].

---

## 🧪 Rol 5: Calidad, CI y Visualización (`Visualizer`, `tests/`, `scripts/`, `Dockerfile`, CI) — ✅ 100% EN CÓDIGO

### ✅ Lo que ya está integrado y verificado en código
1. **Integración con Roles 2, 3 y 4 completada:**
   * Los tests CPU (Tests 1, 2, 4-CPU y 6-CPU en [`test_pipeline_cpu_gpu.cpp`] y toda la suite [`test_cpu_reference.cpp`]) se ejecutan y pasan en `[PASS]` con la implementación real del Rol 2.
   * Los kernels CUDA del Rol 3 (`Convolution2D.cu`, `Sobel.cu`, `Metrics.cu`) y el módulo de benchmarks del Rol 4 (`Benchmark.cpp`) están integrados.
   * Se corrigió el separador de columnas faltante en `block_study.dat` dentro de [`src/Benchmark.cpp`].
2. **Script Slurm [`benchmark-gpu.slurm`] y [`Makefile`] listos para el clúster:**
   * Se agregó el objetivo `make benchmark` al `Makefile` y se incluyó `make benchmark OUTPUT="$RESULTADOS" REPS=10` en `benchmark-gpu.slurm` antes de `make plots`.
3. **Script de graficado [`scripts/plot_results.py`] alineado con Rol 4 y Sección 10.1:**
   * Genera `sobel_panel.png` (6 subpaneles: Original, Blur $s=3$, Magnitud $G$, $G_x$, $G_y$ y Mapa de error absoluto CPU–GPU).
   * Genera `performance_plots.png` (6 subpaneles: Speedup $S$ vs tamaño para los 3 pipelines, Mejora de memoria compartida $R = T_{\text{naive}} / T_{\text{shared}}$, Peso de transferencias H2D/D2H en $N_{\max}$, Tiempo vs geometría de bloque 2D de `block_study.dat`, Ley de Amdahl $S_{\text{pred}}$ vs $S_{\text{E2E}}$, e Histograma del error CPU–GPU).

---

### ⏳ Único paso restante (en el Clúster DIINF con GPU)

Dado que el enunciado exige que los archivos finales provengan de un nodo con GPU NVIDIA del clúster DIINF gestionado por Slurm:

1. **Conectarse al clúster DIINF y lanzar el job Slurm:**
   ```bash
   cd Lab2
   sinfo   # Confirmar nombre de la partición GPU en #SBATCH --partition=...
   sbatch benchmark-gpu.slurm
   ```
2. **Copiar o confirmar los artefactos generados en `results/job-<ID>/`:**
   * `benchmark_results.dat` y `block_study.dat`
   * `cpu_gpu_error.dat`
   * `sobel_panel.png` y `performance_plots.png`
   * `cluster_run.log`
3. **Completar los valores de la tabla de la Sección 7.1 en [`Lab2/README.md`] y en el Reporte PDF** con los datos impresos en `cluster_run.log` (`SLURM_JOB_ID`, `HOSTNAME`, modelo de GPU de `nvidia-smi`, versión de driver y `nvcc --version`).
