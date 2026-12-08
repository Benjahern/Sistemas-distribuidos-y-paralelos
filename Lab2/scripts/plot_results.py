#!/usr/bin/env python3
"""
Rol 5 (Calidad, CI y Visualización): Generador de figuras obligatorias del Laboratorio 2.
Nunca ejecuta ni reemplaza la convolución ni el operador de Sobel; solo lee los archivos
`.dat` generados por el binario en C++/CUDA y produce:
  1. `sobel_panel.png`: Panel con Imagen Original, Blur (s=3), G_x, G_y, Magnitud G y Mapa de Error CPU-GPU.
  2. `performance_plots.png`: Panel 2x3 con:
     - Speedup S vs tamaño (por pipeline y variante, Kernel-only y End-to-End).
     - Mejora de memoria compartida R = T_naive / T_shared vs tamaño (Sección 7.3).
     - Tiempo Kernel-only vs End-to-End en el mayor tamaño medido (peso de transferencias H2D/D2H).
     - Tiempo frente a la geometría de bloque 2D {(16,16), (16,32), (32,16), (32,32)} (block_study.dat).
     - Ley de Amdahl: S_pred frente a S End-to-End medido.
     - Histograma / distribución del error absoluto CPU-GPU (cpu_gpu_error.dat).
"""

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PIPELINES = {0: "Blur s=3", 1: "Blur s=5", 2: "Sobel (Gx, Gy, G)"}
VARIANTS = {0: "Naive (Global)", 1: "Shared (Tile+Halo)"}
PIPE_COLORS = {0: "#1f77b4", 1: "#2ca02c", 2: "#d62728"}


def read_image_dat(path: Path) -> np.ndarray:
    """
    Lee una matriz 2D guardada por `ImageBuffer::writeDat` o `Visualizer::writeCpuGpuErrorDat`.
    Entrada:
      - path: Ruta al archivo `.dat` con cabecera `# height <H> width <W>`.
    Salida:
      - Arreglo NumPy `float64` de dimensiones `(H, W)`.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Archivo .dat no encontrado: {path}")

    height = None
    width = None
    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline().strip().split()
        if len(first_line) >= 5 and first_line[0] == "#" and first_line[1] == "height" and first_line[3] == "width":
            height = int(first_line[2])
            width = int(first_line[4])

    data = np.loadtxt(path, comments="#")
    if height is not None and width is not None:
        data = data.reshape((height, width))
    return data


def plot_sobel_panel(directory: Path) -> Path:
    """
    Genera la figura `sobel_panel.png` (Sección 10.1, ítem 5 + ítem 6 de mapa de error si existe)
    a partir de los archivos `panel_*.dat` exportados por `Visualizer::exportSobelPanelData`.
    """
    orig = read_image_dat(directory / "panel_original.dat")
    blur = read_image_dat(directory / "panel_blur_s3.dat")
    gx = read_image_dat(directory / "panel_gx.dat")
    gy = read_image_dat(directory / "panel_gy.dat")
    mag = read_image_dat(directory / "panel_mag.dat")

    err_path = directory / "cpu_gpu_error.dat"
    err_map = read_image_dat(err_path) if err_path.is_file() else np.abs(orig - blur)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    ax_orig, ax_blur, ax_mag, ax_gx, ax_gy, ax_err = axes.flat

    im0 = ax_orig.imshow(orig, cmap="gray", vmin=0.0, vmax=1.0)
    ax_orig.set_title("1. Imagen Original $I \\in [0, 1]$")
    fig.colorbar(im0, ax=ax_orig, fraction=0.046, pad=0.04)

    im1 = ax_blur.imshow(blur, cmap="gray", vmin=0.0, vmax=1.0)
    ax_blur.set_title("2. Suavizado (Blur $s=3$, $\\sum k = 1$)")
    fig.colorbar(im1, ax=ax_blur, fraction=0.046, pad=0.04)

    im2 = ax_mag.imshow(mag, cmap="inferno")
    ax_mag.set_title("3. Magnitud Sobel $G = \\sqrt{G_x^2 + G_y^2}$")
    fig.colorbar(im2, ax=ax_mag, fraction=0.046, pad=0.04)

    g_abs_max = max(float(np.max(np.abs(gx))), float(np.max(np.abs(gy))), 1e-6)
    im3 = ax_gx.imshow(gx, cmap="coolwarm", vmin=-g_abs_max, vmax=g_abs_max)
    ax_gx.set_title("4. Gradiente Horizontal $G_x = I * S_x$")
    fig.colorbar(im3, ax=ax_gx, fraction=0.046, pad=0.04)

    im4 = ax_gy.imshow(gy, cmap="coolwarm", vmin=-g_abs_max, vmax=g_abs_max)
    ax_gy.set_title("5. Gradiente Vertical $G_y = I * S_y$")
    fig.colorbar(im4, ax=ax_gy, fraction=0.046, pad=0.04)

    im5 = ax_err.imshow(err_map, cmap="magma")
    max_err = float(np.max(err_map))
    ax_err.set_title(f"6. Mapa Error Abs. CPU–GPU (Blur $s=3$, máx={max_err:.2e})")
    fig.colorbar(im5, ax=ax_err, fraction=0.046, pad=0.04)

    for ax in axes.flat:
        ax.set_xlabel("Columna $j$")
        ax.set_ylabel("Fila $i$")

    fig.suptitle(
        f"Panel de Filtrado 2D y Detección de Bordes de Sobel ({orig.shape[0]}x{orig.shape[1]}, Zero-Padding)",
        fontsize=14,
    )

    out_png = directory / "sobel_panel.png"
    fig.savefig(
        out_png,
        dpi=160,
        metadata={
            "OriginalSHA256": hashlib.sha256((directory / "panel_original.dat").read_bytes()).hexdigest(),
            "PanelShape": f"{orig.shape[0]}x{orig.shape[1]}",
        },
    )
    plt.close(fig)
    return out_png


def plot_performance(directory: Path) -> Path:
    """
    Genera `performance_plots.png` con los 6 subgráficos de análisis de rendimiento (Sección 7 y 10.1):
      1. Speedup S vs tamaño de imagen (naive vs shared; kernel-only vs end-to-end; pipelines medidos).
      2. Mejora de memoria compartida R = T_naive / T_shared vs tamaño de imagen (para cada pipeline).
      3. Tiempo kernel-only vs end-to-end en el mayor tamaño medido (peso de transferencias H2D/D2H).
      4. Tiempo frente a la geometría del bloque 2D {(16,16), (16,32), (32,16), (32,32)}.
      5. Ley de Amdahl: S_pred frente a S end-to-end medido.
      6. Histograma / distribución del error absoluto CPU-GPU (`cpu_gpu_error.dat`).
    """
    bench_file = directory / "benchmark_results.dat"
    block_file = directory / "block_study.dat"
    err_file = directory / "cpu_gpu_error.dat"

    fig, axes = plt.subplots(2, 3, figsize=(19, 11), constrained_layout=True)
    ax_speedup, ax_ratio, ax_transfers, ax_blocks, ax_amdahl, ax_error = axes.flat

    if bench_file.is_file():
        bench = np.loadtxt(bench_file, comments="#", ndmin=2)
        unique_pipes = np.unique(bench[:, 1]).astype(int)

        # ---------------------------------------------------------------------
        # 1. Speedup S vs Tamaño (Kernel-only y End-to-End, Naive vs Shared)
        # ---------------------------------------------------------------------
        for pid in unique_pipes:
            psub = bench[bench[:, 1] == pid]
            pname = PIPELINES.get(pid, f"Pipe {pid}")
            pcolor = PIPE_COLORS.get(pid, None)
            for variant in np.unique(psub[:, 2]).astype(int):
                vdata = psub[psub[:, 2] == variant]
                vdata = vdata[np.argsort(vdata[:, 0])]
                vshort = "Shared" if variant == 1 else "Naive"
                ls_k = "-" if variant == 1 else "--"
                marker_k = "o" if variant == 1 else "^"

                # Graficar ambas variantes (Naive y Shared) tanto en Kernel-only como en End-to-End
                ax_speedup.errorbar(
                    vdata[:, 0], vdata[:, 9], yerr=vdata[:, 10],
                    fmt=f"{marker_k}{ls_k}", color=pcolor, capsize=3,
                    alpha=0.95 if variant == 1 else 0.70,
                    label=f"{pname} - {vshort} (Kernel)"
                )
                marker_e2e = "s" if variant == 1 else "d"
                ls_e2e = ":" if variant == 1 else "-."
                ax_speedup.errorbar(
                    vdata[:, 0], vdata[:, 11], yerr=vdata[:, 12],
                    fmt=f"{marker_e2e}{ls_e2e}", color=pcolor, capsize=3,
                    alpha=0.85 if variant == 1 else 0.60,
                    label=f"{pname} - {vshort} (E2E)"
                )

        ax_speedup.set_title("1. Speedup $S = T_{CPU}/T_{GPU}$ vs Tamaño")
        ax_speedup.set_xlabel("Lado de imagen $N$ ($N \\times N$)")
        ax_speedup.set_ylabel("Speedup $S$")
        ax_speedup.grid(True, alpha=0.3)
        ax_speedup.legend(fontsize=6.2, ncol=2)

        # ---------------------------------------------------------------------
        # 2. Mejora Shared vs Naive: R = T_naive / T_shared (Sección 7.3)
        # ---------------------------------------------------------------------
        has_ratio = False
        for pid in unique_pipes:
            psub = bench[bench[:, 1] == pid]
            naive_rows = psub[psub[:, 2] == 0]
            shared_rows = psub[psub[:, 2] == 1]
            if len(naive_rows) > 0 and len(shared_rows) > 0:
                naive_rows = naive_rows[np.argsort(naive_rows[:, 0])]
                shared_rows = shared_rows[np.argsort(shared_rows[:, 0])]
                common_sizes, idx_n, idx_s = np.intersect1d(
                    naive_rows[:, 0], shared_rows[:, 0], return_indices=True
                )
                if len(common_sizes) > 0:
                    has_ratio = True
                    r_konly = naive_rows[idx_n, 5] / np.maximum(shared_rows[idx_s, 5], 1e-12)
                    r_e2e = naive_rows[idx_n, 7] / np.maximum(shared_rows[idx_s, 7], 1e-12)
                    pname = PIPELINES.get(pid, f"Pipe {pid}")
                    pcolor = PIPE_COLORS.get(pid, None)
                    ax_ratio.plot(
                        common_sizes, r_konly, "o-", color=pcolor,
                        label=f"{pname} (Kernel-only)"
                    )
                    ax_ratio.plot(
                        common_sizes, r_e2e, "s--", color=pcolor, alpha=0.7,
                        label=f"{pname} (End-to-End)"
                    )
        ax_ratio.axhline(1.0, color="gray", linestyle=":", linewidth=1.2)
        ax_ratio.set_title("2. Mejora Memoria Compartida $R = T_{naive} / T_{shared}$")
        ax_ratio.set_xlabel("Lado de imagen $N$ ($N \\times N$)")
        ax_ratio.set_ylabel("Factor de mejora $R$")
        ax_ratio.grid(True, alpha=0.3)
        if has_ratio:
            ax_ratio.legend(fontsize=7)

        # ---------------------------------------------------------------------
        # 3. Tiempo Kernel-only vs End-to-End en el mayor tamaño N
        # ---------------------------------------------------------------------
        max_n = np.max(bench[:, 0])
        large = bench[bench[:, 0] == max_n]
        labels_tr = [
            f"{PIPELINES.get(int(r[1]), f'P{int(r[1])}')}\n({'Shared' if int(r[2]) == 1 else 'Naive'})"
            for r in large
        ]
        x_pos = np.arange(len(large))
        width = 0.36
        ax_transfers.bar(
            x_pos - width / 2, large[:, 5], width, yerr=large[:, 6],
            capsize=3, label="Kernel-only (sin H2D/D2H)", color="#1f77b4"
        )
        ax_transfers.bar(
            x_pos + width / 2, large[:, 7], width, yerr=large[:, 8],
            capsize=3, label="End-to-End (con H2D + D2H)", color="#ff7f0e"
        )
        ax_transfers.set_xticks(x_pos)
        ax_transfers.set_xticklabels(labels_tr, fontsize=7)
        ax_transfers.set_title(f"3. Peso de Transferencias H2D/D2H ($N = {int(max_n)}$)")
        ax_transfers.set_ylabel("Tiempo [ms]")
        ax_transfers.grid(True, axis="y", alpha=0.3)
        ax_transfers.legend(fontsize=8)

        # ---------------------------------------------------------------------
        # 5. Ley de Amdahl: S_pred vs S_E2E medido
        # ---------------------------------------------------------------------
        if bench.shape[1] >= 15:
            for pid in unique_pipes:
                psub = bench[bench[:, 1] == pid]
                pname = PIPELINES.get(pid, f"Pipe {pid}")
                pcolor = PIPE_COLORS.get(pid, None)
                # Graficar ambas variantes disponibles (Naive y Shared) para comparar Amdahl
                variants_to_plot = np.unique(psub[:, 2]).astype(int)
                for variant in variants_to_plot:
                    vdata = psub[psub[:, 2] == variant]
                    vdata = vdata[np.argsort(vdata[:, 0])]
                    vname = "Shared" if variant == 1 else "Naive"
                    fmt_meas = "o-" if variant == 1 else "^--"
                    fmt_pred = "x:" if variant == 1 else "+-."
                    ax_amdahl.errorbar(
                        vdata[:, 0], vdata[:, 11], yerr=vdata[:, 12],
                        fmt=fmt_meas, color=pcolor, capsize=3,
                        alpha=0.95 if variant == 1 else 0.70,
                        label=f"$S_{{E2E}}$ ({pname}, {vname})"
                    )
                    ax_amdahl.plot(
                        vdata[:, 0], vdata[:, 14], fmt_pred, color=pcolor,
                        alpha=0.85 if variant == 1 else 0.60,
                        label=f"$S_{{pred}}$ ({pname}, {vname})"
                    )
            ax_amdahl.set_title("5. Ley de Amdahl: $S_{pred}$ vs $S_{End-to-End}$ Medido")
            ax_amdahl.set_xlabel("Lado de imagen $N$")
            ax_amdahl.set_ylabel("Speedup")
            ax_amdahl.grid(True, alpha=0.3)
            ax_amdahl.legend(fontsize=6.0, ncol=2)
    else:
        for ax, title in (
            (ax_speedup, "1. Speedup $S$ (pendiente benchmark_results.dat)"),
            (ax_ratio, "2. Mejora $R = T_{naive}/T_{shared}$ (pendiente benchmark_results.dat)"),
            (ax_transfers, "3. Peso Transferencias H2D/D2H (pendiente benchmark_results.dat)"),
            (ax_amdahl, "5. Ley de Amdahl (pendiente benchmark_results.dat)"),
        ):
            ax.set_title(title)
            ax.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # 4. Estudio de Geometría de Bloque 2D (block_study.dat)
    # -------------------------------------------------------------------------
    if block_file.is_file():
        bdata = np.loadtxt(block_file, comments="#", ndmin=2)
        max_bsize = np.max(bdata[:, 0])
        bsub = bdata[bdata[:, 0] == max_bsize]

        naive_b = bsub[bsub[:, 1] == 0]
        shared_b = bsub[bsub[:, 1] == 1]

        if len(naive_b) > 0 and len(shared_b) == len(naive_b):
            geom_labels = [f"({int(r[2])}x{int(r[3])})" for r in naive_b]
            x_pos = np.arange(len(naive_b))
            width = 0.36
            ax_blocks.bar(
                x_pos - width / 2, naive_b[:, 4], width, yerr=naive_b[:, 5],
                capsize=3, label="Naive (Global)", color="#7f7f7f"
            )
            ax_blocks.bar(
                x_pos + width / 2, shared_b[:, 4], width, yerr=shared_b[:, 5],
                capsize=3, label="Shared (Tile+Halo)", color="steelblue"
            )
            ax_blocks.set_xticks(x_pos)
            ax_blocks.set_xticklabels(geom_labels, fontsize=9)
            ax_blocks.legend(fontsize=8)
        else:
            labels = [f"({int(r[2])}x{int(r[3])})\nVar {int(r[1])}" for r in bsub]
            x_pos = np.arange(len(bsub))
            ax_blocks.bar(x_pos, bsub[:, 4], yerr=bsub[:, 5], capsize=4, color="steelblue")
            ax_blocks.set_xticks(x_pos)
            ax_blocks.set_xticklabels(labels, fontsize=8)

        ax_blocks.set_title(f"4. Tiempo vs Geometría de Bloque 2D — Blur $s=3$ ($N = {int(max_bsize)}$)")
        ax_blocks.set_xlabel("Geometría de bloque $(\\mathrm{blockDim.x}, \\mathrm{blockDim.y})$")
        ax_blocks.set_ylabel("Tiempo Kernel-only [ms]")
        ax_blocks.grid(True, axis="y", alpha=0.3)
    else:
        ax_blocks.set_title("4. Geometría de Bloque 2D (pendiente block_study.dat)")
        ax_blocks.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # 6. Histograma del Error Absoluto CPU-GPU (cpu_gpu_error.dat)
    # -------------------------------------------------------------------------
    if err_file.is_file():
        err_map = read_image_dat(err_file)
        flat_err = err_map.ravel()
        max_e = float(np.max(flat_err))
        mean_e = float(np.mean(flat_err))
        ax_error.hist(flat_err, bins=25, color="darkorange", edgecolor="black", alpha=0.85)
        ax_error.set_title(f"6. Distribución Error CPU–GPU (Blur $s=3$, máx={max_e:.2e})")
        ax_error.set_xlabel(f"Error absoluto (media={mean_e:.2e})")
        ax_error.set_ylabel("Frecuencia (píxeles)")
        ax_error.grid(True, alpha=0.3)
    else:
        ax_error.set_title("6. Distribución Error $|I_{CPU} - I_{GPU}|$ (sin cpu_gpu_error.dat)")
        ax_error.grid(True, alpha=0.3)

    fig.suptitle("Análisis de Rendimiento GPGPU CUDA — Convolución 2D y Detección de Bordes de Sobel", fontsize=15)
    out_png = directory / "performance_plots.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"),
                        help="Directorio que contiene los archivos .dat de entrada/salida")
    args = parser.parse_args()

    generated = []
    if (args.input / "panel_original.dat").is_file():
        generated.append(plot_sobel_panel(args.input))
    if (
        (args.input / "benchmark_results.dat").is_file()
        or (args.input / "block_study.dat").is_file()
        or (args.input / "cpu_gpu_error.dat").is_file()
    ):
        generated.append(plot_performance(args.input))

    if not generated:
        parser.error(f"No se encontraron archivos .dat para graficar en {args.input}")

    for p in generated:
        print(f"[Rol 5] Figura generada: {p}")


if __name__ == "__main__":
    main()
