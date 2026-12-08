# Laboratorio 2: Programación GPGPU con CUDA (Filtrado de Imagen 2D y Detección de Bordes Sobel)

**Departamento de Ingeniería Informática — Universidad de Santiago de Chile (USACH)**

---

## 1. Descripción General y Estructura del Proyecto

Este proyecto implementa en **C++17 y CUDA** un sistema de procesamiento espacial de imágenes 2D en escala de grises que realiza:
1. **Suavizado (Blur):** Convolución espacial 2D con kernels cuadrados normalizados ($\sum k = 1$) de lado impar $s \in \{3, 5, 7\}$.
2. **Detección de bordes (Sobel):** Cálculo de gradientes horizontales y verticales $G_x = I * S_x$ y $G_y = I * S_y$ reutilizando exactamente la misma API de convolución genérica, seguido de un operador *map* punto a punto para la magnitud $G(i,j) = \sqrt{G_x(i,j)^2 + G_y(i,j)^2}$.

Siguiendo la misma estructura modular del `Lab1`, el directorio `Lab2/` se organiza como:

```text
Lab2/
├── include/
│   ├── ImageBuffer.h       # Rol 1: Buffer 2D en host, PGM/.dat y generadores sintéticos
│   ├── Convolution2D.h     # Roles 2 y 3: Interfaz unificada de convolución CPU y GPU
│   ├── Sobel.h             # Roles 2 y 3: Operadores de Sobel Gx, Gy y magnitud G
│   ├── Metrics.h           # Rol 3: Error máximo CPU-GPU y reducciones GPU
│   ├── Benchmark.h         # Rol 4: RAII DeviceBuffer y mediciones kernel-only / end-to-end
│   └── Visualizer.h        # Rol 5: Exportación del panel Sobel y mapa cpu_gpu_error.dat
├── src/
│   ├── main.cpp            # Punto de entrada CLI (demo, benchmark, exportación de panel y errores)
│   ├── ImageBuffer.cpp     # Rol 1: Implementación completa de I/O y generadores sintéticos
│   ├── Convolution2D.cpp   # Rol 2: Referencia serial CPU y delegación de sobrecargas GPU
│   ├── Convolution2D.cu    # Roles 3 y 4: Kernels CUDA naive y shared + lanzador residente
│   ├── Sobel.cpp           # Roles 2 y 3: Gradientes y magnitud CPU + delegación GPU
│   ├── Sobel.cu            # Roles 3 y 4: Kernel CUDA map de magnitud G + lanzador residente
│   ├── Metrics.cu          # Rol 3: Error máximo CPU-GPU y reducciones GPU shared/atomicAdd
│   ├── Benchmark.cpp       # Rol 4: Gestión RAII device, mediciones kernel-only/end-to-end y suite .dat
│   └── Visualizer.cpp      # Rol 5: Exportación de paneles Sobel y mapa de error absoluto
├── tests/
│   ├── test_image_buffer.cpp     # Pruebas unitarias exhaustivas del Rol 1
│   ├── test_cpu_reference.cpp    # Pruebas unitarias de la referencia serial CPU (Rol 2)
│   ├── test_cuda_kernels.cpp     # Pruebas de kernels CUDA, perímetro, Sobel y reducciones (Rol 3)
│   ├── test_pipeline_cpu_gpu.cpp # Los 6 tests obligatorios de la Sección 11 + API Benchmark (Rol 5)
│   └── test_outputs.py           # Test de integración de archivos .dat, .pgm y figuras .png
├── scripts/
│   └── plot_results.py     # Generador de sobel_panel.png y performance_plots.png (Rol 5)
├── data/
│   └── sample.pgm          # Imagen real en escala de grises (512x512, P5) para el panel Sobel
├── resultados/
│   └── job-1326879/        # Resultados finales oficiales del clúster DIINF (xigpu02, NVIDIA A30)
├── Dockerfile              # Imagen CUDA con nvcc para compilación y tests en contenedor
├── Makefile                # Sistema de compilación (all, test, test-cpu, demo, benchmark, plots, clean)
└── benchmark-gpu.slurm     # Script sbatch para la partición GPU del clúster DIINF
```

---

## 2. Organización del Equipo y Separación del Doble Rol (Grupo de 4 Integrantes)

En conformidad con la **Sección 3 del enunciado**, para un equipo de 4 integrantes donde una persona cubre **dos roles (Rol 1 y Rol 5)**, las responsabilidades e interfaces de código se mantienen **estrictamente desacopladas en módulos independientes**:

| Rol | Integrante | Módulos / Archivos | Estado Actual y Responsabilidades |
| :--- | :--- | :--- | :--- |
| **1. Imagen y I/O** | Mateo Valle (Rol 1 + 5) | `include/ImageBuffer.h`, `src/ImageBuffer.cpp` | **Implementado y validado.** Gestión del buffer host $(H \times W)$ en `float` (*row-major*), lectura/escritura PGM (`P2`/`P5`) y `.dat`, normalización a $[0, 1]$ y generación determinista con semilla fija para todos los tamaños ($8^2, 16^2, 32^2, 512^2, 1024^2, 2048^2, 4096^2$). |
| **2. Convolución CPU** | Nicolás Sarabia | `include/Convolution2D.h`, `src/Convolution2D.cpp`, `include/Sobel.h`, `src/Sobel.cpp` | **Implementado y validado (CPU y clúster DIINF).** Referencia serial pura en CPU para convolución 2D bajo política *Zero-padding*, cálculo de $G_x, G_y, G$ reutilizando `convolveCpu`. |
| **3. Kernels CUDA** | Marco Ortiz S | `src/Convolution2D.cu`, `src/Sobel.cu`, `include/Metrics.h`, `src/Metrics.cu` | **Implementado y validado en GPU (`xigpu02`, NVIDIA A30, Job `1326879`).** Kernels `naive` y `shared` (tile + halo), Sobel map y reducciones (`__shared__` 2 pasadas y `atomicAdd`). |
| **4. Host/Device y Benchmarks** | Benjamín Hernandez | `include/Benchmark.h`, `src/Benchmark.cpp` | **Implementado y validado en GPU (`xigpu02`, NVIDIA A30, Job `1326879`).** Buffers RAII (`DeviceBuffer`), ejecuciones residentes, mediciones *kernel-only* y *end-to-end*, barrido de bloques, estadísticas y archivos `.dat`. |
| **5. Calidad, CI y Visualización** | Mateo Valle (Rol 1 + 5) | `include/Visualizer.h`, `src/Visualizer.cpp`, `tests/`, `scripts/plot_results.py`, `Dockerfile`, `.github/workflows/` | **Implementado y validado (CI + clúster DIINF).** Suite de pruebas (`make test`), manejo de CI sin GPU física, contenedor Docker con CUDA, exportación de `cpu_gpu_error.dat` y generación de `sobel_panel.png` y `performance_plots.png`. |

> **Nota sobre separación de interfaces entre Rol 1 y Rol 5:**
> * `ImageBuffer` (Rol 1) **no conoce** nada sobre métricas de error CPU–GPU, paneles de Sobel ni scripts de graficado; únicamente administra memoria host $(H \times W)$, generadores sintéticos y serialización PGM/`.dat`.
> * `Visualizer` y `tests/` (Rol 5) consumen la API pública de `ImageBuffer`, `Convolution2D`, `Sobel`, `Metrics` y `Benchmark` sin acceder a detalles internos de almacenamiento.
>
> **Nota de validación integrada (Roles 1 a 5):**
> * Todos los módulos CPU y CUDA están integrados y fueron compilados con `nvcc 12.1` y validados en hardware real en el nodo `xigpu02` (NVIDIA A30) del clúster DIINF durante el Job `1326879` (ver Sección 7.1 y `resultados/job-1326879/lab2-gpu-1326879.out`). En runners de CI sin GPU física se ejecutan las pruebas CPU + *smoke build* CUDA en Docker.

---

## 3. Contratos de API y Firmas / Declaraciones por Rol

A continuación se documentan todas las firmas y declaraciones definidas en `include/` que conectan los 5 roles del proyecto, cumpliendo estrictamente con la **Sección 6.2 de `lab2.md`** y la **Sección 4 de `AGENTS.md`**:

### 3.1. Rol 1: Imagen y I/O (`include/ImageBuffer.h`)
```cpp
class ImageBuffer {
public:
    ImageBuffer() = default;
    ImageBuffer(std::size_t height, std::size_t width, float initial_value = 0.0f);

    // Dimensiones y acceso row-major (i * W + j)
    std::size_t height() const noexcept;
    std::size_t width() const noexcept;
    std::size_t size() const noexcept;
    bool empty() const noexcept;

    float& at(std::size_t i, std::size_t j);
    const float& at(std::size_t i, std::size_t j) const;
    float& operator()(std::size_t i, std::size_t j) noexcept;
    const float& operator()(std::size_t i, std::size_t j) const noexcept;

    float* data() noexcept;
    const float* data() const noexcept;
    float* row(std::size_t i) noexcept;
    const float* row(std::size_t i) const noexcept;

    void resize(std::size_t new_height, std::size_t new_width, float value = 0.0f);
    void fill(float value) noexcept;

    // Generadores sintéticos deterministas (Sección 9 y 11)
    void fillImpulse(std::size_t impulse_i, std::size_t impulse_j, float amplitude = 1.0f);
    void fillCenterImpulse(float amplitude = 1.0f);
    void fillVerticalStep(float low_val = 0.0f, float high_val = 1.0f, std::size_t split_col = 0);
    void fillHorizontalStep(float low_val = 0.0f, float high_val = 1.0f, std::size_t split_row = 0);
    void fillRandom(unsigned int seed, float min_val = 0.0f, float max_val = 1.0f);

    static ImageBuffer createRandom(std::size_t height, std::size_t width, unsigned int seed = 42u);
    static std::vector<std::size_t> standardSizes(bool include_benchmark_sizes = true);

    // Lectura y escritura en disco (PGM P2/P5 y .dat)
    void readPgm(const std::string& path);
    void writePgm(const std::string& path, bool binary = true, bool normalize_minmax = false) const;
    void writeDat(const std::string& path) const;
    void readDat(const std::string& path);

    // Kernels de suavizado (Blur) normalizados (sum k = 1)
    static std::vector<float> makeBoxKernel(int s);
    static std::vector<float> makeGaussianKernel(int s, float sigma = 0.0f);
};
```

### 3.2. Roles 2 y 3: Convolución 2D (`include/Convolution2D.h`)
```cpp
class Convolution2D {
public:
    static constexpr int VARIANT_NAIVE  = 0; // Lectura desde memoria global
    static constexpr int VARIANT_SHARED = 1; // Tile + halo de radio r en __shared__

    explicit Convolution2D(const ImageBuffer& input = ImageBuffer());
    void setInput(const ImageBuffer& input);
    const ImageBuffer& input() const noexcept;
    const ImageBuffer& outputCpu() const noexcept;
    const ImageBuffer& outputGpu() const noexcept;

    // Firmas obligatorias (Sección 6.2):
    void convolveCpu(const float* k, int s);                           // Rol 2 (en Convolution2D.cpp)
    void convolveGpu(const float* k, int s);                           // Delega en variante por defecto
    void convolveGpu(const float* k, int s, int variant);              // 0 = naive, 1 = shared
    void convolveGpu(const float* k, int s, int variant, dim3 block);  // Rol 3 (en Convolution2D.cu)

    static bool isGpuAvailable() noexcept;
};
```

### 3.3. Roles 2 y 3: Operador de Sobel (`include/Sobel.h`)
```cpp
class Sobel {
public:
    static constexpr float SX[9] = { -1, 0, 1, -2, 0, 2, -1, 0, 1 };
    static constexpr float SY[9] = { -1, -2, -1, 0, 0, 0, 1, 2, 1 };

    explicit Sobel(const ImageBuffer& input = ImageBuffer());
    void setInput(const ImageBuffer& input);
    const ImageBuffer& input() const noexcept;

    // Firmas obligatorias (Sección 6.2):
    void computeGxGyCpu();                                             // Rol 2 (reutiliza convolveCpu)
    void computeGxGyGpu(int variant = Convolution2D::VARIANT_SHARED);  // Rol 3 (reutiliza convolveGpu)
    void computeMagnitudeCpu();                                        // Rol 2 (en Sobel.cpp)
    void computeMagnitudeGpu();                                        // Rol 3 (en Sobel.cu)

    const ImageBuffer& gxCpu() const noexcept;
    const ImageBuffer& gyCpu() const noexcept;
    const ImageBuffer& magnitudeCpu() const noexcept;
    const ImageBuffer& gxGpu() const noexcept;
    const ImageBuffer& gyGpu() const noexcept;
    const ImageBuffer& magnitudeGpu() const noexcept;
};
```

### 3.4. Rol 3: Métricas y Reducciones en GPU (`include/Metrics.h`)
```cpp
class Metrics {
public:
    static constexpr int METHOD_SHARED_REDUCTION = 0; // Reducción en __shared__
    static constexpr int METHOD_ATOMIC_ADD       = 1; // Acumulación con atomicAdd

    explicit Metrics(const ImageBuffer& magnitude = ImageBuffer());
    void setMagnitudeBuffer(const ImageBuffer& magnitude);
    void setComparisonBuffers(const ImageBuffer& cpu_buf, const ImageBuffer& gpu_buf);

    // Firmas obligatorias (Sección 6.2):
    static float maxAbsDiffCpuGpu(const ImageBuffer& cpu_buf, const ImageBuffer& gpu_buf);
    float maxAbsDiffCpuGpu() const;
    float sumMagnitude(int method) const;
    static float sumMagnitude(const ImageBuffer& magnitude, int method);
};
```

### 3.5. Rol 4: Benchmarks Host/Device (`include/Benchmark.h`)
```cpp
class Benchmark {
public:
    Benchmark() = default;

    // Firmas obligatorias (Sección 6.2):
    void benchmarkKernelOnly(const ImageBuffer& img, const float* k, int s, int variant,
                             dim3 block = dim3(16, 16), int repetitions = 10);
    void benchmarkEndToEnd(const ImageBuffer& img, const float* k, int s, int variant,
                           dim3 block = dim3(16, 16), int repetitions = 10);
    void compareCpuGpu(const ImageBuffer& img, const float* k, int s, int repetitions = 10);
};
```

### 3.6. Rol 5: Visualización y Exportación (`include/Visualizer.h`)
```cpp
class Visualizer {
public:
    static ImageBuffer computeAbsoluteErrorMap(const ImageBuffer& cpu_buf, const ImageBuffer& gpu_buf);
    static void writeCpuGpuErrorDat(const ImageBuffer& cpu_buf,
                                    const ImageBuffer& gpu_buf,
                                    const std::string& path);
    static void exportSobelPanelData(const ImageBuffer& original,
                                     const ImageBuffer& blur_s3,
                                     const ImageBuffer& gx,
                                     const ImageBuffer& gy,
                                     const ImageBuffer& magnitude,
                                     const std::string& output_dir);
};
```

---

## 4. Decisiones Técnicas y Convenciones Matemáticas

### 4.1. Rango de Operación de la Imagen ($I \in [0.0, 1.0]$)
* **Decisión:** Todas las imágenes en memoria se almacenan como `float` de precisión simple normalizados en el rango **$[0.0, 1.0]$**.
* **Justificación:**
  1. Evita desbordamientos o pérdida de precisión al acumular productos en filtros de suavizado y al elevar al cuadrado gradientes en $G = \sqrt{G_x^2 + G_y^2}$ o en reducciones globales $\sum G$ sobre imágenes grandes de hasta $4096 \times 4096$ ($1.67 \times 10^7$ píxeles).
  2. Permite una conversión directa y limpia al cargar archivos PGM de 8 bits (`valor_float = byte / 255.0f`) o 16 bits (`valor_float = word / 65535.0f`).
  3. Al exportar buffers de gradientes ($G_x, G_y, G$) que pueden tomar valores fuera de $[0, 1]$ (en particular $G_x, G_y \in [-4, 4]$ y $G \in [0, 4\sqrt{2}]$), `Visualizer` guarda los valores exactos sin recortar en archivos `.dat` y aplica reescalado lineal min–max al exportar vistas previas `.pgm`.

### 4.2. Política de Borde Única: **Zero-Padding**
* **Decisión:** Se adopta **Zero-padding** en todo el proyecto (CPU serial, GPU `naive` y GPU `shared`). Cualquier lectura de un vecino $(i - u, j - v)$ fuera del dominio válido $[0, H-1] \times [0, W-1]$ retorna exactamente `0.0f`.
* **Justificación:**
  1. Es matemáticamente transparente y permite verificar analíticamente el **Test 1 (Impulso $5 \times 5$)** y el **Test 6 (Perímetro)**: en una imagen constante de unos ($1.0$) filtrada con un Box kernel $3 \times 3$, las esquinas valen exactamente $4/9$, los bordes laterales $6/9$ y el interior $9/9 = 1.0$, lo que permite detectar de inmediato cualquier error de indexación en el halo de `__shared__`.
  2. Debe aplicarse de forma idéntica en la referencia CPU serial (Rol 2) y en los kernels `naive` y `shared` (Rol 3).

### 4.3. Convención de Signos de la Convolución y Sobel
Para un kernel cuadrado de lado impar $s = 2r + 1$ e índices locales $u, v \in \{-r, \dots, r\}$, tanto CPU como GPU deben evaluar:

$$\text{Out}(i, j) = \sum_{u=-r}^{r} \sum_{v=-r}^{r} k(u + r, v + r) \cdot I_{\text{pad}}(i - u, j - v)$$

Es la ecuación (1) del PDF: el impulso centrado reproduce el kernel sin invertirlo. En un escalón ascendente vertical, el gradiente interior es `Gx = -4, Gy = 0`; en uno horizontal es `Gx = 0, Gy = -4`. Una implementación con `I(i+u,j+v)` debe reflejar los coeficientes. El Rol 3 debe mantener esta convención.

Con los operadores de Sobel $3 \times 3$ fijos:

$$S_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad S_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

### 4.4. Tolerancia Numérica CPU vs. GPU
* **Tolerancia absoluta en convolución y magnitud (`atol`):** $\text{atol} = 10^{-4}$ para imágenes en $[0, 1]$ (en la corrida final del Job `1326879` sobre `data/sample.pgm` de $512 \times 512$, el error absoluto máximo observado fue $1.79 \times 10^{-7}$). Dado que el épsilon de máquina en `float` IEEE-754 (FP32) es $\epsilon \approx 1.19 \times 10^{-7}$ y una ventana de hasta $7 \times 7 = 49$ operaciones FMA acumula diferencias de redondeo del orden de $10^{-6}$, un umbral de $10^{-4}$ es estricto para detectar errores algorítmicos o de borde sin producir falsos positivos por asociatividad en punto flotante.
* **Tolerancia relativa en reducciones (`rtol`):** $\text{rtol} = 10^{-4}$ al comparar `sumMagnitude(0)` (reducción por árbol en `__shared__`) frente a `sumMagnitude(1)` (`atomicAdd`), ya que el orden no determinista de las sumas atómicas cambia la secuencia de redondeo FP32.

### 4.5. Variante por Defecto, Escalas de Visualización y Casos de Prueba (Secciones 6.2, 10.1 y 11)
* **Variante por defecto de `Convolution2D::convolveGpu(k, s)`:** delega en `VARIANT_SHARED` (`1`, memoria compartida con *tile* + halo) y geometría de bloque `dim3(16, 16)`. La sobrecarga `convolveGpu(k, s, variant)` delega igualmente en bloque `dim3(16, 16)`.
* **Minimización de copias en benchmarks (`Benchmark.cpp`):** `GpuPipeline` mantiene los buffers `DeviceBuffer` (RAII) residentes en memoria de *device* para ejecutar el pipeline completo de Sobel con una única copia H2D de $I$, los 3 kernels (`convolve(S_x)`, `convolve(S_y)` y `magnitudeKernel`) y una única copia D2H de $G$.
* **Escalas de visualización en `sobel_panel.png` (Sección 10.1.5):**
  * **Original $I$ y Blur $s=3$:** mapa `gray` con rango fijo `[0, 1]`.
  * **Gradientes $G_x$ y $G_y$:** mapa divergente `coolwarm` con rango simétrico $[-M, +M]$, donde $M = \max(\max |G_x|, \max |G_y|)$.
  * **Magnitud $G$:** mapa `inferno` sobre $[0, \max G]$.
  * **Mapa de error absoluto CPU–GPU:** mapa `magma` sobre $[0, \max |I_{\text{CPU}} - I_{\text{GPU}}|]$ (evaluado en Blur $s=3$).
* **Casos exactos y umbrales verificados en `make test` (Sección 11):**
  * **Impulso $5 \times 5$ con kernel $3 \times 3$:** impulso unitario `1.0f` en `(2, 2)` convolucionado con kernel asimétrico conocido (`{0.05..0.40}` en `test_pipeline_cpu_gpu.cpp` y `{1..9}` en `test_cpu_reference.cpp`); bajo *Zero-padding*, la salida en `[1..3] x [1..3]` coincide exactamente con el kernel sin reflejar y el centro `(2, 2)` coincide con el coeficiente central (`atol = 1e-4`).
  * **Escalón vertical y horizontal ($8 \times 8$, transición en índice `4`):** sobre el borde vertical se exige $|G_x| > 3.5$ y $|G_y| < 10^{-4}$ (valor analítico exacto $G_x = -4.0$, $G_y = 0.0$); sobre el escalón horizontal lo inverso ($|G_y| > 3.5$ y $|G_x| < 10^{-4}$).
  * **Test de perímetro:** matriz constante de unos (`6x6` en CPU y `17x33` / `16x16` en GPU) filtrada con Box $3 \times 3$: esquinas $= 4/9$, bordes $= 6/9$, interior $= 1.0$.

---

## 5. Cómo Agregar una Imagen Real en Formato PGM

Para el panel Sobel (`sobel_panel.png`), puedes colocar cualquier imagen real en escala de grises en `Lab2/data/sample.pgm` (el binario `build/image_cuda demo` la detecta automáticamente si existe en `data/sample.pgm`, o puedes pasarla con `--input ruta/a/tu_imagen.pgm`).

### Requisitos del archivo PGM:
* **Formato soportado:** tanto **P5** (binario, recomendado por ser más compacto y rápido) como **P2** (texto ASCII).
* **Profundidad máxima (`maxval`):** `255` (8 bits por píxel, estándar) o hasta `65535` (16 bits).
* **Dimensiones recomendadas:** entre $256 \times 256$ y $1024 \times 1024$ píxeles en escala de grises.

### Cómo convertir cualquier imagen (`.png` o `.jpg`) a `.pgm`:
1. **Con ImageMagick (en terminal Linux):**
   ```bash
   mkdir -p Lab2/data
   magick tu_foto.jpg -colorspace Gray -resize 512x512\! Lab2/data/sample.pgm
   ```
2. **Con Python (PIL / Pillow):**
   ```bash
   mkdir -p Lab2/data
   python3 -c "
   from PIL import Image
   img = Image.open('tu_foto.png').convert('L').resize((512, 512))
   img.save('Lab2/data/sample.pgm')
   "
   ```
3. **Con GIMP:** Abrir la imagen $\rightarrow$ *Imagen > Modo > Escala de grises* $\rightarrow$ *Archivo > Exportar como...* $\rightarrow$ escribir `sample.pgm` y elegir formato **Crudo (Raw / P5)** o **ASCII (P2)**.

---

## 6. Compilación, Pruebas y Ejecución Local

### 6.1. Requisitos previos para correr en PC local con GPU NVIDIA

Para compilar y ejecutar el pipeline CUDA completo (tests en GPU, benchmarks y figuras) en una máquina local necesitas:
1. **Driver NVIDIA activo** (`nvidia-smi` debe mostrar tu GPU sin errores).
2. **CUDA Toolkit (`nvcc`)** instalado y en el `PATH` (`nvcc --version`).
   * *Nota:* Si `nvcc` **no** está instalado, el `Makefile` compila automáticamente en modo *fallback* con `g++` (solo CPU) y omite las pruebas/benchmarks de GPU.
3. **Compilador C++17 (`g++`), `make` y Python 3 con `numpy` y `matplotlib`** (para `make test` y `make plots`).

#### Instalación rápida según sistema operativo:

* **Ubuntu / Debian / WSL2 (Windows con GPU NVIDIA):**
  ```bash
  sudo apt update
  sudo apt install -y build-essential make nvidia-cuda-toolkit python3 python3-numpy python3-matplotlib
  ```
  *(En WSL2 el driver NVIDIA se instala en Windows; dentro de Ubuntu solo instala `nvidia-cuda-toolkit` o el toolkit oficial de NVIDIA, nunca el driver de Linux).*

* **Arch Linux / CachyOS / Manjaro:**
  ```bash
  sudo pacman -S base-devel cuda python python-numpy python-matplotlib
  ```
  Configurar el `PATH` de `/opt/cuda/bin`:
  * En **bash / zsh**:
    ```bash
    source /etc/profile.d/cuda.sh
    ```
  * En **fish**:
    ```fish
    set -gx CUDA_PATH /opt/cuda
    set -gx NVCC_CCBIN /usr/bin/g++
    fish_add_path /opt/cuda/bin
    ```

* **Alternativa con Docker (cualquier SO con Docker + NVIDIA Container Toolkit):**
  ```bash
  cd Lab2
  docker build -t lab2-cuda .
  docker run --rm --gpus all -v "$PWD/results:/app/results" lab2-cuda \
    bash -c "make test && make demo OUTPUT=results && make benchmark OUTPUT=results REPS=10 && make plots OUTPUT=results"
  ```

#### Verificación antes de compilar:
```bash
nvidia-smi
nvcc --version
```
> **Solución a problemas frecuentes en local:**
> * **`Failed to initialize NVML: Driver/library version mismatch` al correr `nvidia-smi`:** Ocurre tras actualizar drivers/CUDA sin haber reiniciado el kernel. **Reinicia el PC** (`reboot`) y vuelve a verificar `nvidia-smi`.
> * **`unsupported GNU version! gcc versions later than ...` al compilar con `nvcc`:** Si tu distribución tiene un `gcc` muy reciente, agrega `-allow-unsupported-compiler` dentro de `NVCCFLAGS` o instala la versión previa de GCC (ej. `gcc-13` / `gcc15` con `-ccbin g++-15`).

---

### 6.2. Paso a paso para compilar y correr todo en local

Puedes indicar opcionalmente la arquitectura (`-arch=sm_XX`) de tu tarjeta NVIDIA para generar código nativo óptimo (si no sabes cuál es, puedes omitir `-arch=sm_XX` y `nvcc` usará su arquitectura por defecto):

| Serie de GPU NVIDIA | Ejemplos | Flag `-arch` recomendado |
| :--- | :--- | :--- |
| **GTX 16xx / RTX 20xx** (Turing) | GTX 1650, GTX 1660 Ti, RTX 2060–2080 | `-arch=sm_75` |
| **RTX 30xx** (Ampere) | RTX 3050, RTX 3060, RTX 3070, RTX 3080, A100 | `-arch=sm_86` *(A100: `sm_80`)* |
| **RTX 40xx** (Ada Lovelace) | RTX 4060, RTX 4070, RTX 4080, RTX 4090 | `-arch=sm_89` |
| **RTX 50xx** (Blackwell) | RTX 5070, RTX 5080, RTX 5090 | `-arch=sm_120` |

Ejecuta en orden desde el directorio `Lab2/`:

```bash
cd Lab2

# 1. IMPORTANTE: Limpiar binarios previos (evita reutilizar objetos viejos compilados sin CUDA)
make clean

# 2. Compilar todo el proyecto y correr la suite de tests CPU + GPU
#    (Cambia sm_75 por la arquitectura de tu GPU, o quita -arch=sm_75 si prefieres el valor por defecto)
make test NVCCFLAGS="-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra"

# 3. Ejecutar demostración (usa data/sample.pgm y exporta el panel Sobel + cpu_gpu_error.dat en results/)
make demo OUTPUT=results

# 4. Ejecutar la matriz completa de benchmarks en GPU (512 a 4096, mínimo 10 repeticiones)
make benchmark OUTPUT=results REPS=10

# 5. Generar las figuras finales (results/sobel_panel.png y results/performance_plots.png)
make plots OUTPUT=results
```

> **Modo solo CPU (máquinas sin GPU NVIDIA):**
> Si un compañero no tiene GPU NVIDIA, igual puede validar la compilación C++ y todas las pruebas de los Roles 1, 2 y 5 corriendo:
> ```bash
> cd Lab2 && make clean && make test-cpu && make test
> ```

---

## 7. Qué Corre en CI (GitHub Actions) vs. Nodo GPU del Clúster DIINF

Siguiendo la **Sección 11 del enunciado**:
1. **En GitHub Actions CI (`.github/workflows/build-lab2.yml` y `docker-lab2.yml`):**
   * Los runners gratuitos de GitHub (`ubuntu-latest`) no poseen una tarjeta gráfica NVIDIA física conectada al hipervisor.
   * El workflow `docker-lab2.yml` construye la imagen Docker basada en `nvidia/cuda:12.4.1-devel-ubuntu22.04`, ejecutando un **smoke build real con `nvcc`** de todos los archivos `.cpp` y `.cu`.
   * Al correr `make test`, el binario ejecuta todos los tests unitarios de `ImageBuffer` (Rol 1) y `Visualizer` (Rol 5), y verifica dinámicamente el estado de los Roles 2 y 3 y la presencia de GPU mediante `Convolution2D::isGpuAvailable()`.
   * Si `cudaGetDeviceCount` detecta `0` dispositivos físicos en el runner de CI, las pruebas que requieren lanzar kernels en hardware se reportan explícitamente como `[SKIPPED - No GPU device available in CI]` sin hacer fallar el pipeline.
 2. **En la partición GPU del clúster DIINF:**
    * `Convolution2D::isGpuAvailable()` retorna `true`; el script `sbatch benchmark-gpu.slurm` compila con `nvcc`, ejecuta `make test`, `make demo`, `make benchmark` y `make plots` bajo Slurm, y deposita todos los resultados en `results/job-<SLURM_JOB_ID>/`.
    * `benchmark_results.dat` agrega las cuatro geometrías requeridas por punto porque el formato acordado no incluye columnas para el bloque. `block_study.dat` conserva cada geometría para blur $s=3$; ambos formatos mantienen las columnas que consume `scripts/plot_results.py`.

### 7.1. Guía de Acceso y Ejecución en el Clúster DIINF (FortiVPN + SSH + Slurm)

Para conectarse desde fuera de la red cableada de la USACH y ejecutar la corrida en los nodos GPU (`xigpu01`/`xigpu02`, NVIDIA A30) del clúster DIINF:

#### 1. Conectarse a la VPN de la USACH (FortiVPN)
* **Tipo:** VPN SSL
* **Gateway remoto:** `acceso.usach.cl`
* **Puerto:** `443`
* **Credenciales:** tu **usuario USACH** *(sin `@usach.cl`)* y tu **contraseña USACH**.

Puedes conectarte usando **FortiClient VPN** (Windows/macOS/Linux GUI) con los parámetros anteriores, o directamente desde terminal en **Linux** con `openfortivpn`:
```bash
# Instalar openfortivpn (según tu distro: apt install openfortivpn / pacman -S openfortivpn)
# Dejar esta terminal abierta mientras trabajas en el clúster:
sudo openfortivpn acceso.usach.cl:443 -u <usuario_usach>
```
*(Si la primera vez solicita validar el certificado TLS, vuelve a ejecutar el comando agregando el parámetro `--trusted-cert <hash>` que indica la consola).*

#### 2. Entrar por SSH al clúster DIINF
Con la VPN activa, abre otra terminal y conéctate usando el **usuario y contraseña SSH asignados para el clúster**:
```bash
ssh <usuario_ssh>@xi.diinf.usach.cl
```
*(Nota: el nodo de login `xi` no tiene GPU física; las GPUs NVIDIA A30 solo están disponibles en los nodos de cómputo `xigpu01` y `xigpu02` al lanzar trabajos con Slurm).*

#### 3. Llevar o actualizar el código con Git
* **Si aún no está clonado en el clúster:**
  ```bash
  git clone -b develop https://github.com/Benjahern/Sistemas-distribuidos-y-paralelos.git
  cd Sistemas-distribuidos-y-paralelos/Lab2
  ```
* **Si ya existe el repositorio en el clúster:**
  ```bash
  cd ~/Sistemas-distribuidos-y-paralelos
  git fetch origin && git checkout develop && git pull origin develop
  cd Lab2
  ```

#### 4. Revisar la cola GPU y lanzar el benchmark con Slurm
```bash
# 1. Confirmar el estado de la partición GPU y si existen reservas activas:
sinfo
squeue -p GPU
scontrol show reservation

# 2. Enviar el trabajo a Slurm (compila nativamente con nvcc para A30, corre test, demo, benchmark y plots):
sbatch benchmark-gpu.slurm

# 3. Monitorear tus trabajos en cola (PD = pendiente, R = corriendo):
squeue -u $USER
squeue -j <JOB_ID> --start

# 4. Cuando termine (desaparece de squeue), verificar estado y revisar logs:
sacct -j <JOB_ID>
cat lab2-gpu-<JOB_ID>.out
cat lab2-gpu-<JOB_ID>.err
cat results/job-<JOB_ID>/cluster_run.log
```

#### 5. Descargar los resultados a tu PC
Con la VPN todavía conectada, desde una terminal en tu máquina local:
```bash
scp -r <usuario_ssh>@xi.diinf.usach.cl:~/Sistemas-distribuidos-y-paralelos/Lab2/results/job-<JOB_ID> ./Lab2/results/
```

#### Registro de Ejecución Final en Clúster DIINF
Los metadatos y salidas oficiales de la corrida final en el clúster DIINF se conservan versionados en `Lab2/resultados/job-1326879/` (y respaldados en `Lab2/resultados/`):

| Campo exigido (Sección 7.1) | Valor registrado en `resultados/job-1326879/cluster_run.log` |
| :--- | :--- |
| **Comando Slurm ejecutado** | `sbatch --reservation=gpu1 benchmark-gpu.slurm` |
| **Partición Slurm (`SLURM_JOB_PARTITION`)** | `GPU` *(reserva `gpu1`, `xi.diinf.usach.cl`)* |
| **Job ID (`SLURM_JOB_ID`)** | `1326879` |
| **Nodo asignado (`HOSTNAME`)** | `xigpu02` (`CUDA_VISIBLE_DEVICES: 0`, `DATE_UTC: 2026-12-07 02:27:25 UTC`) |
| **Modelo de GPU (`lspci` / Gres)** | `NVIDIA Corporation GA100GL [A30 PCIe]` (24 GB HBM2, Ampere `sm_80`) |
| **Versión del Driver NVIDIA** | Kernel module `580.178.04` *(nota: `nvidia-smi` reportó mismatch NVML `580.196` sin afectar CUDA runtime)* |
| **Versión de `nvcc --version`** | `Cuda compilation tools, release 12.1, V12.1.105` (`/usr/local/cuda/bin/nvcc`) |
| **Flags de compilación (`NVCCFLAGS`)** | `-O3 -std=c++17 -arch=sm_80 -Xcompiler -Wall -Xcompiler -Wextra` |
| **Commit Git (`GIT_COMMIT`)** | `d4fd856ad4fb4f5d8adc3e0849dd24af26ee25ff` |
| **Archivos de salida generados** | `benchmark_results.dat`, `block_study.dat`, `cpu_gpu_error.dat`, `sobel_panel.png`, `performance_plots.png`, `cluster_run.log`, `lab2-gpu-1326879.out` |

#### Empaquetado limpio para entrega (incluyendo configuración de CI)
Para generar el archivo comprimido de entrega sin binarios temporales e incluyendo los workflows de GitHub Actions (`.github/workflows/*-lab2.yml`, Sección 14.3), ejecutar desde la raíz del repositorio:
```bash
make -C Lab2 clean
tar -czf lab2_entrega.tar.gz Lab2 .github/workflows/build-lab2.yml .github/workflows/docker-lab2.yml
```


## Referencia CPU del Rol 2

`convolveCpu(k,s)` acepta un puntero a `s*s` coeficientes y un lado impar positivo.
Rechaza punteros nulos y lados inválidos con `std::invalid_argument`; una imagen vacía
produce salida vacía. Conserva la entrada y calcula en `float`, con acumulación serial
en orden de filas y columnas del kernel, sin librerías de filtrado ni OpenMP.
Los kernels box y gaussianos de `ImageBuffer` se reutilizan para blur 3/5/7.
`computeGxGyCpu()` llama dos veces a esta misma API con `SX` y `SY` sin alterar sus
signos. Después se llama a `computeMagnitudeCpu()` para el map de magnitud.
Los buffers se administran mediante `ImageBuffer`/`std::vector` (RAII).

Desde `Lab2/`:

```bash
make test-cpu   # ImageBuffer + referencia Rol 2, sin omitir errores como stubs
make test       # Lo anterior + suite de integración y exportación
make test-cpu BUILD_DIR=build-sanitize CXXFLAGS="-O1 -g -std=c++17 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer"
```

`tests/test_cpu_reference.cpp` comprueba impulso asimétrico, resultado rectangular
calculado a mano, perímetro, blur 3/5/7, kernels mayores que la imagen, identidad y
desplazamiento direccional sobre ruido 8/16/32, signos de ambos escalones,
magnitud, reutilización de objetos, imágenes vacías y argumentos inválidos.
Estas pruebas no dependen del detector de stubs de la suite del Rol 5.
La compilación CUDA con `nvcc` y la equivalencia numérica CPU–GPU fueron validadas en el nodo `xigpu02` (NVIDIA A30) durante el Job `1326879` (`max_abs_err = 1.79e-7 < 1e-4`).
