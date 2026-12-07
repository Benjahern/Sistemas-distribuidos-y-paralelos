#include "Convolution2D.h"
#include "ImageBuffer.h"
#include "Metrics.h"
#include "Sobel.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// Las mismas tolerancias que se documentan en el README.
constexpr float ATOL = 1e-4f;
constexpr double RTOL = 1e-4;
constexpr int variantes[] = {
    Convolution2D::VARIANT_NAIVE,
    Convolution2D::VARIANT_SHARED
};

template <typename Error, typename Operacion>
void verificarExcepcion(Operacion operacion, const char* caso) {
    try {
        operacion();
    } catch (const Error&) {
        return;
    }

    throw std::runtime_error(std::string(caso) + ": no se rechazo la llamada");
}

void testErrorMaximo() {
    const ImageBuffer cpu(2, 3, 0.5f);
    ImageBuffer gpu = cpu;
    gpu(0, 1) = 0.75f;
    gpu(1, 2) = 1.0f;
    Metrics metricas;
    metricas.setComparisonBuffers(cpu, gpu);

    // El error mayor es negativo antes de tomar el valor absoluto.
    if (Metrics::maxAbsDiffCpuGpu(cpu, gpu) != 0.5f ||
        metricas.maxAbsDiffCpuGpu() != 0.5f) {
        throw std::runtime_error("Metrics: el error maximo conocido debe ser 0.5");
    }

    verificarExcepcion<std::invalid_argument>([&] {
        Metrics::maxAbsDiffCpuGpu(cpu, ImageBuffer(3, 2, 0.5f));
    }, "Metrics: imagenes de igual tamaño pero distinta forma");

    gpu(0, 0) = std::numeric_limits<float>::quiet_NaN();
    if (!std::isinf(Metrics::maxAbsDiffCpuGpu(cpu, gpu))) {
        throw std::runtime_error("Metrics: NaN debe producir un error infinito");
    }
}

void verificarImagen(
    const ImageBuffer& esperada,
    const ImageBuffer& salida,
    const std::string& caso
) {
    const float error = Metrics::maxAbsDiffCpuGpu(esperada, salida);
    if (!(error <= ATOL)) {
        throw std::runtime_error(caso + ": error absoluto maximo " + std::to_string(error));
    }
}

void testConvolucion() {
    const auto tamanos = ImageBuffer::standardSizes(false);
    std::size_t i = 0;

    while (i < tamanos.size()) {
        const std::size_t n = tamanos[i];
        Convolution2D conv(ImageBuffer::createRandom(n, n, 42u));

        int s = 3;
        while (s <= 7) {
            const auto k = ImageBuffer::makeGaussianKernel(s);
            conv.convolveCpu(k.data(), s);

            std::size_t v = 0;
            while (v < 2) {
                conv.convolveGpu(k.data(), s, variantes[v]);
                verificarImagen(conv.outputCpu(), conv.outputGpu(),
                    "Convolucion: imagen " + std::to_string(n) + "x" + std::to_string(n) +
                    ", s=" + std::to_string(s) + ", variante=" + std::to_string(variantes[v]));
                ++v;
            }
            s += 2;
        }
        ++i;
    }
}

void testPerimetro() {
    // La ultima fila y columna de bloques quedan incompletas con un bloque 8x4.
    const std::size_t alto = 17;
    const std::size_t ancho = 33;
    const ImageBuffer unos(alto, ancho, 1.0f);
    const auto k = ImageBuffer::makeBoxKernel(3);
    Convolution2D conv(unos);
    ImageBuffer esperada(alto, ancho, 1.0f);

    // Con zero-padding quedan 4 vecinos validos en una esquina y 6 en el resto del borde.
    std::size_t i = 0;
    while (i < alto) {
        const int filas = (i == 0 || i == alto - 1) ? 2 : 3;
        std::size_t j = 0;
        while (j < ancho) {
            const int columnas = (j == 0 || j == ancho - 1) ? 2 : 3;
            esperada(i, j) = (filas * columnas) / 9.0f;
            ++j;
        }
        ++i;
    }

    std::size_t v = 0;
    while (v < 2) {
        conv.convolveGpu(k.data(), 3, variantes[v], dim3(8, 4));
        verificarImagen(esperada, conv.outputGpu(),
            "Zero-padding: bloque 8x4, variante=" + std::to_string(variantes[v]));
        ++v;
    }

    conv.convolveGpu(k.data(), 3);
    verificarImagen(esperada, conv.outputGpu(), "Zero-padding: lanzamiento por defecto");
}

void testLanzamientoInvalido() {
    const ImageBuffer img(5, 7, 1.0f);
    Convolution2D conv(img);
    const auto k = ImageBuffer::makeBoxKernel(7);
    const int shared = Convolution2D::VARIANT_SHARED;
    conv.convolveCpu(k.data(), 7);
    conv.convolveGpu(k.data(), 7);

    verificarExcepcion<std::invalid_argument>([&] {
        conv.convolveGpu(nullptr, 7);
    }, "Convolucion: kernel nulo");
    verificarExcepcion<std::invalid_argument>([&] {
        conv.convolveGpu(k.data(), 4);
    }, "Convolucion: lado no soportado");
    verificarExcepcion<std::invalid_argument>([&] {
        conv.convolveGpu(k.data(), 7, -1);
    }, "Convolucion: variante invalida");
    verificarExcepcion<std::invalid_argument>([&] {
        conv.convolveGpu(k.data(), 7, shared, dim3(0, 4));
    }, "Convolucion: bloque con ancho cero");
    verificarExcepcion<std::invalid_argument>([&] {
        conv.convolveGpu(k.data(), 7, shared, dim3(8, 4, 2));
    }, "Convolucion: bloque 3D");
    verificarExcepcion<std::invalid_argument>([&] {
        conv.convolveGpu(k.data(), 7, shared, dim3(64, 64));
    }, "Convolucion: demasiados hilos por bloque");

    // Un lanzamiento rechazado conserva la ultima salida valida.
    verificarImagen(conv.outputCpu(), conv.outputGpu(), "Convolucion despues de un error");
}

void testSobel() {
    // La imagen supera los 1024 bloques de 256 hilos que lanza el map.
    const ImageBuffer img = ImageBuffer::createRandom(513, 515, 2026u);
    Sobel sobel(img);
    sobel.computeGxGyCpu();
    sobel.computeMagnitudeCpu();

    std::size_t v = 0;
    while (v < 2) {
        sobel.computeGxGyGpu(variantes[v]);
        sobel.computeMagnitudeGpu();

        // Revisamos los gradientes con signo, porque G por si sola no detecta si se invierten.
        const std::string variante = ", variante=" + std::to_string(variantes[v]);
        verificarImagen(sobel.gxCpu(), sobel.gxGpu(), "Sobel Gx" + variante);
        verificarImagen(sobel.gyCpu(), sobel.gyGpu(), "Sobel Gy" + variante);
        verificarImagen(sobel.magnitudeCpu(), sobel.magnitudeGpu(), "Sobel G" + variante);

        // El ultimo pixel se procesa en la segunda vuelta del while del kernel.
        const std::size_t fila = img.height() - 1;
        const std::size_t col = img.width() - 1;
        const float x = sobel.gxGpu()(fila, col);
        const float y = sobel.gyGpu()(fila, col);
        const float esperada = std::sqrt(x * x + y * y);
        if (!(std::fabs(sobel.magnitudeGpu()(fila, col) - esperada) <= ATOL)) {
            throw std::runtime_error("Sobel: magnitud del ultimo pixel" + variante);
        }
        ++v;
    }
}

void testReduccion() {
    // Hay mas valores que hilos en la grilla, y la segunda pasada de shared
    // tambien tiene mas sumas parciales que hilos en su unico bloque.
    const ImageBuffer magnitud = ImageBuffer::createRandom(513, 515, 99u);
    const Metrics metricas(magnitud);
    double sumaCpu = 0.0;
    std::size_t i = 0;

    while (i < magnitud.size()) {
        sumaCpu += magnitud.data()[i];
        ++i;
    }

    const float sumaShared = metricas.sumMagnitude(Metrics::METHOD_SHARED_REDUCTION);
    const float sumaAtomic = metricas.sumMagnitude(Metrics::METHOD_ATOMIC_ADD);

    // Comparar tambien con CPU evita aceptar dos sumas iguales pero incorrectas.
    if (!(std::fabs(sumaShared - sumaCpu) <= RTOL * sumaCpu &&
          std::fabs(sumaAtomic - sumaCpu) <= RTOL * sumaCpu &&
          std::fabs(sumaShared - sumaAtomic) <= RTOL * std::fabs(sumaShared))) {
        throw std::runtime_error("Suma de magnitudes: CPU=" + std::to_string(sumaCpu) +
            ", shared=" + std::to_string(sumaShared) + ", atomicAdd=" + std::to_string(sumaAtomic));
    }
}

} // namespace

int main() {
    try {
        testErrorMaximo();
        verificarExcepcion<std::invalid_argument>([] {
            Metrics::sumMagnitude(ImageBuffer(1, 1, 1.0f), -1);
        }, "Metrics: metodo de reduccion invalido");

        if (!Convolution2D::isGpuAvailable()) {
#if !defined(__CUDACC__)
            verificarExcepcion<std::runtime_error>([] {
                Sobel(ImageBuffer(1, 1, 1.0f)).computeMagnitudeGpu();
            }, "Sobel: magnitud sin compilar con CUDA");
#endif
            std::cout << "[PASS] Rol 3: metricas en host.\n";
            std::cout << "[SKIP] Rol 3: pruebas de kernels requieren CUDA y una GPU disponible.\n";
            return 0;
        }

        testConvolucion();
        testPerimetro();
        testLanzamientoInvalido();
        testSobel();
        testReduccion();
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] Rol 3: " << error.what() << '\n';
        return 1;
    }

    std::cout << "[PASS] Rol 3: metricas, convolucion naive/shared, perimetro, lanzamientos, Sobel y reducciones CUDA.\n";
    return 0;
}
