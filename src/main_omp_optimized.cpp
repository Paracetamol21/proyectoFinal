#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <string>
#include <array>
#include <iomanip>
#include <omp.h>

struct Pixel {
    uint8_t r, g, b;
};

struct alignas(64) PaddedHistogram {
    std::array<uint64_t, 256> r{};
    std::array<uint64_t, 256> g{};
    std::array<uint64_t, 256> b{};
};

struct SimpleCounter {
    uint64_t value = 0;
};

struct alignas(64) PaddedCounter {
    uint64_t value = 0;
};

using Clock = std::chrono::high_resolution_clock;

double elapsed_seconds(const Clock::time_point& start, const Clock::time_point& end) {
    return std::chrono::duration<double>(end - start).count();
}

Pixel color_from_iter(int iter, int max_iter) {
    if (iter >= max_iter) {
        return {0, 0, 0};
    }

    double t = static_cast<double>(iter) / max_iter;

    uint8_t r = static_cast<uint8_t>(9.0 * (1.0 - t) * t * t * t * 255.0);
    uint8_t g = static_cast<uint8_t>(15.0 * (1.0 - t) * (1.0 - t) * t * t * 255.0);
    uint8_t b = static_cast<uint8_t>(8.5 * (1.0 - t) * (1.0 - t) * (1.0 - t) * t * 255.0);

    return {r, g, b};
}

void save_ppm(const std::string& filename, const std::vector<Pixel>& image, int width, int height) {
    std::ofstream file(filename, std::ios::binary);

    if (!file) {
        std::cerr << "Error: no se pudo crear el archivo " << filename << "\n";
        return;
    }

    file << "P6\n";
    file << width << " " << height << "\n";
    file << "255\n";
    file.write(reinterpret_cast<const char*>(image.data()), image.size() * sizeof(Pixel));

    file.close();
}

std::vector<double> create_gaussian_kernel(int radius, double sigma) {
    int size = 2 * radius + 1;
    std::vector<double> kernel(size * size);

    double sum = 0.0;

    for (int ky = -radius; ky <= radius; ky++) {
        for (int kx = -radius; kx <= radius; kx++) {
            double value = std::exp(-(kx * kx + ky * ky) / (2.0 * sigma * sigma));
            kernel[(ky + radius) * size + (kx + radius)] = value;
            sum += value;
        }
    }

    for (double& value : kernel) {
        value /= sum;
    }

    return kernel;
}

omp_sched_t parse_scheduler(const std::string& scheduler) {
    if (scheduler == "static") {
        return omp_sched_static;
    }

    if (scheduler == "dynamic") {
        return omp_sched_dynamic;
    }

    if (scheduler == "guided") {
        return omp_sched_guided;
    }

    std::cerr << "Scheduler no reconocido. Usando static.\n";
    return omp_sched_static;
}

void generate_mandelbrot_scheduled(
    std::vector<Pixel>& image,
    int width,
    int height,
    int max_iter,
    const std::string& scheduler,
    int chunk_size
) {
    const double x_min = -2.5;
    const double x_max = 1.0;
    const double y_min = -1.0;
    const double y_max = 1.0;

    omp_set_schedule(parse_scheduler(scheduler), chunk_size);

    /*
        schedule(runtime) permite cambiar el scheduler desde los argumentos.

        Ejemplos:
        static 1
        dynamic 8
        guided 16
    */
    #pragma omp parallel for schedule(runtime)
    for (int py = 0; py < height; py++) {
        for (int px = 0; px < width; px++) {
            double x0 = x_min + px * (x_max - x_min) / (width - 1);
            double y0 = y_min + py * (y_max - y_min) / (height - 1);

            double x = 0.0;
            double y = 0.0;

            int iter = 0;

            while ((x * x + y * y <= 4.0) && iter < max_iter) {
                double xtemp = x * x - y * y + x0;
                y = 2.0 * x * y + y0;
                x = xtemp;
                iter++;
            }

            image[py * width + px] = color_from_iter(iter, max_iter);
        }
    }
}

void gaussian_blur_2d_spmd_simd(
    const std::vector<Pixel>& input,
    std::vector<Pixel>& output,
    int width,
    int height,
    int radius
) {
    double sigma = std::max(1.0, radius / 2.0);
    std::vector<double> kernel = create_gaussian_kernel(radius, sigma);

    int kernel_size = 2 * radius + 1;

    /*
        Estructura SPMD:
        Todos los hilos ejecutan el mismo codigo, pero cada uno toma una parte
        diferente de las filas de la imagen.
    */
    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        int total_threads = omp_get_num_threads();

        int y_start = (height * thread_id) / total_threads;
        int y_end = (height * (thread_id + 1)) / total_threads;

        for (int y = y_start; y < y_end; y++) {
            for (int x = 0; x < width; x++) {
                double sum_r = 0.0;
                double sum_g = 0.0;
                double sum_b = 0.0;

                for (int ky = -radius; ky <= radius; ky++) {
                    int yy = std::clamp(y + ky, 0, height - 1);
                    int row_base = yy * width;

                    /*
                        Forzado de vectorizacion en el bucle mas interno.

                        reduction(+:sum_r,sum_g,sum_b) permite que el compilador
                        vectorice las acumulaciones.
                    */
                    #pragma omp simd reduction(+:sum_r, sum_g, sum_b)
                    for (int kx = -radius; kx <= radius; kx++) {
                        int xx_raw = x + kx;
                        int xx = xx_raw < 0 ? 0 : (xx_raw >= width ? width - 1 : xx_raw);

                        double weight = kernel[(ky + radius) * kernel_size + (kx + radius)];

                        const Pixel& p = input[row_base + xx];

                        sum_r += weight * p.r;
                        sum_g += weight * p.g;
                        sum_b += weight * p.b;
                    }
                }

                output[y * width + x] = {
                    static_cast<uint8_t>(std::clamp(sum_r, 0.0, 255.0)),
                    static_cast<uint8_t>(std::clamp(sum_g, 0.0, 255.0)),
                    static_cast<uint8_t>(std::clamp(sum_b, 0.0, 255.0))
                };
            }
        }
    }
}

void histogram_atomic(
    const std::vector<Pixel>& image,
    std::array<uint64_t, 256>& hist_r,
    std::array<uint64_t, 256>& hist_g,
    std::array<uint64_t, 256>& hist_b
) {
    hist_r.fill(0);
    hist_g.fill(0);
    hist_b.fill(0);

    /*
        Esta version usa atomic.
        Es correcta, pero suele ser lenta porque muchos hilos actualizan
        los mismos contadores globales.
    */
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(image.size()); i++) {
        const Pixel& p = image[i];

        #pragma omp atomic
        hist_r[p.r]++;

        #pragma omp atomic
        hist_g[p.g]++;

        #pragma omp atomic
        hist_b[p.b]++;
    }
}

void histogram_local_padded(
    const std::vector<Pixel>& image,
    std::array<uint64_t, 256>& hist_r,
    std::array<uint64_t, 256>& hist_g,
    std::array<uint64_t, 256>& hist_b
) {
    hist_r.fill(0);
    hist_g.fill(0);
    hist_b.fill(0);

    int num_threads = omp_get_max_threads();

    /*
        Cada hilo tiene su propio histograma local.
        alignas(64) ayuda a evitar false sharing.
    */
    std::vector<PaddedHistogram> local_histograms(num_threads);

    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();

        PaddedHistogram& local = local_histograms[thread_id];

        #pragma omp for schedule(static)
        for (long long i = 0; i < static_cast<long long>(image.size()); i++) {
            const Pixel& p = image[i];

            local.r[p.r]++;
            local.g[p.g]++;
            local.b[p.b]++;
        }
    }

    for (int t = 0; t < num_threads; t++) {
        for (int i = 0; i < 256; i++) {
            hist_r[i] += local_histograms[t].r[i];
            hist_g[i] += local_histograms[t].g[i];
            hist_b[i] += local_histograms[t].b[i];
        }
    }
}

void print_histogram_summary(
    const std::array<uint64_t, 256>& hist_r,
    const std::array<uint64_t, 256>& hist_g,
    const std::array<uint64_t, 256>& hist_b
) {
    uint64_t total_r = 0;
    uint64_t total_g = 0;
    uint64_t total_b = 0;

    for (int i = 0; i < 256; i++) {
        total_r += hist_r[i];
        total_g += hist_g[i];
        total_b += hist_b[i];
    }

    std::cout << "Total histograma R: " << total_r << "\n";
    std::cout << "Total histograma G: " << total_g << "\n";
    std::cout << "Total histograma B: " << total_b << "\n";

    std::cout << "Ejemplo hist_r[0]: " << hist_r[0] << "\n";
    std::cout << "Ejemplo hist_r[128]: " << hist_r[128] << "\n";
    std::cout << "Ejemplo hist_r[255]: " << hist_r[255] << "\n";
}

void false_sharing_demo(int iterations) {
    int num_threads = omp_get_max_threads();

    std::vector<SimpleCounter> counters_without_padding(num_threads);
    std::vector<PaddedCounter> counters_with_padding(num_threads);

    auto t0 = Clock::now();

    /*
        Posible false sharing:
        los contadores de distintos hilos pueden quedar cerca en memoria,
        incluso dentro de la misma linea de cache.
    */
    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();

        for (int i = 0; i < iterations; i++) {
            counters_without_padding[thread_id].value++;
        }
    }

    auto t1 = Clock::now();

    /*
        Con padding:
        cada contador se alinea a 64 bytes, que normalmente corresponde
        a una linea de cache.
    */
    #pragma omp parallel
    {
        int thread_id = omp_get_thread_num();

        for (int i = 0; i < iterations; i++) {
            counters_with_padding[thread_id].value++;
        }
    }

    auto t2 = Clock::now();

    volatile uint64_t sink = 0;

    for (const auto& c : counters_without_padding) {
        sink += c.value;
    }

    for (const auto& c : counters_with_padding) {
        sink += c.value;
    }

    std::cout << "Tiempo false sharing sin padding: "
              << elapsed_seconds(t0, t1) << " segundos\n";

    std::cout << "Tiempo false sharing con padding: "
              << elapsed_seconds(t1, t2) << " segundos\n";
}

void print_usage(const char* program_name) {
    std::cout << "Uso:\n";
    std::cout << program_name
              << " ancho alto iteraciones radio salida.ppm scheduler chunk histograma\n\n";

    std::cout << "Ejemplo:\n";
    std::cout << program_name
              << " 1920 1080 1000 5 output.ppm guided 8 local\n\n";

    std::cout << "Schedulers: static, dynamic, guided\n";
    std::cout << "Histograma: atomic, local\n";
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        print_usage(argv[0]);
        return 0;
    }

    int width = argc > 1 ? std::stoi(argv[1]) : 1920;
    int height = argc > 2 ? std::stoi(argv[2]) : 1080;
    int max_iter = argc > 3 ? std::stoi(argv[3]) : 1000;
    int radius = argc > 4 ? std::stoi(argv[4]) : 5;
    std::string output_file = argc > 5 ? argv[5] : "output_optimized.ppm";
    std::string scheduler = argc > 6 ? argv[6] : "static";
    int chunk_size = argc > 7 ? std::stoi(argv[7]) : 1;
    std::string histogram_mode = argc > 8 ? argv[8] : "local";

    std::vector<Pixel> image(width * height);
    std::vector<Pixel> filtered(width * height);

    std::array<uint64_t, 256> hist_r{};
    std::array<uint64_t, 256> hist_g{};
    std::array<uint64_t, 256> hist_b{};

    auto t0 = Clock::now();

    generate_mandelbrot_scheduled(
        image,
        width,
        height,
        max_iter,
        scheduler,
        chunk_size
    );

    auto t1 = Clock::now();

    gaussian_blur_2d_spmd_simd(
        image,
        filtered,
        width,
        height,
        radius
    );

    auto t2 = Clock::now();

    if (histogram_mode == "atomic") {
        histogram_atomic(filtered, hist_r, hist_g, hist_b);
    } else {
        histogram_local_padded(filtered, hist_r, hist_g, hist_b);
    }

    auto t3 = Clock::now();

    save_ppm(output_file, filtered, width, height);

    auto t4 = Clock::now();

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "=== Version OpenMP optimizada ===\n";
    std::cout << "Threads OpenMP: " << omp_get_max_threads() << "\n";
    std::cout << "Resolucion: " << width << "x" << height << "\n";
    std::cout << "Iteraciones Mandelbrot: " << max_iter << "\n";
    std::cout << "Radio del filtro Gaussiano: " << radius << "\n";
    std::cout << "Scheduler Tarea A: " << scheduler << "\n";
    std::cout << "Chunk size: " << chunk_size << "\n";
    std::cout << "Modo histograma: " << histogram_mode << "\n";

    std::cout << "Tiempo Tarea A Mandelbrot: "
              << elapsed_seconds(t0, t1) << " segundos\n";

    std::cout << "Tiempo Tarea B Convolucion SPMD SIMD: "
              << elapsed_seconds(t1, t2) << " segundos\n";

    std::cout << "Tiempo histograma: "
              << elapsed_seconds(t2, t3) << " segundos\n";

    std::cout << "Tiempo guardado imagen: "
              << elapsed_seconds(t3, t4) << " segundos\n";

    std::cout << "Tiempo total: "
              << elapsed_seconds(t0, t4) << " segundos\n";

    std::cout << "Imagen generada: " << output_file << "\n";

    print_histogram_summary(hist_r, hist_g, hist_b);

    std::cout << "\n=== Prueba de false sharing ===\n";
    false_sharing_demo(100000000);

    return 0;
}
