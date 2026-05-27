#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <string>
#include <omp.h>

struct Pixel {
    uint8_t r, g, b;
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

void generate_mandelbrot_omp(
    std::vector<Pixel>& image,
    int width,
    int height,
    int max_iter
) {
    const double x_min = -2.5;
    const double x_max = 1.0;
    const double y_min = -1.0;
    const double y_max = 1.0;

    /*
        Esta es la linea base paralela generada por IA.

        La modificacion principal respecto al codigo secuencial es:

        #pragma omp parallel for schedule(static)

        Esto divide las filas de la imagen entre varios hilos.
    */
    #pragma omp parallel for schedule(static)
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

void gaussian_blur_2d_omp(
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
        Tambien se paraleliza el filtro por filas.
        Esta sigue siendo una version simple.
    */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double sum_r = 0.0;
            double sum_g = 0.0;
            double sum_b = 0.0;

            for (int ky = -radius; ky <= radius; ky++) {
                int yy = std::clamp(y + ky, 0, height - 1);

                for (int kx = -radius; kx <= radius; kx++) {
                    int xx = std::clamp(x + kx, 0, width - 1);

                    double weight = kernel[(ky + radius) * kernel_size + (kx + radius)];

                    const Pixel& p = input[yy * width + xx];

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

int main(int argc, char** argv) {
    int width = argc > 1 ? std::stoi(argv[1]) : 1920;
    int height = argc > 2 ? std::stoi(argv[2]) : 1080;
    int max_iter = argc > 3 ? std::stoi(argv[3]) : 1000;
    int radius = argc > 4 ? std::stoi(argv[4]) : 5;
    std::string output_file = argc > 5 ? argv[5] : "output_omp_ai_baseline.ppm";

    std::vector<Pixel> image(width * height);
    std::vector<Pixel> filtered(width * height);

    auto t0 = Clock::now();

    generate_mandelbrot_omp(image, width, height, max_iter);

    auto t1 = Clock::now();

    gaussian_blur_2d_omp(image, filtered, width, height, radius);

    auto t2 = Clock::now();

    save_ppm(output_file, filtered, width, height);

    auto t3 = Clock::now();

    std::cout << "=== Linea base paralela IA con OpenMP ===\n";
    std::cout << "Threads OpenMP: " << omp_get_max_threads() << "\n";
    std::cout << "Resolucion: " << width << "x" << height << "\n";
    std::cout << "Iteraciones Mandelbrot: " << max_iter << "\n";
    std::cout << "Radio del filtro Gaussiano: " << radius << "\n";
    std::cout << "Tiempo Tarea A Mandelbrot: " << elapsed_seconds(t0, t1) << " segundos\n";
    std::cout << "Tiempo Tarea B Convolucion: " << elapsed_seconds(t1, t2) << " segundos\n";
    std::cout << "Tiempo guardado imagen: " << elapsed_seconds(t2, t3) << " segundos\n";
    std::cout << "Tiempo total: " << elapsed_seconds(t0, t3) << " segundos\n";
    std::cout << "Imagen generada: " << output_file << "\n";

    return 0;
}