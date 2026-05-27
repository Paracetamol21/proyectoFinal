#!/usr/bin/env bash

set -e

mkdir -p build
mkdir -p results

g++ -O3 -march=native -fopenmp -std=c++17 src/main_omp_optimized.cpp -o build/omp_optimized

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

WIDTH=${WIDTH:-1920}
HEIGHT=${HEIGHT:-1080}
ITER=${ITER:-1000}
RADIUS=${RADIUS:-5}

echo "threads,width,height,iterations,radius,scheduler,chunk,time_mandelbrot,time_convolution,time_histogram,total" > results/schedulers.csv

for scheduler in static dynamic guided
do
    for chunk in 1 2 4 8 16 32 64
    do
        echo "Probando scheduler=$scheduler chunk=$chunk"

        output=$(./build/omp_optimized "$WIDTH" "$HEIGHT" "$ITER" "$RADIUS" "results/out_${scheduler}_${chunk}.ppm" "$scheduler" "$chunk" "local")

        echo "$output"

        time_a=$(echo "$output" | grep "Tiempo Tarea A Mandelbrot" | awk '{print $(NF-1)}')
        time_b=$(echo "$output" | grep "Tiempo Tarea B Convolucion" | awk '{print $(NF-1)}')
        time_h=$(echo "$output" | grep "Tiempo histograma" | awk '{print $(NF-1)}')
        time_total=$(echo "$output" | grep "Tiempo total" | awk '{print $(NF-1)}')

        echo "$OMP_NUM_THREADS,$WIDTH,$HEIGHT,$ITER,$RADIUS,$scheduler,$chunk,$time_a,$time_b,$time_h,$time_total" >> results/schedulers.csv
    done
done

echo "Resultados guardados en results/schedulers.csv"