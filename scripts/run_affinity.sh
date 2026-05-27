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
SCHEDULER=${SCHEDULER:-guided}
CHUNK=${CHUNK:-8}

echo "threads,proc_bind,places,time_mandelbrot,time_convolution,time_histogram,total" > results/affinity.csv

for bind in false true close spread
do
    for places in cores threads
    do
        export OMP_PROC_BIND=$bind
        export OMP_PLACES=$places

        echo "Probando OMP_PROC_BIND=$bind OMP_PLACES=$places"

        output=$(./build/omp_optimized "$WIDTH" "$HEIGHT" "$ITER" "$RADIUS" "results/out_affinity_${bind}_${places}.ppm" "$SCHEDULER" "$CHUNK" "local")

        echo "$output"

        time_a=$(echo "$output" | grep "Tiempo Tarea A Mandelbrot" | awk '{print $(NF-1)}')
        time_b=$(echo "$output" | grep "Tiempo Tarea B Convolucion" | awk '{print $(NF-1)}')
        time_h=$(echo "$output" | grep "Tiempo histograma" | awk '{print $(NF-1)}')
        time_total=$(echo "$output" | grep "Tiempo total" | awk '{print $(NF-1)}')

        echo "$OMP_NUM_THREADS,$bind,$places,$time_a,$time_b,$time_h,$time_total" >> results/affinity.csv
    done
done

echo "Resultados guardados en results/affinity.csv"