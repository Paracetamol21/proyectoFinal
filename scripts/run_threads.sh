#!/usr/bin/env bash

set -e

mkdir -p build
mkdir -p results

g++ -O3 -march=native -fopenmp -std=c++17 src/main_omp_optimized.cpp -o build/omp_optimized

LOGICAL_CORES=$(nproc)
MAX_THREADS=$((LOGICAL_CORES * 2))

WIDTH=${WIDTH:-1280}
HEIGHT=${HEIGHT:-720}
ITER=${ITER:-500}
RADIUS=${RADIUS:-3}
SCHEDULER=${SCHEDULER:-guided}
CHUNK=${CHUNK:-8}

echo "threads,width,height,iterations,radius,scheduler,chunk,time_mandelbrot,time_convolution,time_histogram,total" > results/threads.csv

for threads in $(seq 1 $MAX_THREADS)
do
    export OMP_NUM_THREADS=$threads

    echo "Probando con $threads hilos"

    output=$(./build/omp_optimized "$WIDTH" "$HEIGHT" "$ITER" "$RADIUS" "results/out_threads_${threads}.ppm" "$SCHEDULER" "$CHUNK" "local")

    echo "$output"

    time_a=$(echo "$output" | grep "Tiempo Tarea A Mandelbrot" | awk '{print $(NF-1)}')
    time_b=$(echo "$output" | grep "Tiempo Tarea B Convolucion" | awk '{print $(NF-1)}')
    time_h=$(echo "$output" | grep "Tiempo histograma" | awk '{print $(NF-1)}')
    time_total=$(echo "$output" | grep "Tiempo total" | awk '{print $(NF-1)}')

    echo "$threads,$WIDTH,$HEIGHT,$ITER,$RADIUS,$SCHEDULER,$CHUNK,$time_a,$time_b,$time_h,$time_total" >> results/threads.csv
done

echo "Resultados guardados en results/threads.csv"
