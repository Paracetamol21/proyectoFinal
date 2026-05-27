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

echo "threads,width,height,histogram_mode,time_histogram,total" > results/histograms.csv

for mode in atomic local
do
    echo "Probando histograma=$mode"

    output=$(./build/omp_optimized "$WIDTH" "$HEIGHT" "$ITER" "$RADIUS" "results/out_hist_${mode}.ppm" "$SCHEDULER" "$CHUNK" "$mode")

    echo "$output"

    time_h=$(echo "$output" | grep "Tiempo histograma" | awk '{print $(NF-1)}')
    time_total=$(echo "$output" | grep "Tiempo total" | awk '{print $(NF-1)}')

    echo "$OMP_NUM_THREADS,$WIDTH,$HEIGHT,$mode,$time_h,$time_total" >> results/histograms.csv
done

echo "Resultados guardados en results/histograms.csv"