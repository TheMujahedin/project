#!/bin/bash
set -e

HP_DIR="hpatches"
MIR_DIR="../mirflickr"
SPLIT_FILE="/mnt/c/Users/Thanos/Desktop/Thanos/Downloads/split.txt"
OUT_DIR="exp_results"

mkdir -p "$OUT_DIR"

echo "=========================================================="
echo "ΜΕΡΟΣ Α: Validation Tuning (C, rho, tau, T_max)"
echo "=========================================================="

# 1. Επίδραση του C in {20, 50, 100}
for C_VAL in 20 50 100; do
    echo "[Validation] Exact | D=5000 | C=$C_VAL"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D 5000 -set validation -exact \
        -C $C_VAL -rho 0.8 -tau 3.0 -T 2000 -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/val_exact_C${C_VAL}.txt"
done

# 2. Επίδραση του rho in {0.7, 0.8, 0.9}
for RHO_VAL in 0.7 0.8 0.9; do
    echo "[Validation] Exact | D=5000 | rho=$RHO_VAL"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D 5000 -set validation -exact \
        -C 50 -rho $RHO_VAL -tau 3.0 -T 2000 -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/val_exact_rho${RHO_VAL}.txt"
done

# 3. Επίδραση του tau in {2.0, 3.0, 5.0}
for TAU_VAL in 2.0 3.0 5.0; do
    echo "[Validation] Exact | D=5000 | tau=$TAU_VAL"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D 5000 -set validation -exact \
        -C 50 -rho 0.8 -tau $TAU_VAL -T 2000 -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/val_exact_tau${TAU_VAL}.txt"
done

# 4. Επίδραση του T_max in {500, 1000, 2000}
for T_VAL in 500 1000 2000; do
    echo "[Validation] Exact | D=5000 | T=$T_VAL"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D 5000 -set validation -exact \
        -C 50 -rho 0.8 -tau 3.0 -T $T_VAL -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/val_exact_T${T_VAL}.txt"
done

echo "=========================================================="
echo "ΜΕΡΟΣ Β: Test Set - Και οι 5 μέθοδοι για D in {1000, 5000, 10000, 25000}"
echo "=========================================================="

BEST_C=50
BEST_RHO=0.8
BEST_TAU=3.0
BEST_T=2000

for D_VAL in 1000 5000 10000 25000; do
    K_CLUSTERS=$(python3 -c "import math; print(max(16, int(math.sqrt($D_VAL + 115))))")

    echo "[Test D=$D_VAL] Exact Search"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D $D_VAL -set test -exact \
        -C $BEST_C -rho $BEST_RHO -tau $BEST_TAU -T $BEST_T -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/test_exact_D${D_VAL}.txt"

    echo "[Test D=$D_VAL] LSH"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D $D_VAL -set test -lsh -k 4 -L 5 -w 0.05 \
        -C $BEST_C -rho $BEST_RHO -tau $BEST_TAU -T $BEST_T -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/test_lsh_D${D_VAL}.txt"

    echo "[Test D=$D_VAL] Hypercube"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D $D_VAL -set test -hypercube -kproj 10 -w 0.05 -M 1500 -probes 30 \
        -C $BEST_C -rho $BEST_RHO -tau $BEST_TAU -T $BEST_T -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/test_hypercube_D${D_VAL}.txt"

    echo "[Test D=$D_VAL] IVFFlat (kclusters=$K_CLUSTERS)"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D $D_VAL -set test -ivfflat -kclusters $K_CLUSTERS -nprobe 8 \
        -C $BEST_C -rho $BEST_RHO -tau $BEST_TAU -T $BEST_T -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/test_ivfflat_D${D_VAL}.txt"

    echo "[Test D=$D_VAL] IVFPQ (kclusters=$K_CLUSTERS)"
    ./verify -hp "$HP_DIR" -mir "$MIR_DIR" -split "$SPLIT_FILE" \
        -vocab 256 -S 500 -D $D_VAL -set test -ivfpq -kclusters $K_CLUSTERS -nprobe 8 -M 16 -nbits 8 \
        -C $BEST_C -rho $BEST_RHO -tau $BEST_TAU -T $BEST_T -p 0.99 -adaptive 1 \
        -seed 1 -o "$OUT_DIR/test_ivfpq_D${D_VAL}.txt"
done

echo "Όλα τα πειράματα ολοκληρώθηκαν! Αποτελέσματα στον φάκελο $OUT_DIR/"