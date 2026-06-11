#!/bin/bash
# Bound interaction indices (Möbius transform, Shapley Interaction Index,
# Shapley-Taylor Interaction Index) on MNIST patch superfeatures.
#
# Mirrors compute_bounds.sh, but sweeps the interaction indices instead of (only)
# SHAP values. Patch grids are kept small, as interaction indices bound all
# coalitions up to the given order (so the number of targets grows with the
# number of patches).
#
# Usage: interaction_indices.sh [SAMPLE] [OUTPUT] [SHAP_VARIANT] [ORDER] [BATCH_SIZE] [NETWORK] [MIN_PATCHES] [MAX_PATCHES]
HERE="$(dirname "$0")"
MNIST_SAMPLE="${1-43}"
MNIST_OUTPUT="${2-4}"
SHAP_VARIANT="${3-mean-baseline}"
ORDER="${4-2}"
BATCH_SIZE="${5-1024}"
NETWORK="${6-experiments/resources/mnist-cnn.eqx}"
MIN_PATCHES="${7-4}"
MAX_PATCHES="${8-5}"
network_name="$(basename "${NETWORK%.*}")"

TIMEOUT=900
BAB_WARMUP_TIMEOUT=300  # 5min for downloading data and JAX compilation
INDICES=(moebius sii stii)

if [ -z ${TIMESTAMP+x} ]; then
  TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
fi
EXPERIMENT_DIR="$HERE/output/interaction_indices/${network_name}_${SHAP_VARIANT}_order${ORDER}_${TIMESTAMP}"

for index in "${INDICES[@]}"; do
  for num_patches in $(seq "${MIN_PATCHES}" "${MAX_PATCHES}"); do
    printf "\n\nWarmup: %s, %s patches...\n" "${index}" "${num_patches}"
    OUT_DIR="${EXPERIMENT_DIR}/warmup/${index}/${num_patches}_patches"
    mkdir -p "$OUT_DIR"
    python -m experiments.vision_patches.bound \
      --model "${NETWORK}" --num-patches "${num_patches}" \
      --input "${MNIST_SAMPLE}" --output-feature "${MNIST_OUTPUT}" \
      --shap-variant "${SHAP_VARIANT}" \
      --bound-method "${index}" --interaction-order "${ORDER}" \
      --bound-options "batch_size=$BATCH_SIZE" \
      --out "$OUT_DIR" --max-iters 2 --timeout "$BAB_WARMUP_TIMEOUT"
    sleep 5s

    printf "\n\nRunning %s, %s patches...\n" "${index}" "${num_patches}"
    OUT_DIR="${EXPERIMENT_DIR}/${index}/${num_patches}_patches"
    mkdir -p "$OUT_DIR"
    python -m experiments.vision_patches.bound \
      --model "${NETWORK}" --num-patches "${num_patches}" \
      --input "${MNIST_SAMPLE}" --output-feature "${MNIST_OUTPUT}" \
      --shap-variant "${SHAP_VARIANT}" \
      --bound-method "${index}" --interaction-order "${ORDER}" \
      --bound-options "batch_size=$BATCH_SIZE" \
      --out "$OUT_DIR" --timeout "$TIMEOUT" --silent
    sleep 5s
  done
done

printf "Experiment complete.\n"
