#!/bin/bash
HERE="$(dirname "$0")"
SHAP_VARIANT="${1-marginal}"

TIMEOUT=600
BAB_WARMUP_TIMEOUT=300 # 5min for downloading data and JAX compilation

BATCH_SIZE=4096
# Sorted by effective input dimension
NETWORKS=(
  "mushroom-mlp-8x1.eqx"
  "mushroom-mlp-8x1-tanh.eqx"
  "mushroom-mlp-8x1-swish.eqx"
  # "mushroom-resnet-22x3-relu.eqx"
)

if [ -z ${TIMESTAMP+x} ]; then
  TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
fi
EXPERIMENT_DIR="$HERE/output/extra_architectures/${SHAP_VARIANT}_${TIMESTAMP}"

for network in "${NETWORKS[@]}"; do
  network_filename=$(basename "$network")
  network_name="${network_filename%.*}"

  printf "\n\nRunning Warmup for Branch and Bound on ${network}...\n"

  OUT_DIR="${EXPERIMENT_DIR}/warmup/BaB/${network_name}"
  mkdir -p "$OUT_DIR"
  python -m experiments.tabular.bound \
    --model "experiments/resources/${network}" \
    --input 0 --output-feature 0 \
    --shap-variant "${SHAP_VARIANT}" \
    --bound-method "bab" \
    --bound-options "batch_size=$BATCH_SIZE" \
    --out "$OUT_DIR" \
    --max-iters 2 \
    --timeout "$BAB_WARMUP_TIMEOUT"

  sleep 15s
  printf "\n\nRunning Branch and Bound on ${network}...\n"

  for i in {1..5}; do # repeat runtime measurements five times
    OUT_DIR="${EXPERIMENT_DIR}/BaB/${network_name}/repeatition_${i}"
    mkdir -p "$OUT_DIR"
    python -m experiments.tabular.bound \
      --model "experiments/resources/${network}" \
      --input 0 --output-feature 0 \
      --shap-variant "${SHAP_VARIANT}" \
      --bound-method "bab" \
      --bound-options "batch_size=$BATCH_SIZE" \
      --out "$OUT_DIR" \
      --timeout "$TIMEOUT" \
      --silent
    sleep 15s
  done
done

printf "Experiment complete.\n"
