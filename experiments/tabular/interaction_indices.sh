#!/bin/bash
# Bound interaction indices (Möbius transform, Shapley Interaction Index,
# Shapley-Taylor Interaction Index) on tabular MLPs.
#
# Mirrors network_size_experiment.sh / compare_heuristics.sh, but sweeps the
# interaction indices instead of (only) SHAP values. Networks are restricted to
# small input dimensions, as interaction indices bound all coalitions up to the
# given order (so the number of targets grows with the input dimension).
#
# Usage: interaction_indices.sh [SHAP_VARIANT] [ORDER]
HERE="$(dirname "$0")"
SHAP_VARIANT="${1-mean-baseline}"
ORDER="${2-2}"

TIMEOUT=600  # seconds
BAB_WARMUP_TIMEOUT=300  # 5min for downloading data and JAX compilation
BATCH_SIZE=1024

# Small-input networks, suitable for interaction indices of order <= ORDER.
NETWORKS=(
  "corrgroups10-mlp-32x2.eqx"
  "corrgroups20-mlp-32x2.eqx"
  "mushroom-mlp-8x1.eqx"
  "german-mlp-8x1.eqx"
)
INDICES=(moebius sii stii)

if [ -z ${TIMESTAMP+x} ]; then
  TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
fi
EXPERIMENT_DIR="$HERE/output/interaction_indices/${SHAP_VARIANT}_order${ORDER}_${TIMESTAMP}"

for network in "${NETWORKS[@]}"; do
  network_name="$(basename "${network%.*}")"
  for index in "${INDICES[@]}"; do
    printf "\n\nWarmup: %s on %s...\n" "${index}" "${network}"
    OUT_DIR="${EXPERIMENT_DIR}/warmup/${index}/${network_name}"
    mkdir -p "$OUT_DIR"
    python -m experiments.tabular.bound \
      --model "experiments/resources/${network}" \
      --input 0 --output-feature 0 \
      --shap-variant "${SHAP_VARIANT}" \
      --bound-method "${index}" \
      --interaction-order "${ORDER}" \
      --bound-options "batch_size=$BATCH_SIZE" \
      --out "$OUT_DIR" --max-iters 2 \
      --timeout "$BAB_WARMUP_TIMEOUT"
    sleep 5s

    printf "\n\nRunning %s on %s...\n" "${index}" "${network}"
    OUT_DIR="${EXPERIMENT_DIR}/${index}/${network_name}"
    mkdir -p "$OUT_DIR"
    python -m experiments.tabular.bound \
      --model "experiments/resources/${network}" \
      --input 0 --output-feature 0 \
      --shap-variant "${SHAP_VARIANT}" \
      --bound-method "${index}" \
      --interaction-order "${ORDER}" \
      --bound-options "batch_size=$BATCH_SIZE" \
      --out "$OUT_DIR" \
      --timeout "$TIMEOUT" --silent
    sleep 5s
  done
done

printf "Experiment complete.\n"
