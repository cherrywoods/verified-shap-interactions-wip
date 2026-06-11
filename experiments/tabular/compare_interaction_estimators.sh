#!/bin/bash
# Compare our certified interaction-index bounds against shapiq's exact reference
# values and sampling estimators on tabular MLPs. Mirrors compare_estimators.sh.
#
# For each network and index (SII, STII) this runs:
#   * the exact interaction index (shapiq ExactComputer) as the reference,
#   * our certified branch-and-bound bounds,
#   * shapiq sampling estimators over a range of budgets and seeds.
#
# Usage: compare_interaction_estimators.sh [SHAP_VARIANT] [ORDER]
HERE="$(dirname "$0")"
SHAP_VARIANT="${1-mean-baseline}"
ORDER="${2-2}"

TIMEOUT=600
BATCH_SIZE=1024
NUM_SAMPLES="100,250,500,1000,2000"
SEEDS="0 1 2 3 4"

# Small-input networks (interaction indices bound all coalitions up to ORDER).
NETWORKS=(
  "corrgroups10-mlp-32x2.eqx"
  "corrgroups20-mlp-32x2.eqx"
  "mushroom-mlp-8x1.eqx"
  "german-mlp-8x1.eqx"
)
INDICES=(sii stii)  # indices with shapiq sampling estimators

if [ -z ${TIMESTAMP+x} ]; then
  TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
fi
EXPERIMENT_DIR="$HERE/output/compare_interaction_estimators/${SHAP_VARIANT}_order${ORDER}_${TIMESTAMP}"

for network in "${NETWORKS[@]}"; do
  network_name="$(basename "${network%.*}")"
  model="experiments/resources/${network}"
  for index in "${INDICES[@]}"; do
    base_args=(
      --model "$model" --input 0 --output-feature 0
      --shap-variant "$SHAP_VARIANT" --bound-method "$index"
      --interaction-order "$ORDER"
    )
    # KernelSHAPIQ supports SII but not STII.
    if [ "$index" = "sii" ]; then
      ESTIMATORS=(SHAPIQ SVARMIQ KernelSHAPIQ PermutationSampling)
    else
      ESTIMATORS=(SHAPIQ SVARMIQ PermutationSampling)
    fi

    printf "\n\n=== %s / %s : exact reference ===\n" "$network_name" "$index"
    python -m experiments.tabular.exact_interactions "${base_args[@]}" \
      --out "${EXPERIMENT_DIR}/exact/${index}/${network_name}" --silent

    printf "\n\n=== %s / %s : certified bounds (BaB) ===\n" "$network_name" "$index"
    python -m experiments.tabular.bound "${base_args[@]}" \
      --bound-options "batch_size=$BATCH_SIZE" \
      --out "${EXPERIMENT_DIR}/bab/${index}/${network_name}" \
      --timeout "$TIMEOUT" --silent

    for estimator in "${ESTIMATORS[@]}"; do
      printf "\n\n=== %s / %s : estimator %s ===\n" "$network_name" "$index" "$estimator"
      python -m experiments.tabular.estimate_interactions "${base_args[@]}" \
        --interaction-estimator "$estimator" \
        --num-samples "$NUM_SAMPLES" --seeds $SEEDS \
        --timeout "$TIMEOUT" --silent \
        --out "${EXPERIMENT_DIR}/estimate/${estimator}/${index}/${network_name}"
    done
  done
done

printf "Experiment complete.\n"
