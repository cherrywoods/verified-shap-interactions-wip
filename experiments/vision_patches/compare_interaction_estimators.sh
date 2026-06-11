#!/bin/bash
# Compare our certified interaction-index bounds against shapiq's exact reference
# values and sampling estimators on MNIST patch superfeatures. Mirrors
# compare_to_exactshap.sh.
#
# For each index (SII, STII) this runs the exact interaction index (shapiq), our
# certified branch-and-bound bounds, and shapiq sampling estimators over a range
# of budgets and seeds.
#
# Usage: compare_interaction_estimators.sh [SAMPLE] [OUTPUT] [SHAP_VARIANT] [ORDER] [BATCH_SIZE] [NETWORK] [NUM_PATCHES]
HERE="$(dirname "$0")"
MNIST_SAMPLE="${1-43}"
MNIST_OUTPUT="${2-4}"
SHAP_VARIANT="${3-mean-baseline}"
ORDER="${4-2}"
BATCH_SIZE="${5-1024}"
NETWORK="${6-experiments/resources/mnist-cnn.eqx}"
NUM_PATCHES="${7-4}"
network_name="$(basename "${NETWORK%.*}")"

TIMEOUT=900
NUM_SAMPLES="100,250,500,1000,2000"
SEEDS="0 1 2 3 4"
INDICES=(sii stii)

if [ -z ${TIMESTAMP+x} ]; then
  TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
fi
EXPERIMENT_DIR="$HERE/output/compare_interaction_estimators/${network_name}_${SHAP_VARIANT}_order${ORDER}_${TIMESTAMP}"

for index in "${INDICES[@]}"; do
  base_args=(
    --model "$NETWORK" --num-patches "$NUM_PATCHES"
    --input "$MNIST_SAMPLE" --output-feature "$MNIST_OUTPUT"
    --shap-variant "$SHAP_VARIANT" --bound-method "$index"
    --interaction-order "$ORDER"
  )
  if [ "$index" = "sii" ]; then
    ESTIMATORS=(SHAPIQ SVARMIQ KernelSHAPIQ PermutationSampling)
  else
    ESTIMATORS=(SHAPIQ SVARMIQ PermutationSampling)
  fi

  printf "\n\n=== %s patches / %s : exact reference ===\n" "$NUM_PATCHES" "$index"
  python -m experiments.vision_patches.exact_interactions "${base_args[@]}" \
    --out "${EXPERIMENT_DIR}/exact/${index}" --silent

  printf "\n\n=== %s patches / %s : certified bounds (BaB) ===\n" "$NUM_PATCHES" "$index"
  python -m experiments.vision_patches.bound "${base_args[@]}" \
    --bound-options "batch_size=$BATCH_SIZE" \
    --out "${EXPERIMENT_DIR}/bab/${index}" --timeout "$TIMEOUT" --silent

  for estimator in "${ESTIMATORS[@]}"; do
    printf "\n\n=== %s patches / %s : estimator %s ===\n" "$NUM_PATCHES" "$index" "$estimator"
    python -m experiments.vision_patches.estimate_interactions "${base_args[@]}" \
      --interaction-estimator "$estimator" \
      --num-samples "$NUM_SAMPLES" --seeds $SEEDS --timeout "$TIMEOUT" --silent \
      --out "${EXPERIMENT_DIR}/estimate/${estimator}/${index}"
  done
done

printf "Experiment complete.\n"
