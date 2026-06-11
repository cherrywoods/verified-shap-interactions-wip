# Copyright 2025 David Boetius
from pathlib import Path

from ..interaction_experiment import run_estimate_interactions
from .argument_parser import VisionPatchesCmdArgs

local_output_dir = Path(__file__).parent / "output"


if __name__ == "__main__":
    args = (
        VisionPatchesCmdArgs()
        .model_args()
        .dataset_args()
        .segmentation_args()
        .feature_args()
        .interaction_args()
        .bound_method_args()
        .interaction_estimator_args()
        .estimator_args()
        .shap_variant_args()
        .timeout_args()
        .logger_args()
        .out_args()
        .parse_args()
    )
    run_estimate_interactions(args, local_output_dir)
