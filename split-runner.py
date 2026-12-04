import torch
from runner import run_experiment
from sfdt4d.split_tracker import SplitMergeTracker


if __name__ == "__main__":

    # ================ Runner settings ===========================
    ANIMATION_PATH = "data/DT4D/animals/duck_fly/duck_fly.anime"
    OUTPUT_FOLDER = "results/duck_fly_split"
    CHECKPOINT_FOLDER = "checkpoints/superflex"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    USE_AVERAGE_SHAPE = True
    POSE_ANCHOR_WEIGHT = 10.0
    STEPS_FRAME_0 = 1000
    STEPS_POSE_ONLY = 200
    STEPS_ALL = 500
    POSE_LEARNING_RATE_BOOST = 5.0
    SEAL_VOXELS = 3
    FRAME_STEP = 1
    SEED = 0

    REG_HANDLER_KEYS = ["assign_matrix", "scale", "rotation", "translation", "exponents", "exist", "tapering", "bending"]
    REG_POSE = ("translation", "raw_rotation")
    REG_DEFORMATION = ("raw_tapering", "raw_bending")
    REG_SHAPE = ("raw_scale", "raw_exponents")
    REG_BASE_LEARNING_RATE = {"raw_scale": 2e-2, "raw_exponents": 1e-2, "raw_tapering": 7e-3, "raw_bending": 6e-3}

    split_merge_tracker = SplitMergeTracker(OUTPUT_FOLDER, REG_HANDLER_KEYS, REG_POSE, REG_DEFORMATION, REG_SHAPE,
                                REG_BASE_LEARNING_RATE, steps_all=STEPS_ALL, pose_anchor_weight=POSE_ANCHOR_WEIGHT)

    run_experiment(ANIMATION_PATH, CHECKPOINT_FOLDER, OUTPUT_FOLDER, use_average_shape=USE_AVERAGE_SHAPE,
                   pose_anchor_weight=POSE_ANCHOR_WEIGHT, seal_voxels=SEAL_VOXELS, steps_frame_0=STEPS_FRAME_0,
                   steps_pose_only=STEPS_POSE_ONLY, steps_all=STEPS_ALL, pose_learning_rate_boost=POSE_LEARNING_RATE_BOOST,
                   frame_step=FRAME_STEP, reg_handler_keys=REG_HANDLER_KEYS, reg_pose=REG_POSE,
                   reg_deformation=REG_DEFORMATION, reg_shape=REG_SHAPE, reg_base_learning_rate=REG_BASE_LEARNING_RATE,
                   on_frame=split_merge_tracker, seed=SEED, device=DEVICE)