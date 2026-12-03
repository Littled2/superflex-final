import numpy as np
import torch
import json
import os
from glob import glob
import random
import time


from superflex.optimization import SuperQOptimization
from superflex.utils.predictions_handler import PredictionHandler
from sfdt4d.metrics import evaluate_run
from sfdt4d.consistent import (ConsistentSQOptimization, PredictionHandler, load_model, get_predictions,
                               single_handler, run_stage, evaluate, surface_labels,
                               transfer_by_procrustes)
from sfdt4d.dt4d import read_anime, sample_tracked_points, inside_outside_points, normalisation_from





def average_shape(run_path):
    """
    Compute the average shape of each primative (from the first frame) over every frame

    Specifically averages: size, roundness & taper

    """

    avg_keys = ("scale", "exponents", "tapering")

    handlers = []


    # Get the .npz files from run_folder in order
    sorted_paths = sorted(glob(os.path.join(run_path, "frame_*.npz")))

    # Load the files
    for path in sorted_paths:
        handlers.append(PredictionHandler.from_npz(path))

    output_dict = {}

    # Compute & record averages
    for key in avg_keys:

        to_average = []

        for handler in handlers:
            to_average.append(np.asarray(getattr(handler, key)[0]))

        output_dict[key] = np.mean(to_average, axis=0)

    return output_dict




def save_frame(out_folder, frame, handler):
    handler.save_npz(os.path.join(out_folder, f"frame_{frame:04d}.npz"))



def fit_animation(animation, animation_path, tracked_points, normalisation, out_folder, start_handler, shape_free,
                  pose_anchor_weight, seal_voxels, steps_frame_0, steps_pose_only, steps_all, pose_learning_rate_boost,
                  frame_step, reg_handler_keys, reg_pose, reg_deformation, reg_shape, reg_base_learning_rate,
                  averaged_shape=None, on_frame=None, device="cpu", seed=42):
    
    os.makedirs(out_folder, exist_ok=True)
    faces, start_time = animation.faces, time.time()
    
    #first frame
    vertices = animation.frame(0)
    surface_points = tracked_points.points(vertices, faces)

    #process points
    handler = single_handler(start_handler, 0, surface_points, "frame_0", reg_handler_keys)
    if averaged_shape is not None:
        for key, value in averaged_shape.items():
            getattr(handler, key)[0] = value
    
    #fill out point cloud, mark each point as either inside or outside shape
    points, in_out = inside_outside_points(vertices, faces, seed=seed, seal_voxels=seal_voxels)

    optimiser = ConsistentSQOptimization(handler, surface_points, points, in_out, normalisation, reg_shape=reg_shape, fix_shape=averaged_shape is not None, device=device)
    #run some optimization
    run_stage(optimiser, reg_pose + reg_deformation + reg_shape, steps_frame_0, reg_base_learning_rate, tag="frame 0")

    report = {0: evaluate(optimiser)}

    optimiser.update_handler()
    labels = surface_labels(optimiser)

    frame_0_shape = {
        "raw_scale": optimiser.raw_scale.detach().clone(),
        "raw_exponents": optimiser.raw_exponents.detach().clone()
    }

    # If per-frame hook to mutate handler, labels and frame_0_shape (for splitting)
    if on_frame is not None:
        on_frame(0, optimiser, handler, labels, None if shape_free else frame_0_shape,
                 surface_points, None, points, in_out)

    save_frame(out_folder, 0, handler)
    np.save(os.path.join(out_folder, "labels.npy"), labels)
    print(f"frame 0: iou {report[0]['iou']:.3f}, {int((np.asarray(handler.exist[0]) > 0.5).sum())} primitives")

    #later frames
    frames = list(range(frame_step, animation.n_frames, frame_step))
    if frames and frames[-1] != animation.n_frames - 1:
        frames.append(animation.n_frames - 1)
    previous_points = surface_points
    for frame in frames:
        vertices = animation.frame(frame)
        surface_points = tracked_points.points(vertices, faces)
        handler = single_handler(handler, 0, surface_points, f"frame_{frame}", reg_handler_keys)
        transfer_by_procrustes(handler, labels, previous_points, surface_points)
        points, in_out = inside_outside_points(vertices, faces, seed=seed, seal_voxels=seal_voxels)
        optimiser = ConsistentSQOptimization(handler, surface_points, points, in_out, normalisation,
                                             labels=labels, fix_shape=not shape_free,
                                             shape=None if shape_free else frame_0_shape,
                                             reg_shape=reg_shape,
                                             pose_anchor_weight=pose_anchor_weight, device=device)
        run_stage(optimiser, reg_pose, steps_pose_only, reg_base_learning_rate,
                  learning_rate_multiplier={name: pose_learning_rate_boost for name in reg_pose}, tag=f"{frame} pose")
        run_stage(optimiser, reg_pose + reg_deformation + reg_shape, steps_all, reg_base_learning_rate, tag=f"{frame} all")
        report[frame] = evaluate(optimiser)
        optimiser.update_handler()

        # Run handler to change handler, labels & frame_0_shape (for splitting)
        if on_frame is not None:
            on_frame(frame, optimiser, handler, labels, None if shape_free else frame_0_shape,
                     surface_points, previous_points, points, in_out)

        save_frame(out_folder, frame, handler)
        print(f"frame {frame}: iou {report[frame]['iou']:.3f}")
        previous_points = surface_points

    #saving files
    np.savez(os.path.join(out_folder, "samples.npz"), face_idx=tracked_points.face_idx, bary=tracked_points.coordinates)
    
    metadata = {
        "anime": os.path.abspath(animation_path),
        "seed": seed,
        "norm_translation": np.asarray(normalisation[0]).tolist(), "norm_scale": float(normalisation[1]),
        "frames": [0] + frames,
        "shape_free": shape_free,
        "pose_anchor_weight": pose_anchor_weight
    }

    json.dump(metadata, open(os.path.join(out_folder, "run_meta.json"), "w"), indent=2)
    json.dump({"frames": report, "seconds_total": time.time() - start_time},
              open(os.path.join(out_folder, "report.json"), "w"), indent=2)
    print(f"done -> {out_folder}  ({time.time() - start_time:.0f}s)")


def set_seeds(s=42):
    np.random.seed(s)
    torch.manual_seed(s)
    random.seed(s)


def run_experiment(animation_path, checkpoint_folder, output_folder, use_average_shape=True, use_norm_and_reg=True, pose_anchor_weight=10.0,
                   seal_voxels=3, steps_frame_0=1000, steps_pose_only=200, steps_all=500, pose_learning_rate_boost=5.0, frame_step=1,
                   reg_handler_keys=None, reg_pose=None, reg_deformation=None, reg_shape=None,
                   reg_base_learning_rate=None, on_frame=None, seed=42, device="cpu"):
    """
    Performs a full run of our temporal consistency method for a set of parameters
    
    """

    set_seeds(seed)

    anime_file = read_anime(animation_path)
    tracked_points = sample_tracked_points(anime_file.frame(0), anime_file.faces, device=device, seed=seed)
    first_points = tracked_points.points(anime_file.frame(0), anime_file.faces)
    norm_center = normalisation_from(first_points)
    primitive_translated_to_input = get_predictions(load_model(checkpoint_folder, device), first_points, device)


    # Define long dict of args used for all fit_animation calls
    fit_animation_kwargs = dict(
        seal_voxels=seal_voxels,
        steps_frame_0=steps_frame_0,
        steps_pose_only=steps_pose_only,
        steps_all=steps_all,
        pose_learning_rate_boost=pose_learning_rate_boost,
        frame_step=frame_step,
        seed=seed,
        device=device,
        reg_handler_keys=reg_handler_keys,
        reg_pose=reg_pose,
        reg_deformation=reg_deformation,
        reg_shape=reg_shape,
        reg_base_learning_rate=reg_base_learning_rate
    )

    if use_average_shape:

        #now run with avg
        free_average_output_directory = os.path.join(output_folder, "shape_free")

        #get averages
        fit_animation(anime_file, animation_path, tracked_points, norm_center, free_average_output_directory, primitive_translated_to_input, shape_free=True, pose_anchor_weight=0.0, **fit_animation_kwargs)

        torch._dynamo.reset() # Makes second pass run in a second process

        set_seeds(seed)

        start = PredictionHandler.from_npz(os.path.join(free_average_output_directory, "frame_0000.npz"))

        #run with averaged shapes
        averaged = average_shape(free_average_output_directory)

        fit_animation(anime_file, animation_path, tracked_points, norm_center, output_folder, start, shape_free=False, pose_anchor_weight=pose_anchor_weight, averaged_shape=averaged, on_frame=on_frame, **fit_animation_kwargs)
    
    else:

        fit_animation(anime_file, animation_path, tracked_points, norm_center, output_folder, primitive_translated_to_input, shape_free=False, pose_anchor_weight=pose_anchor_weight, on_frame=on_frame, **fit_animation_kwargs)


    # Evaluate this run & output
    results = evaluate_run(output_folder, device=device, seal_voxels=seal_voxels)

    return results



if __name__ == "__main__":


    # --- settings ---------------------------------------------------------------
    ANIMATION_PATH = "data/DT4D/animals/duck_fly/duck_fly.anime"
    OUTPUT_FOLDER = "results/duck_fly"
    CHECKPOINT_FOLDER = "checkpoints/superflex"   # SuperFlex's ckpt.pt + config.yaml
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    USE_AVERAGE_SHAPE = True          # Nyana's average shape (pass 1 + average); False = frame 0's shape
    USE_NORM_AND_REG = True
    POSE_ANCHOR_WEIGHT = 10.0
    STEPS_FRAME_0 = 1000          # refinement steps on frame 0
    STEPS_POSE_ONLY = 200         # pose-only steps on each later frame
    STEPS_ALL = 500               # then steps on everything that is not fixed, on each later frame
    POSE_LEARNING_RATE_BOOST = 5.0  # learning-rate multiplier for the pose-only steps
    SEAL_VOXELS = 3               # voxels used to close gaps in the mesh before filling
    FRAME_STEP = 1                # fit every frame
    SEED = 0


    REG_HANDLER_KEYS = ["assign_matrix", "scale", "rotation", "translation", "exponents", "exist", "tapering", "bending"]             
    REG_POSE = ("translation", "raw_rotation")
    REG_DEFORMATION = ("raw_tapering", "raw_bending")
    REG_SHAPE = ("raw_scale", "raw_exponents")
    REG_BASE_LEARNING_RATE = {"raw_scale": 2e-2, "raw_exponents": 1e-2, "raw_tapering": 7e-3, "raw_bending": 6e-3}


    # Perform a full run with these parameters
    run_experiment(ANIMATION_PATH, CHECKPOINT_FOLDER, OUTPUT_FOLDER, use_average_shape=USE_AVERAGE_SHAPE, use_norm_and_reg=USE_NORM_AND_REG,
                   pose_anchor_weight=POSE_ANCHOR_WEIGHT, seal_voxels=SEAL_VOXELS, steps_frame_0=STEPS_FRAME_0, steps_pose_only=STEPS_POSE_ONLY,
                   steps_all=STEPS_ALL, pose_learning_rate_boost=POSE_LEARNING_RATE_BOOST, frame_step=FRAME_STEP, reg_handler_keys=REG_HANDLER_KEYS,
                   reg_pose=REG_POSE, reg_deformation=REG_DEFORMATION, reg_shape=REG_SHAPE, reg_base_learning_rate=REG_BASE_LEARNING_RATE,
                   seed=SEED, device=DEVICE)