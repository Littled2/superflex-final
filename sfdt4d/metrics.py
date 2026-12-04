import json
import os
from glob import glob

import numpy as np
import torch
import trimesh
from scipy.spatial import KDTree

from sfdt4d.consistent import ConsistentSQOptimization, PredictionHandler, kabsch
from sfdt4d.dt4d import read_anime, inside_outside_points, TrackedPoints


def chamfer_and_f_score(true_points, fitted_points):
    """
    Computer Chamfer distance and F-score between the point clouds

    """

    F_SCORE_DISTANCE = 0.01

    # Compute the nearest neighbours of true and fitted points
    true_to_fitted, _ = KDTree(fitted_points).query(true_points)
    fitted_to_true, _ = KDTree(true_points).query(fitted_points)

    # Compute precision and recall
    precision = (fitted_to_true <= F_SCORE_DISTANCE).mean()
    recall = (true_to_fitted <= F_SCORE_DISTANCE).mean()

    # Compute chamfer distance & F-score
    chamfer_dist = float(0.5 * (true_to_fitted.mean() + fitted_to_true.mean()))
    f_score = float(2 * precision * recall / (precision + recall + 1e-6))

    return {
        "chamfer_l1": chamfer_dist,
        "f_score": f_score
    }


def rotation_angle_degrees(rotation):
    """
    Compute the rotation angle in degrees
    
    """

    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))))


@torch.no_grad()
def iou_and_stability(handler, surface_points, volume, occupancy, normalisation, labels, device):
    """
    Compute the IoU and stability for a prediction and its points

    """

    # Build the optimiser
    optimiser = ConsistentSQOptimization(handler, surface_points, volume, occupancy, normalisation, device=device)

    # Compute the signed distances for the points
    distances = optimiser.sdf_batch(optimiser.points.transpose(1, 2).contiguous())[0]  # (primitives, points)
    distances[~optimiser.exist_mask[0]] = float("inf")
    n_volume = optimiser.M_points_iou
    fitted_inside = distances[:, :n_volume].min(0).values <= 0
    true_inside = optimiser.occupancies[0]
    iou = (fitted_inside & true_inside).sum() / (fitted_inside | true_inside).sum().clamp(min=1)
    closest = distances[:, n_volume:].argmin(0)
    owner = torch.as_tensor(labels, dtype=torch.long, device=closest.device)
    return {"iou": float(iou), "label_stability": float((closest == owner).float().mean())}


def rotation_jitter(previous, current, previous_points, current_points, labels):
    """
    

    """

    angles = []

    # Define the existing primitives
    exists = np.asarray(current.exist[0]).reshape(-1) > 0.5

    for primitive in np.flatnonzero(exists):

        # Find the points for this primitive
        own = np.flatnonzero(labels == primitive)

        # Skip is sub 30 points
        if len(own) < 30:
            continue

        # Compute the rotation of the points
        points_rotation, _, _ = kabsch(previous_points[own], current_points[own])

        # Compute the rotation of the primitive
        primitive_rotation = current.rotation[0, primitive] @ previous.rotation[0, primitive].T

        # Compute angle
        rotation_angle = rotation_angle_degrees(primitive_rotation @ points_rotation.T)

        angles.append(rotation_angle)

    return float(np.mean(angles))


def position_jitter(previous, current, previous_points, current_points, labels, size):
    """
    Position version of rotation_jitter: per primitive, how far its centre ends up from where it
    would be if it had moved rigidly with its own surface points, as a % of the animal's size

    """

    errors = []

    # Define the existing primitives
    exists = np.asarray(current.exist[0]).reshape(-1) > 0.5

    for primitive in np.flatnonzero(exists):

        # Find the points for this primitive
        own = np.flatnonzero(labels == primitive)

        # Skip is sub 30 points
        if len(own) < 30:
            continue

        # How its points moved (the same Kabsch fit rotation_jitter uses), applied to its old centre
        points_rotation, points_translation, _ = kabsch(previous_points[own], current_points[own])
        expected = points_rotation @ np.asarray(previous.translation[0, primitive]) + points_translation

        errors.append(np.linalg.norm(np.asarray(current.translation[0, primitive]) - expected) / size)

    return 100.0 * float(np.mean(errors))


def bend_vectors(handler, size):
    """
    Each primitive's bending as one vector: per axis, strength * (cos direction, sin direction),
    with strength scaled by the animal's size. Avoids fake jumps in direction when nearly straight

    """

    bending = np.asarray(handler.bending[0]).reshape(-1, 3, 2)
    strength, direction = bending[..., 0] * size, bending[..., 1]
    return np.stack([strength * np.cos(direction), strength * np.sin(direction)], axis=-1).reshape(len(bending), 6)


def bending_jitter(before, now, after, size):
    """
    Per primitive, the size of the frame-to-frame change in bending's own change (second difference)
    over three consecutive frames. 0 = bending changes steadily

    """

    exists = np.flatnonzero(np.asarray(now.exist[0]).reshape(-1) > 0.5)
    b0, b1, b2 = (bend_vectors(handler, size)[exists] for handler in (before, now, after))
    return float(np.mean(np.linalg.norm(b2 - 2 * b1 + b0, axis=1)))


def summarise(per_frame):
    """
    Returns summary metrics across all frames

    """

    HIGHER_IS_BETTER = {
        "chamfer_l1": False,
        "f_score": True,
        "iou": True,
        "label_stability": True,
        "rotation_jitter": False,
        "position_jitter": False,
        "bending_jitter": False
    }

    summary = {}

    later = {frame: scores for frame, scores in per_frame.items() if frame != 0}

    for name, higher_is_better in HIGHER_IS_BETTER.items():
        values = {frame: scores[name] for frame, scores in later.items() if name in scores}
        if not values:
            continue
        worst = (min if higher_is_better else max)(values, key=values.get)
        summary[f"{name}_mean"] = float(np.mean(list(values.values())))
        summary[f"{name}_worst"] = float(values[worst])
        summary[f"{name}_worst_frame"] = int(worst)
    return summary



def evaluate_run(run_folder, device="cpu", mesh_resolution=100, true_samples=100_000, seal_voxels=3):
    """
    Scores a run and writes results to a JSON file

    """

    # Load metadata for this run
    metadata = json.load(open(os.path.join(run_folder, "run_meta.json")))

    # Load the animation file
    animation = read_anime(metadata["anime"])
    faces = animation.faces

    # Load the tracked points and normalisation params
    saved = np.load(os.path.join(run_folder, "samples.npz"))
    tracked_points = TrackedPoints(saved["face_idx"], saved["bary"])

    # Load normalisation parameters
    centre, size = np.asarray(metadata["norm_translation"], np.float32), np.float32(metadata["norm_scale"])
    normalisation = (centre, size)
    normalise = lambda points: (points - centre) / size

    # Load labels
    labels = np.load(os.path.join(run_folder, "labels.npy"))

    def frame_labels(frame):
        """
        Load per-frame labels (if they were saved for this run), otherwise return basic labels

        """

        path = os.path.join(run_folder, f"labels_{frame:04d}.npy")
        if os.path.exists(path):
            return np.load(path)
        else:
            return labels
    
    # Load individual frame files
    paths = sorted(glob(os.path.join(run_folder, "frame_*.npz")))
    frames = [int(os.path.basename(path)[6:-4]) for path in paths]    

    print(f"Evaluating {run_folder} - {len(frames)} frames")

    per_frame, handlers, surface_points = {}, {}, {}

    # For each frame, compute metrics
    for frame, path in zip(frames, paths):

        # Build prediction handler
        handler = PredictionHandler.from_npz(path)

        # Compute the true and fitted meshes and surfaces
        vertices = animation.frame(frame)
        points = tracked_points.points(vertices, faces)
        true_mesh = trimesh.Trimesh(vertices, faces, process=False)
        fitted_mesh = handler.get_mesh(0, resolution=mesh_resolution, colors=False)
        true_surface, _ = trimesh.sample.sample_surface(true_mesh, true_samples, seed=100_000 + frame)
        fitted_surface, _ = trimesh.sample.sample_surface(fitted_mesh, true_samples, seed=200_000 + frame)

        # Compute Chamfer distance and F-score
        scores = chamfer_and_f_score(normalise(true_surface.astype(np.float64)), normalise(fitted_surface.astype(np.float64)))

        # ompute IoU and Stability scores
        volume, occupancy = inside_outside_points(vertices, faces, seed=300_000 + frame, seal_voxels=seal_voxels)
        scores.update(iou_and_stability(handler, points, volume, occupancy, normalisation, frame_labels(frame), device))
        
        # Record scores for this frame
        per_frame[frame], handlers[frame], surface_points[frame] = scores, handler, points

        print(f"Frame: {frame} - Chamfer: {scores['chamfer_l1']:.3f}, F-score: {scores['f_score']:.3f}, IoU: {scores['iou']:.3f}, Stability: {scores['label_stability']:.3f}")


    # Compute rotation and position jitter between frames
    for previous, current in zip(frames[:-1], frames[1:]):
        per_frame[current]["rotation_jitter"] = rotation_jitter(handlers[previous], handlers[current], surface_points[previous], surface_points[current], labels)
        per_frame[current]["position_jitter"] = position_jitter(handlers[previous], handlers[current], surface_points[previous], surface_points[current], labels, size)

    # Compute bending jitter over each three consecutive frames
    for before, now, after in zip(frames[:-2], frames[1:-1], frames[2:]):
        per_frame[now]["bending_jitter"] = bending_jitter(handlers[before], handlers[now], handlers[after], size)

    # Summarise, and record compactness (primitives in use; fixed from frame 0)
    summary = summarise(per_frame)
    summary["n_primitives"] = int((np.asarray(handlers[frames[0]].exist[0]).reshape(-1) > 0.5).sum())

    # Output results to file
    result = {
        "run": os.path.abspath(run_folder),
        "seal_voxels": seal_voxels,
        "summary": summary,
        "per_frame": per_frame
    }

    JSON_PATH = os.path.join(run_folder, 'metrics.json')

    # Save to JSON file
    json.dump(result, open(JSON_PATH, "w"), indent=2)

    print(f"Saved metrics to: {JSON_PATH}")

    return result
