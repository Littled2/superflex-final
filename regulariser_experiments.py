"""Regularisation experiments, kept separate from the final method.

Runs the experiment grid from the evelyne-regularisation branch (E0-E4, plus the averaged-shape
runs) through runner.run_experiment. Nothing in runner.py or sfdt4d/ is changed: before calling
run_experiment, this file swaps three of runner's names for experiment versions:

    runner.ConsistentSQOptimization  -> ExperimentSQOptimization (the options below)
    runner.run_stage                 -> run_stage, the same loop plus the "longest axis" bending mask
    runner.transfer_by_procrustes    -> a no-op, only for the warm-start baseline (procrustes=False)

With the default SETTINGS the experiment optimiser behaves exactly like ConsistentSQOptimization.

Usage (from the repo root):
    python regulariser_experiments.py --list
    python regulariser_experiments.py pass1 <animation.anime> <pass-1 folder> --start prediction.npz
    python regulariser_experiments.py <experiment> <animation.anime> <output folder> --start prediction.npz [--pass1 <pass-1 folder>]

--start loads a saved frame-0 network prediction instead of calling the network, so every
experiment on an animation starts from identical primitives. Without it, the prediction used is
saved as start_prediction.npz in the output folder.
--pass1: averaged experiments then run pass 2 only, from that shared pass 1 (pass 1 is the same for
every averaged experiment from the same start, so it is fitted once per animation).

Settings (what each experiment can change)
  shape          "fixed" | "soft" | "free"   size and roundness on later frames
  shape_pull     weight of the soft pull towards frame 0's size and roundness (shape="soft")
  taper          "fixed" | "free" | "off"    taper on later frames ("off" = never applied, frame 0 too)
  bend           "free" | "longest_axis" | "fixed" | "off"
  label_weight   weight of the label loss (0 = off)
  procrustes     move each primitive with its own points before fitting a frame
  bend_penalty_previous / bend_penalty_frame_0 / bend_penalty_l1
                 keep taper and bending near the previous frame's / frame 0's (squared),
                 or penalise the change from the previous frame (L1)
"Later frames" means the frames where runner holds the shape fixed: every frame after frame 0
in a single-pass run, and pass 2 of an averaged-shape run. Pass 1 of an averaged-shape run is
always free, as on evelyne-regularisation.

Not included: the independent per-frame baseline (it has no primitive correspondence, so it
needs its own fitting loop and evaluator) and Edward's unsealed inside/outside points.
"""
import argparse
import json
import os

import numpy as np
import torch

import runner
from sfdt4d.consistent import ConsistentSQOptimization, PredictionHandler
from superflex.optimization import SuperQOptimization

# --- the final method's settings (as in runner.py's __main__ block) ---------------------
RUN_DEFAULTS = dict(use_average_shape=True, pose_anchor_weight=10.0, seal_voxels=3, steps_frame_0=1000,
                    steps_pose_only=200, steps_all=500, pose_learning_rate_boost=5.0, frame_step=1, seed=0)
HANDLER_KEYS = ["assign_matrix", "scale", "rotation", "translation", "exponents", "exist", "tapering", "bending"]
POSE = ("translation", "raw_rotation")
DEFORMATION = ("raw_tapering", "raw_bending")
SHAPE = ("raw_scale", "raw_exponents")
BASE_LEARNING_RATE = {"raw_scale": 2e-2, "raw_exponents": 1e-2, "raw_tapering": 7e-3, "raw_bending": 6e-3}

# --- experiment settings; these defaults are the final method ------------------------------
SETTINGS = dict(shape="fixed", shape_pull=10.0, taper="fixed", bend="free", label_weight=1.0, procrustes=True,
                bend_penalty_previous=0.0, bend_penalty_frame_0=0.0, bend_penalty_l1=0.0)

# --- the experiments ----------------------------------------------------------------------
# Each entry: changes to RUN_DEFAULTS ("run") and to SETTINGS ("settings").
# The grid (E1-E3) runs WITH the averaged shape, as the final method does: every experiment's
# pass 2 starts from the same shared pass 1 (run it once with "pass1", then give --pass1).
# On these runs "later frames" are pass 2's, so e.g. shape="free" lets size and roundness move
# away from the average, and taper/bend "off" switch the deformation off in pass 2.
# Three single-pass controls (shape fixed to frame 0's fit, no averaging): the two baselines and
# the regularisation without averaging (the "what does averaging add" ablation).
AVERAGED = {"use_average_shape": True, "pose_anchor_weight": 0.0}
SINGLE_PASS = {"use_average_shape": False, "pose_anchor_weight": 0.0}
EDWARD = {"taper": "free", "bend": "free"}          # Edward's method: size and roundness fixed, taper and bending free
BEST_E2 = {"taper": "fixed", "bend": "free"}        # best E2 setting on evelyne-regularisation
SINGLE_AXIS = {"taper": "fixed", "bend": "longest_axis"}   # top E2 setting in the 2 Dec batch (within noise)
COMBINATIONS = [   # (name, pose anchor weight, bending penalties); leave-one-out of the triple = the pairs
    ("pose10_dx1", 10.0, {"bend_penalty_frame_0": 1.0}),
    ("pose10_dx10", 10.0, {"bend_penalty_frame_0": 10.0}),
    ("pose10_dtemp10", 10.0, {"bend_penalty_previous": 10.0}),
    ("dx1_dtemp10", 0.0, {"bend_penalty_frame_0": 1.0, "bend_penalty_previous": 10.0}),
    ("pose10_dx1_dtemp10", 10.0, {"bend_penalty_frame_0": 1.0, "bend_penalty_previous": 10.0}),
]
# Tuned regularisation settings, chosen on the 3 tuning animations (REGULARISER_EXPERIMENTS.md, section 11).
# Used unchanged by m_reg and m_avg_reg.
FINAL = {"pose_anchor_weight": 10.0, "settings": dict(SINGLE_AXIS)}   # chosen 2 Dec: single-axis bending + anchor 10 (= e3s_pose10)


def averaged(run=None, **settings):
    return {"run": {**AVERAGED, **(run or {})}, "settings": settings}


def single_pass(run=None, **settings):
    return {"run": {**SINGLE_PASS, **(run or {})}, "settings": settings}


EXPERIMENTS = {
    # single-pass controls
    "e0_b1_initial": single_pass(shape="free", taper="free", bend="free", label_weight=0.0, procrustes=False),
    "e0_b3_current": single_pass(**EDWARD),
    "single_pose10": single_pass({"pose_anchor_weight": 10.0}, **BEST_E2),
    # E1: size and roundness on pass 2's later frames (fixed to the average = e2_ton_bfull's shape setting)
    "e1_intr_none": averaged(**EDWARD, shape="free"),
    **{f"e1_intr_soft{w}": averaged(**EDWARD, shape="soft", shape_pull=float(w)) for w in (1, 10, 100)},
    # E2: taper {free, off, fixed} x bending {free, longest axis, off, fixed}
    **{f"e2_t{tn}_b{bn}": averaged(taper=t, bend=b)
       for tn, t in (("on", "free"), ("off", "off"), ("frz", "fixed"))
       for bn, b in (("full", "free"), ("single", "longest_axis"), ("off", "off"), ("frz", "fixed"))},
    # E3: each soft regulariser alone, on top of the best E2 setting (e3_pose10 = the final method)
    "e3_base": averaged(**BEST_E2),
    **{f"e3_pose{w}": averaged({"pose_anchor_weight": float(w)}, **BEST_E2) for w in ("0.1", "1", "10", "30", "100")},
    **{f"e3_dtemp{w}": averaged(**BEST_E2, bend_penalty_previous=float(w)) for w in ("0.1", "1", "10")},
    **{f"e3_dx{w}": averaged(**BEST_E2, bend_penalty_frame_0=float(w)) for w in ("0.1", "1", "10")},
    **{f"e3_l1d{w}": averaged(**BEST_E2, bend_penalty_l1=float(w)) for w in ("0.1", "1", "10")},
    # Follow-up A (2 Dec): E2's top setting was single-axis bending, so the E3 sweep is repeated on top of it
    "e3s_base": averaged(**SINGLE_AXIS),
    **{f"e3s_pose{w}": averaged({"pose_anchor_weight": float(w)}, **SINGLE_AXIS) for w in ("0.1", "1", "10", "30", "100")},
    **{f"e3s_dtemp{w}": averaged(**SINGLE_AXIS, bend_penalty_previous=float(w)) for w in ("0.1", "1", "10")},
    **{f"e3s_dx{w}": averaged(**SINGLE_AXIS, bend_penalty_frame_0=float(w)) for w in ("0.1", "1", "10")},
    **{f"e3s_l1d{w}": averaged(**SINGLE_AXIS, bend_penalty_l1=float(w)) for w in ("0.1", "1", "10")},
    # Follow-up B (2 Dec): more than one soft regulariser helped, so test them together, plus leave-one-out.
    # c_* on bending free, cs_* on single-axis bending
    **{f"{prefix}_{name}": averaged({"pose_anchor_weight": pose}, **bend, **penalties)
       for prefix, bend in (("c", BEST_E2), ("cs", SINGLE_AXIS))
       for name, pose, penalties in COMBINATIONS},
    # Evaluation methods (2x2 ablation), all with the tuned settings in FINAL; no re-tuning per method
    "m_baseline": single_pass(**EDWARD),                                                      # = e0_b3_current
    "m_avg": averaged(**EDWARD),                                                              # = e2_ton_bfull
    "m_reg": single_pass({"pose_anchor_weight": FINAL["pose_anchor_weight"]}, **FINAL["settings"]),
    "m_avg_reg": averaged({"pose_anchor_weight": FINAL["pose_anchor_weight"]}, **FINAL["settings"]),
}

AXIS_TO_BEND_CHANNEL = {0: 1, 1: 2, 2: 0}   # bending channels are ordered (z, x, y)


def bend_channel_for_longest_axis(scale):
    """(primitives, 3) world sizes -> the bending channel that bends each primitive along its longest axis."""
    return np.array([AXIS_TO_BEND_CHANNEL[int(axis)] for axis in np.argmax(scale, axis=-1)], dtype=np.int64)


class ExperimentSQOptimization(ConsistentSQOptimization):
    """ConsistentSQOptimization with the experiment options. Built by runner.fit_animation."""

    settings = dict(SETTINGS)
    frame_0 = {}    # frame 0's taper/bending and bending axes, recorded in update_handler

    def __init__(self, handler, surface_points, volume_points, occupancy, normalisation, labels=None,
                 label_weight=1.0, fix_shape=False, shape=None, pose_anchor_weight=0.0, reg_shape=None, device="cuda"):
        s = self.settings
        self.is_frame_0 = labels is None
        held = not self.is_frame_0 and fix_shape      # a later frame of a pass that holds the shape
        reference_shape = shape
        if held and s["shape"] != "fixed":
            shape = None                              # free / soft: start from the previous frame's size
        super().__init__(handler, surface_points, volume_points, occupancy, normalisation, labels=labels,
                         label_weight=label_weight if self.is_frame_0 else s["label_weight"],
                         fix_shape=fix_shape, shape=shape, pose_anchor_weight=pose_anchor_weight,
                         reg_shape=reg_shape, device=device)

        frozen = set(self.frozen)
        if held:
            frozen = set()
            if s["shape"] == "fixed":
                frozen |= set(reg_shape)
            if s["taper"] == "fixed":
                frozen.add("raw_tapering")
            if s["bend"] == "fixed":
                frozen.add("raw_bending")
        if s["taper"] == "off":                       # never applied, on every frame
            self.enable_tapering = False
            frozen.add("raw_tapering")
        if s["bend"] == "off":
            self.enable_bending = False
            frozen.add("raw_bending")
        self.frozen = frozen

        # soft pull towards frame 0's size and roundness
        self.shape_pull = s["shape_pull"] if held and s["shape"] == "soft" else 0.0
        self.reference_shape = None if not self.shape_pull else {
            key: value.detach().to(device).clone() for key, value in reference_shape.items()}

        # bending on each primitive's longest axis only: gradient mask, applied in run_stage
        self.bend_grad_mask = None
        if held and s["bend"] == "longest_axis":
            channel = torch.as_tensor(self.frame_0["bend_axis"], dtype=torch.long, device=device).view(1, -1)
            mask = torch.zeros_like(self.raw_bending)
            mask.scatter_(-1, channel.unsqueeze(-1), 1.0)
            mask.scatter_(-1, (3 + 2 * channel).unsqueeze(-1), 1.0)
            mask.scatter_(-1, (4 + 2 * channel).unsqueeze(-1), 1.0)
            self.bend_grad_mask = mask

        # taper/bending penalties: references are this frame's start (the previous frame's fit) and frame 0
        self.bend_penalty_previous = s["bend_penalty_previous"] if held else 0.0
        self.bend_penalty_frame_0 = s["bend_penalty_frame_0"] if held else 0.0
        self.bend_penalty_l1 = s["bend_penalty_l1"] if held else 0.0
        with torch.no_grad():
            self.start_deformation = {key: value.detach().clone() for key, value in self.deformation().items()}

    # ---------------------------------------------------------------- losses ---
    def compute_losses(self, forward_output):
        # the same terms in the same order as on evelyne-regularisation:
        # SuperFlex, pose anchor, taper/bending penalties, label, soft shape pull
        loss, logs = SuperQOptimization.compute_losses(self, forward_output)
        if self.pose_anchor_weight > 0:
            distance = (((self.translation - self.start_translation) ** 2).sum(-1)
                        + ((self.rotation() - self.start_rotation) ** 2).sum((-1, -2)))
            pose_anchor_loss = self.mean_over_primitives(distance)
            loss = loss + self.pose_anchor_weight * pose_anchor_loss
            logs["pose_anchor"] = pose_anchor_loss
        if self.bend_penalty_previous > 0:
            penalty = self.deformation_distance(self.start_deformation)
            loss = loss + self.bend_penalty_previous * penalty
            logs["bend_previous"] = penalty
        if self.bend_penalty_frame_0 > 0:
            penalty = self.deformation_distance(self.frame_0["deformation"])
            loss = loss + self.bend_penalty_frame_0 * penalty
            logs["bend_frame_0"] = penalty
        if self.bend_penalty_l1 > 0:
            penalty = self.deformation_distance(self.start_deformation, power=1)
            loss = loss + self.bend_penalty_l1 * penalty
            logs["bend_l1"] = penalty
        if self.labels is not None and self.label_weight > 0:
            distances = self.surface_distances()
            own_labels = self.labels.view(1, 1, -1).expand(distances.shape[0], 1, -1)
            own_distance = distances.gather(1, own_labels).squeeze(1)
            label_loss = own_distance.abs().mean(dim=1)
            loss = loss + self.label_weight * label_loss
            logs["label"] = label_loss
        if self.shape_pull > 0:
            exists = self.exist_mask.unsqueeze(-1).float()
            distance = (((self.raw_scale - self.reference_shape["raw_scale"]) ** 2 * exists).sum((1, 2))
                        + ((self.raw_exponents - self.reference_shape["raw_exponents"]) ** 2 * exists).sum((1, 2)))
            shape_loss = distance / exists.sum((1, 2)).clamp(min=1)
            loss = loss + self.shape_pull * shape_loss
            logs["shape_pull"] = shape_loss
        return loss, logs

    def deformation(self):
        """Taper (-1..1) and bending as curvature fraction x (cos, sin) of the bending angle, so the
        angle stops mattering as the curvature goes to zero."""
        curvature = torch.sigmoid(self.raw_bending[..., :3])
        angle = self.raw_bending[..., 3:].view(*self.raw_bending.shape[:-1], 3, 2)
        angle = angle / angle.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return {"taper": self.tapering(), "bend": curvature.unsqueeze(-1) * angle}

    def deformation_distance(self, reference, power=2):
        """Mean over existing primitives of the summed |current - reference|^power."""
        current = self.deformation()
        f = (lambda x: x ** 2) if power == 2 else torch.abs
        distance = torch.zeros_like(self.exist_mask, dtype=torch.float32)
        if self.enable_tapering:
            distance = distance + f(current["taper"] - reference["taper"]).sum(-1)
        if self.enable_bending:
            distance = distance + f(current["bend"] - reference["bend"]).sum((-1, -2))
        return self.mean_over_primitives(distance)

    # ---------------------------------------------------------------- output ---
    def update_handler(self, *args, **kwargs):
        result = super().update_handler(*args, **kwargs)
        handler, index = self.pred_handler, self.indices[0]
        exists = self.exist_mask[0].cpu().numpy()
        if not self.enable_tapering:          # save what was fitted: no taper
            handler.tapering[index][exists] = 0.0
        if not self.enable_bending:
            handler.bending[index][exists] = 0.0
        if self.is_frame_0:                   # references for the later frames of this pass
            ExperimentSQOptimization.frame_0 = {
                "deformation": {key: value.detach().clone() for key, value in self.deformation().items()},
                "bend_axis": bend_channel_for_longest_axis(np.asarray(handler.scale[index])),
            }
        return result


def run_stage(optimiser, trainable, steps, base_learning_rate, learning_rate_multiplier=None, log_every=0, tag=""):
    """sfdt4d.consistent.run_stage, plus the "longest axis" bending mask after each backward pass
    (a gradient hook can receive None under torch.compile, so the mask is applied here)."""
    if learning_rate_multiplier is None:
        learning_rate_multiplier = {}
    groups = []
    for name, parameter in optimiser.named_parameters():
        parameter.requires_grad_(True)
        if name in trainable and name not in optimiser.frozen:
            learning_rate = base_learning_rate.get(name, 2e-3) * learning_rate_multiplier.get(name, 1.0)
            groups.append({"params": [parameter], "lr": learning_rate})
    if not groups or steps <= 0:
        return None
    adam = torch.optim.Adam(groups)
    names = [name for name, _ in optimiser.named_parameters()]
    best_parameters, best_loss = None, float("inf")
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        loss, logs = optimiser.compute_losses(optimiser.forward())
        loss = loss.mean()
        if torch.isnan(loss):
            print(f"[{tag}] nan loss at step {step}, stopping stage")
            break
        loss.backward()
        mask = getattr(optimiser, "bend_grad_mask", None)
        if mask is not None and optimiser.raw_bending.grad is not None:
            optimiser.raw_bending.grad.mul_(mask)
        adam.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_parameters = {name: parameter.detach().clone() for name, parameter in optimiser.named_parameters()}
        if log_every and step % log_every == 0:
            terms = " ".join(f"{key}={value.mean().item():.4f}" for key, value in logs.items())
            print(f"[{tag}] step {step:4d} loss {loss.item():.4f} {terms}")
    with torch.no_grad():
        parameters = dict(optimiser.named_parameters())
        for name in names:
            parameters[name].copy_(best_parameters[name])
    return best_loss


def fit_kwargs(run_settings, device):
    """The keyword arguments runner.run_experiment gives runner.fit_animation."""
    keys = ("seal_voxels", "steps_frame_0", "steps_pose_only", "steps_all", "pose_learning_rate_boost", "frame_step", "seed")
    return dict({key: run_settings[key] for key in keys}, device=device, reg_handler_keys=HANDLER_KEYS, reg_pose=POSE,
                reg_deformation=DEFORMATION, reg_shape=SHAPE, reg_base_learning_rate=BASE_LEARNING_RATE)


def setup(animation_path, run_settings, device):
    """The same first steps as runner.run_experiment: seeds, animation, tracked points, normalisation."""
    runner.set_seeds(run_settings["seed"])
    animation = runner.read_anime(animation_path)
    tracked_points = runner.sample_tracked_points(animation.frame(0), animation.faces, device=device,
                                                  seed=run_settings["seed"])
    first_points = tracked_points.points(animation.frame(0), animation.faces)
    return animation, tracked_points, runner.normalisation_from(first_points)


def run_pass_1(animation_path, pass_1_folder, start_prediction, run_overrides=None, device=None):
    """Pass 1 of an averaged-shape run (everything free), shared by every averaged experiment."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_settings = {**RUN_DEFAULTS, **(run_overrides or {})}
    ExperimentSQOptimization.settings = dict(SETTINGS)
    runner.ConsistentSQOptimization, runner.run_stage = ExperimentSQOptimization, run_stage
    animation, tracked_points, normalisation = setup(animation_path, run_settings, device)
    runner.fit_animation(animation, animation_path, tracked_points, normalisation, pass_1_folder,
                         PredictionHandler.from_npz(start_prediction), shape_free=True, pose_anchor_weight=0.0,
                         **fit_kwargs(run_settings, device))
    json.dump({"pass_1_of": animation_path, "start_prediction": start_prediction, "run": run_settings},
              open(os.path.join(pass_1_folder, "experiment.json"), "w"), indent=2)


def run(name, animation_path, output_folder, start_prediction=None, checkpoint_folder="checkpoints/superflex",
        device=None, run_overrides=None, pass_1_folder=None):
    """Run one experiment; returns its metrics. Averaged experiments given pass_1_folder only run pass 2."""
    entry = EXPERIMENTS[name]
    settings = {**SETTINGS, **entry["settings"]}
    run_settings = {**RUN_DEFAULTS, **entry["run"], **(run_overrides or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_folder, exist_ok=True)

    # swap runner's optimiser, stage loop and (for the warm-start baseline) Procrustes step
    ExperimentSQOptimization.settings = settings
    ExperimentSQOptimization.frame_0 = {}
    runner.ConsistentSQOptimization = ExperimentSQOptimization
    runner.run_stage = run_stage
    if not settings["procrustes"]:
        runner.transfer_by_procrustes = lambda *args, **kwargs: None

    # the same starting primitives for every experiment on an animation
    if start_prediction:
        runner.load_model = lambda *args, **kwargs: None
        runner.get_predictions = lambda *args, **kwargs: PredictionHandler.from_npz(start_prediction)
    else:
        network_prediction = runner.get_predictions

        def get_and_save(*args, **kwargs):
            prediction = network_prediction(*args, **kwargs)
            prediction.save_npz(os.path.join(output_folder, "start_prediction.npz"))
            return prediction
        runner.get_predictions = get_and_save

    json.dump({"experiment": name, "settings": settings, "run": run_settings, "animation": animation_path,
               "start_prediction": start_prediction, "pass_1": pass_1_folder},
              open(os.path.join(output_folder, "experiment.json"), "w"), indent=2)
    print(f"experiment {name}: {settings} {run_settings}")

    if run_settings["use_average_shape"] and pass_1_folder:
        # pass 2 only, from the shared pass 1: the same steps as run_experiment's second pass
        animation, tracked_points, normalisation = setup(animation_path, run_settings, device)
        runner.set_seeds(run_settings["seed"])
        start = PredictionHandler.from_npz(os.path.join(pass_1_folder, "frame_0000.npz"))
        averaged_shape = runner.average_shape(pass_1_folder)
        runner.fit_animation(animation, animation_path, tracked_points, normalisation, output_folder, start,
                             shape_free=False, pose_anchor_weight=run_settings["pose_anchor_weight"],
                             averaged_shape=averaged_shape, **fit_kwargs(run_settings, device))
        return runner.evaluate_run(output_folder, device=device, seal_voxels=run_settings["seal_voxels"])

    return runner.run_experiment(animation_path, checkpoint_folder, output_folder, reg_handler_keys=HANDLER_KEYS,
                                 reg_pose=POSE, reg_deformation=DEFORMATION, reg_shape=SHAPE,
                                 reg_base_learning_rate=BASE_LEARNING_RATE, device=device, **run_settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?")
    parser.add_argument("animation", nargs="?")
    parser.add_argument("output", nargs="?")
    parser.add_argument("--start", default=None, help="saved frame-0 prediction (.npz) to start from")
    parser.add_argument("--pass1", default=None, help="shared pass-1 folder (averaged experiments then run pass 2 only)")
    parser.add_argument("--checkpoint", default="checkpoints/superflex")
    parser.add_argument("--list", action="store_true", help="list the experiments")
    parser.add_argument("--short", action="store_true", help="quick check: every 4th frame, 1/10 of the steps")
    args = parser.parse_args()
    short = dict(frame_step=4, steps_frame_0=100, steps_pose_only=40, steps_all=60) if args.short else None
    if args.list or not args.experiment:
        for experiment_name, entry in EXPERIMENTS.items():
            print(f"{experiment_name:20s} run {entry['run']}  settings {entry['settings']}")
    elif args.experiment == "pass1":    # python regulariser_experiments.py pass1 <animation> <pass-1 folder> --start <npz>
        assert args.start, "pass1 needs --start"
        run_pass_1(args.animation, args.output, args.start, run_overrides=short)
    else:
        run(args.experiment, args.animation, args.output, args.start, args.checkpoint, run_overrides=short,
            pass_1_folder=args.pass1)
