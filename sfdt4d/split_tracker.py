import numpy as np
import json
import os
from sfdt4d.consistent import ConsistentSQOptimization, single_handler, run_stage
import torch

from .split_helpers import exists_of, point_errors, TrackedObject, find_seam, moving_together, init_child, init_merged, copy_slot, SHAPE_NAMES, MERGE_RATIO, SLOT_KEYS, FRAMES_TO_WAIT, SPLIT_RATIO



class SplitMergeTracker:
    """
    Handles all splitting and merging logic and can be used as a callback function for run_experiment()

    """

    def __init__(self, out_folder, reg_handler_keys, reg_pose, reg_deformation, reg_shape, reg_base_learning_rate, steps_all, pose_anchor_weight):

        self.out_folder = out_folder
        self.reg_handler_keys = reg_handler_keys
        self.trainable = reg_pose + reg_deformation + reg_shape
        self.frozen_names = set(reg_shape) | {"raw_tapering"}  # what ConsistentSQOptimization freezes for fixed shapes
        self.reg_shape = reg_shape
        self.reg_base_learning_rate = reg_base_learning_rate
        self.steps_all = steps_all
        self.pose_anchor_weight = pose_anchor_weight
        self.objects, self.events, self.slot_objects = {}, [], {}

    def __call__(self, frame, optimiser, handler, labels, shape, surface_points, previous_points, volume_points, occupancy):
        """
        Runs whenever this class is called as a function

        This allows this classed to be passed ro run_experiment as a higher order function

        """

        # If the first frame, initialise the class, otherwise run step function
        if frame == 0:
            self.start(optimiser, handler, labels, surface_points)
        else:
            self.step(frame, optimiser, handler, labels, shape, surface_points, previous_points, volume_points, occupancy)

        # Map of slots to objects for all alive objects
        self.slot_objects[frame] = {obj.slot: obj.id for obj in self.objects.values() if obj.alive}

        # Assign correct colours to primitives
        self.colour_slots(handler)

        # Save labels every frame
        np.save(os.path.join(self.out_folder, f"labels_{frame:04d}.npy"), labels)

        # Output results
        self.save()

    def start(self, optimiser, handler, labels, surface_points):
        """
        Set initial state based on first frame & builds a TrackedObject per primitive (in frame 0)

        """

        # Get the number of slots
        self.n_slots = len(exists_of(handler))

        # Extract colours
        self.base_colours = None if handler.colors is None else np.array(handler.colors, copy=True)

        # If colours set, get number of colours
        self.n_colours = self.n_slots if self.base_colours is None else len(self.base_colours)

        # Initialise the next ID index
        self.next_id = self.n_slots

        # Compute errors per primitive
        errors = point_errors(optimiser, labels)

        # For each primitive, create tracked object
        for slot in np.flatnonzero(exists_of(handler)):
            slot = int(slot)
            own = np.flatnonzero(labels == slot)
            self.objects[slot] = TrackedObject(slot, slot, own, surface_points[own], colour=slot, baseline_error=float(errors[own].mean()) if len(own) else 0.0)


    def step(self, frame, optimiser, handler, labels, shape, surface_points, previous_points, volume_points, occupancy):
        """
        Runs every frame. Identifies splits/merges and tests each over one trial fit.

        If they make an improvement consistently over FRAMES_TO_WAIT frames, split/merge is performed

        """

        # Initialise variables for later in method
        objects = self.objects
        shape_free = shape is None
        normalisation = optimiser.fixed_normalisation
        norm_scale = float(normalisation[1])
        errors = point_errors(optimiser, labels)

        # Find merge candidates where both halves of a split move together
        merges = []
        for parent in objects.values():

            # Find alive objects where children are moving together
            if (not parent.alive and parent.children and all(objects[c].alive for c in parent.children) and moving_together(*(objects[c] for c in parent.children), previous_points, surface_points, norm_scale)):
                merges.append(parent.id)
            else:
                parent.merge_conditions_met = 0 # Reset merge counter for object

        # Find split candidates where seams between points appear to be hinging/splitting apart

        # Ignore if a merging candidate
        merging_children = {c for parent_id in merges for c in objects[parent_id].children}
        
        splits = {}
        for obj in objects.values():

            if not obj.alive:
                continue

            # Find seams in non-merge candidates
            side = None if obj.id in merging_children else find_seam(obj, surface_points)

            if side is None:
                obj.split_conditions_met = 0 # Reset splitting counter for object
            else:
                splits[obj.id] = side

        if not splits and not merges:
            return

        # Trial handler with every candidate split / merge applied, using only slots free before this frame

        # Run a trial to test the split(s) / merge(s)

        # Setup the trial handler, labels and free primitive slots
        trial_handler = single_handler(handler, 0, surface_points, f"frame_{frame}", self.reg_handler_keys)
        trial_labels = labels.copy()
        free_slots = [int(s) for s in np.flatnonzero(~exists_of(handler))]

        plans, new_slots = {}, []

        # Perform splits first
        for object_id, side in splits.items():

            obj = objects[object_id]

            # If too few free slots to split, continue
            if len(free_slots) < 2:
                obj.split_conditions_met = 0
                continue

            # Compute the two halves
            halves = (obj.points[side], obj.points[~side])

            # Assign slots for the two new primitives
            slots = (free_slots.pop(0), free_slots.pop(0))

            # Create a child primitive for each half
            for slot, half in zip(slots, halves):
                init_child(trial_handler, obj.slot, slot, surface_points[half], norm_scale)
                trial_labels[half] = slot

            # Disable the parent primitive
            trial_handler.exist[0, obj.slot] = 0.0

            # Increment new_slots counter
            new_slots += slots

            # Saves this splut to the plan so voting knows which points & sides belong to this split
            plans[object_id] = ("split", halves, slots)

        # Perform merges second
        for parent_id in merges:

            # Get parent object
            parent = objects[parent_id]

            # If no free slots, skip (not completely necessary, skip if confusing)
            if not free_slots:
                parent.merge_conditions_met = 0
                continue

            # Select free slot
            slot = free_slots.pop(0)

            # Create merged primitive from parents
            init_merged(trial_handler, slot, parent, surface_points)

            # Disable each child primitive
            for c in parent.children:
                trial_handler.exist[0, objects[c].slot] = 0.0

            # Assign the slot
            trial_labels[parent.points] = slot

            # If shapes fixed, restore shape to original parameters
            if not shape_free:
                for name in SHAPE_NAMES:
                    shape[name][:, slot] = parent.raw_shape[name]

            # Add to plan to voting knows
            plans[parent_id] = ("merge", slot)

        # If no planned splits/merges, exit
        # based on slots, a bit convoluted
        if not plans:
            return

        # Trial fit
        trial = ConsistentSQOptimization(trial_handler, surface_points, volume_points, occupancy, normalisation,
                                         labels=trial_labels, reg_shape=self.reg_shape,
                                         pose_anchor_weight=self.pose_anchor_weight, device=optimiser.device)
        if not shape_free:
            # Fixed shapes stay fixed; only the new halves fit their shape
            # For second pass optimization
            keep = [s for s in range(self.n_slots) if s not in new_slots] #lock non-splitting slots
            with torch.no_grad():
                #put in trial model
                for name in SHAPE_NAMES:
                    getattr(trial, name)[:, keep] = shape[name][:, keep].to(optimiser.device)
            #list which ones can be changed and which ones can't
            mask = torch.zeros(self.n_slots, device=optimiser.device)
            mask[new_slots] = 1.0

            for name, parameter in trial.named_parameters():
                if name in self.frozen_names:
                    view = mask.view(1, -1, *([1] * (parameter.dim() - 2)))
                    parameter.register_hook(lambda grad, view=view: grad * view)

        #do trial           
        run_stage(trial, self.trainable, self.steps_all, self.reg_base_learning_rate, tag=f"{frame} trial")
        #store results
        trial.update_handler()
        #error 
        trial_errors = point_errors(trial, trial_labels)


        # Vote, and commit what has been supported for FRAMES_TO_WAIT frames
        for object_id, plan in plans.items():
            obj = objects[object_id]

            if plan[0] == "split":
                #do splits
                _, halves, slots = plan
                #is it better to split than not?
                better = trial_errors[obj.points].mean() < SPLIT_RATIO * errors[obj.points].mean()
                obj.split_conditions_met = obj.split_conditions_met + 1 if better else 0
                if obj.split_conditions_met < FRAMES_TO_WAIT: #if less than n=3 frames we don't split
                    continue

                #prep for potential merge back together later
                #save the "parent" state
                obj.retired = {key: np.array(getattr(handler, key)[0, obj.slot], copy=True) for key in SLOT_KEYS}
                obj.retired["positions"] = surface_points[obj.points].copy()
                obj.raw_shape = None if shape_free else {name: shape[name][:, obj.slot].clone() for name in SHAPE_NAMES}
                #make the baby blobs
                #mitosis
                obj.children = []
                for slot, half in zip(slots, halves):
                    #move to real handler
                    copy_slot(trial_handler, handler, slot)
                    if not shape_free:
                        for name in SHAPE_NAMES:
                            shape[name][:, slot] = getattr(trial, name).detach()[:, slot].to(shape[name].device)
                    objects[self.next_id] = TrackedObject(self.next_id, slot, half, surface_points[half],
                                                          colour=self.free_colour(), parent=obj.id,
                                                          baseline_error=float(trial_errors[half].mean()))
                    obj.children.append(self.next_id)
                    #reallocating points
                    labels[half] = slot
                    self.next_id += 1
                #kill the parent but keep the genetic material in case we want to clone them later and pretend we never killed them
                handler.exist[0, obj.slot] = 0.0
                obj.alive, obj.split_conditions_met = False, 0
                self.events.append({"frame": int(frame), "type": "split", "object": int(obj.id),
                                    "children": [int(c) for c in obj.children]})
                print(f"frame {frame}: object {obj.id} split into {obj.children}")

            else: #merge
                _, slot = plan
                #checking if the merge is better
                better = trial_errors[obj.points].mean() <= MERGE_RATIO * obj.baseline_error
                obj.merge_conditions_met = obj.merge_conditions_met + 1 if better else 0
                #wait n frames before merging (double check there's a trend)
                if obj.merge_conditions_met < FRAMES_TO_WAIT:
                    continue
                #move to real handler
                copy_slot(trial_handler, handler, slot)
                for c in obj.children: #infanticide - blood of the child feeds the rebirth of the parent
                    handler.exist[0, objects[c].slot] = 0.0
                    objects[c].alive = False
                #bring the parent back to life
                obj.alive, obj.slot, obj.merge_conditions_met, obj.split_conditions_met = True, slot, 0, 0
                obj.reset_reference(surface_points[obj.points])
                labels[obj.points] = slot
                self.events.append({"frame": int(frame), "type": "merge", "object": int(obj.id),
                                    "children": [int(c) for c in obj.children]})
                print(f"frame {frame}: objects {obj.children} merged back into {obj.id}")


    def free_colour(self):
        """
        Selects a colour for the new object that hasn't been used

        """

        # Get all used colours
        used = {obj.colour for obj in self.objects.values() if obj.alive}

        for colour in range(self.n_colours):
            if colour not in used:
                return colour
        
        # If no unused colour found, re-use one
        return self.next_id % self.n_colours

    def colour_slots(self, handler):
        """
        Assigns colours to each slot of the handler for rendering.
        
        Ensures consistency between frames.

        """

        if self.base_colours is None:
            return

        colours = self.base_colours.copy()

        # Assign a colour to each object slot
        for obj in self.objects.values():
            if obj.alive:
                colours[obj.slot] = self.base_colours[obj.colour % len(self.base_colours)]

        handler.colors = colours

    def save(self):
        """
        Output results from run to a file

        """

        json.dump(
            {
                "events": self.events,
                "frames": {int(f): {int(s): int(o) for s, o in mapping.items()} for f, mapping in self.slot_objects.items()},
                "objects": {int(obj.id): {"parent": None if obj.parent is None else int(obj.parent),
                                        "children": [int(c) for c in obj.children], "colour": int(obj.colour)}
                            for obj in self.objects.values()}
            },
            open(os.path.join(self.out_folder, "objects.json"), "w"),
            indent=2
        )

