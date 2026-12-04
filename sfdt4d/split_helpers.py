import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
from scipy.spatial import cKDTree
import torch
from .consistent import kabsch






# ==================== Default variables for splitting ================

NEIGHBOURHOOD_SIZE = 8 # Defines k for the k-nearest neightbour graph size
STRETCH_SCALE = 0.05 # Stretch must increase edge length by at least 5%
SEAM_RATIO = 3.0 # Stretch along seam must be 3x the average over the whole object
SPLIT_RATIO = 0.7 # If a split is implemented it must cut fit error by 0.3
MERGE_RATIO = 1.1 # Merge threshold: if merged primatives are within 10% of original error
FRAMES_TO_WAIT = 3 # Number of frames this must hold for before split
MOTION_BETWEEN_FRAMES_THRESHOLD = 0.002 # Threshold for defining two halves as moving together
MIN_POINTS_PER_PRIMATIVE = 30 # Min points per primative


SLOT_KEYS = ("scale", "rotation", "translation", "exponents", "tapering", "bending")
SHAPE_NAMES = ("raw_scale", "raw_exponents")



# ========== Helper functions ============

def build_nearest_neighbour_graph(positions):
    """
    Returns a nearest-neighbours graph of an object's points

    """

    n_positions = len(positions)

    # If too few points to split, return empty graph
    if n_positions < 2 * MIN_POINTS_PER_PRIMATIVE:
        return np.empty((0, 2), dtype=np.int64)

    tree = cKDTree(positions)

    # Get nearest neighbours
    _, neighbours = tree.query(positions, k=NEIGHBOURHOOD_SIZE + 1)

    edge_sources = np.repeat(np.arange(n_positions), NEIGHBOURHOOD_SIZE)

    # Remove the point itself (col 1)
    edge_targets = neighbours[:, 1:].ravel()
    
    # Find edges
    pairs = np.column_stack([edge_sources, edge_targets])

    # Remove duplicate edges
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)

    # Compute edge lengths
    lengths = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)

    return pairs[lengths > 1e-9] # Remove any very small values



class TrackedObject:
    """
    Represents an object with an ID that can be split
    
    """

    def __init__(self, object_id, slot, points, positions, colour, parent=None, baseline_error=0.0):

        self.id = object_id # Record id 
        self.slot = slot # idx in handler
        self.points = points # idxs for surface points
        self.colour = colour # Save color
        self.parent = parent # Store reference to parent

        # Save fit error and pose when intially tracked
        self.baseline_error = baseline_error
        self.retired = None
        self.raw_shape = None # Shape when split
        
        self.children = []
        self.alive = True

        # Build graph
        self.reset_reference(positions)

        # Counters for framnes when split/merge conditions met
        self.split_conditions_met = 0
        self.merge_conditions_met = 0

    def reset_reference(self, positions):
        self.reference = positions.copy()
        self.edges = build_nearest_neighbour_graph(self.reference)




def find_seam(obj, current):
    """
    Returns a mask over obj.points if there is a split or None if no split

    """

    # If no edges in graph, exit
    if len(obj.edges) == 0:
        return None
    
    # Get the edges
    i, j = obj.edges.T

    # Get edge lengths from reference frame
    reference_length = np.linalg.norm(obj.reference[i] - obj.reference[j], axis=1)

    points = current[obj.points]

    # Get edge lengths from current frame
    current_length = np.linalg.norm(points[i] - points[j], axis=1)

    # Compute the stretch per edge
    stretch = np.abs(np.log(np.maximum(current_length, 1e-12) / reference_length)) # Includes 1e-12 to avoid log(0)

    # Check if max in strech passes threshold
    if stretch.max() < STRETCH_SCALE:
        return None

    n_points = len(points)

    # Compute weights for the edges based on how much they each stretched
    weight = np.exp(-stretch / STRETCH_SCALE)

    # Build a matrix of the weights with 
    W = sparse.coo_matrix((np.r_[weight, weight], (np.r_[i, j], np.r_[j, i])), shape=(n_points, n_points)).tocsr()

    # Sum the rows to get a 1D array of summed weghts
    degree = np.asarray(W.sum(axis=1)).ravel()
    if (degree <= 0).any():
        return None # If any degrees negative, the next line will fail

    inverse_sqrt = sparse.diags(1.0 / np.sqrt(degree)) # Normalise values

    # Compute largest agebraic Eigenvectors
    try:
        values, vectors = eigsh(inverse_sqrt @ W @ inverse_sqrt, k=2, which="LA", v0=np.random.default_rng(0).uniform(size=n_points))
    except ArpackNoConvergence: # In case the solver library fails to converge
        return None

    # Compute the Fielder vector using the smallest of the two largest Eigenvector and de-normalise usign the degree
    fiedler_vector = vectors[:, np.argmin(values)] / np.sqrt(degree)

    # Soft the pounts & get each's rank
    order = np.argsort(fiedler_vector)
    rank = np.empty(n_points, dtype=np.int64)
    rank[order] = np.arange(n_points)

    # Replace each edge as its rank
    low, high = np.minimum(rank[i], rank[j]), np.maximum(rank[i], rank[j])

    # Cut the weights at every threshold
    change = np.zeros(n_points + 1)
    np.add.at(change, low + 1, weight)
    np.add.at(change, high + 1, -weight)
    cut = np.cumsum(change)   # Define the cut. cut[t]: weight of links crossing {rank < t}

    # Compute the volume on each side of the cut
    volume = np.concatenate([[0.0], np.cumsum(degree[order])])
    sizes = np.arange(MIN_POINTS_PER_PRIMATIVE, n_points - MIN_POINTS_PER_PRIMATIVE + 1)
    ncut = cut[sizes] * (1.0 / volume[sizes] + 1.0 / (volume[-1] - volume[sizes]))
    t = sizes[np.argmin(ncut)]

    # Hinge or opening gap: the stretch sits on the seam, not spread along the part

    # Find edges that cross the cut
    crossing = (low < t) & (t <= high)

    if not crossing.any():
        return None

    # Get the average of the stretch along the seam
    seam_stretch = stretch[crossing].mean()

    # Check if the stretch is large enough to cross the threshold
    if seam_stretch < STRETCH_SCALE or seam_stretch < SEAM_RATIO * stretch.mean():
        return None
    
    return rank < t


def moving_together(a, b, previous, current, norm_scale):
    """
    Returns True if two shapes are moving together rigidly over the last frame

    """

    for x, y in ((a, b), (b, a)):

        # Use kabsch to compute rotation & translation from previous to current
        rotation, translation, _ = kabsch(previous[x.points], current[x.points])

        # Apply that rotation & translation to previous
        predicted = previous[y.points] @ rotation.T + translation

        # If prediction similar enough to current, shapes are moving together
        if np.linalg.norm(predicted - current[y.points], axis=1).mean() / norm_scale >= MOTION_BETWEEN_FRAMES_THRESHOLD:
            return False
        
    return True


@torch.no_grad()
def point_errors(optimiser, labels):
    """
    Returns the normalised distance from each tracked point to the
    primative slot which it was labelled with

    """

    # Gets the distances
    distances = optimiser.surface_distances()[0]

    # Add labels
    own = torch.as_tensor(labels, dtype=torch.long, device=distances.device)

    # For each point, get unsigned dist to surface fo assigned primative
    return distances.gather(0, own[None]).squeeze(0).abs().cpu().numpy()


def exists_of(handler):
    """
    Returns a boolean mask of which primatives exist.
    
    """

    # If a primative has a probability > 0.5, then set to True
    return np.asarray(handler.exist[0]).reshape(-1) > 0.5


def copy_slot(source, target, slot):
    """
    Copy one primative slot from source to target

    """

    for key in (*SLOT_KEYS, "exist"):
        getattr(target, key)[0, slot] = getattr(source, key)[0, slot]


def init_child(handler, parent_slot, slot, points, norm_scale):
    """
    Creates a new child primative in the slot from the parent

    """

    # Copy the parent's parameters to the new slot
    for key in SLOT_KEYS:
        getattr(handler, key)[0, slot] = getattr(handler, key)[0, parent_slot]

    # Transform points into parents local frame & take bounding box
    rotation, translation = handler.rotation[0, parent_slot], handler.translation[0, parent_slot]
    local = (points - translation) @ rotation
    low, high = local.min(axis=0), local.max(axis=0)

    # Center child in box and size it proportionally
    handler.translation[0, slot] = translation + rotation @ ((low + high) / 2)
    handler.scale[0, slot] = np.maximum((high - low) / 2, 1e-3 * norm_scale)
    handler.exist[0, slot] = 1.0


def init_merged(handler, slot, parent, current):
    """
    Creates a new merged primative with params of parent but shifted

    """

    # Get old parent primative and compute rotation & translation
    retired = parent.retired
    rotation, translation, _ = kabsch(retired["positions"], current[parent.points])

    # Get the properties from the handler
    for key in ("scale", "exponents", "tapering", "bending"):
        getattr(handler, key)[0, slot] = retired[key]

    # Apply rotation & translation to new parent
    handler.rotation[0, slot] = rotation @ retired["rotation"]
    handler.translation[0, slot] = rotation @ retired["translation"] + translation

    handler.exist[0, slot] = 1.0
