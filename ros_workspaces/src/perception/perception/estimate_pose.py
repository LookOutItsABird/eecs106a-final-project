"""Estimate the planar pose (x, y, z, yaw) and size of a tool lying flat on the table.

The tool's frame (published as a TF frame and as a PoseStamped in base_link):
  - origin: centroid of the tool's footprint, halfway up the tool
  - x axis: along the tool's long axis, pointing toward its WIDER end
        hex_key        -> toward the bend / short arm of the L
        hammer         -> toward the head
        screwdriver    -> toward the handle
        pliers         -> toward the wider end (jaws or handles; grasped at the pivot anyway)
        measuring_tape -> arbitrary: nearly square from above (elongation near 1)
  - z axis: straight up (same as base_link z)
  - y axis: z cross x

So for a top-down grasp, plan_grasp.py can close the gripper fingers along the tool's y axis
and shift along x to pick a spot on the handle/shaft.
"""
from dataclasses import asdict, dataclass

import numpy as np

# Used when the depth camera can't see the tool well enough to measure its height
# (shiny metal often gives holes in the depth image). Measure your tools and update these.
# These are estimates for typical tools lying flat: measure yours (thickness at the tallest part).
NOMINAL_HEIGHTS = {
    'hex_key': 0.006,
    'hammer': 0.030,
    'screwdriver': 0.025,
    'pliers': 0.020,
    'measuring_tape': 0.045,
}
DEFAULT_NOMINAL_HEIGHT = 0.008


@dataclass
class ToolPose:
    label: str
    confidence: float
    x: float
    y: float
    z: float
    yaw: float          # rad, rotation about base_link z
    length: float       # m, extent along the tool's x axis
    width: float        # m, extent along the tool's y axis
    height: float       # m, top of tool minus table
    table_z: float      # m, table height under the tool
    elongation: float   # length / width; near 1 means yaw is unreliable (e.g. a measuring tape)
    height_measured: bool  # False if NOMINAL_HEIGHTS was used

    @property
    def quaternion_xyzw(self):
        return yaw_to_quaternion(self.yaw)

    def to_dict(self):
        d = asdict(self)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def yaw_to_quaternion(yaw):
    """Quaternion (x, y, z, w) for a rotation of ``yaw`` about z."""
    return (0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0)))


def measure_height(object_z, table_z, label, min_points=20, min_height=0.002, max_height=0.06):
    """Tool height from base-frame z values of depth points on the tool.

    Returns (height, measured).
    """
    nominal = NOMINAL_HEIGHTS.get(label, DEFAULT_NOMINAL_HEIGHT)
    if object_z is None or len(object_z) < min_points:
        return nominal, False
    # only points that are plausibly on the tool (not below the table, not way above it)
    z = object_z[(object_z > table_z - 0.01) & (object_z < table_z + max_height)]
    if len(z) < min_points:
        return nominal, False
    # median: the camera sees the flat top of the tool, and noise is symmetric about it
    height = float(np.median(z) - table_z)
    if height < min_height:
        # depth noise is bigger than the tool is tall, so trust the nominal value
        return nominal, False
    return height, True


def estimate_planar_pose(footprint_xy, table_z, height, label, confidence=1.0,
                         end_fraction=0.25):
    """Fit a planar pose to the (N, 2) base-frame XY footprint of a tool. Returns ToolPose or None.

    Uses PCA: the eigenvector with the largest eigenvalue of the footprint covariance is the
    long axis. A hammer head, pliers jaws or the short arm of a hex key pull that axis sideways,
    so we refit using only the points close to the first axis (the handle / shaft / long arm).
    PCA can't tell the two ends apart, so we compare how wide the footprint is in the first and
    last ``end_fraction`` of the length and point x toward the wider end.
    """
    xy = np.asarray(footprint_xy, dtype=np.float64)
    if len(xy) < 10:
        return None

    centroid = xy.mean(axis=0)
    centered = xy - centroid
    major = _principal_axis(centered)
    for _ in range(2):
        across = centered @ np.array([-major[1], major[0]])
        core = np.abs(across - np.median(across)) <= 2.0 * np.median(
            np.abs(across - np.median(across))) + 1e-4
        if core.sum() < 10:
            break
        major = _principal_axis(centered[core] - centered[core].mean(axis=0))
    minor = np.array([-major[1], major[0]])

    along = centered @ major
    across = centered @ minor
    # 1st/99th percentiles: robust to a few stray mask pixels
    lo, hi = np.percentile(along, [1, 99])
    length = float(hi - lo)
    width = float(np.subtract(*np.percentile(across, [99, 1])))

    end = end_fraction * length
    w_lo = _spread(across[along <= lo + end])
    w_hi = _spread(across[along >= hi - end])
    if w_lo > w_hi:
        major = -major

    yaw = float(np.arctan2(major[1], major[0]))

    return ToolPose(
        label=label,
        confidence=float(confidence),
        x=float(centroid[0]),
        y=float(centroid[1]),
        z=float(table_z + height / 2.0),
        yaw=yaw,
        length=length,
        width=width,
        height=float(height),
        table_z=float(table_z),
        elongation=float(length / max(width, 1e-6)),
        height_measured=True,
    )


def _principal_axis(centered_xy):
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered_xy.T))
    return eigvecs[:, int(np.argmax(eigvals))]


def _spread(values):
    if len(values) < 3:
        return 0.0
    p5, p95 = np.percentile(values, [5, 95])
    return float(p95 - p5)
