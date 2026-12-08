"""Turn a 2D tool mask + the aligned depth image into 3D geometry in base_link.

Everything here is plain numpy/OpenCV (no ROS), so it can be unit tested offline.

Conventions
-----------
- ``K`` is the 3x3 color camera intrinsic matrix (from /camera/camera/color/camera_info).
- ``T_base_cam`` is a 4x4 homogeneous transform taking points in the color optical
  frame to the target frame (base_link): p_base = T_base_cam @ p_cam.
- The depth image must be aligned to the color image (rs_launch.py align_depth.enable:=true),
  so pixel (u, v) in the mask and pixel (u, v) in the depth image are the same ray.

Why rays instead of raw depth for the footprint
-----------------------------------------------
A hex key is ~5 mm thick and metal tools are shiny, so RealSense depth on the tool itself is
noisy or missing. The table around the tool, on the other hand, gives a clean height. So we:
  1. get the table height from depth pixels in a ring around the mask,
  2. get the tool height from whatever good depth pixels are on the tool,
  3. intersect every mask pixel's camera ray with the plane z = top of the tool.
Step 3 gives an accurate XY footprint even when the depth on the tool is garbage.
"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def depth_to_meters(depth_raw, depth_scale=0.001):
    """Convert a RealSense depth image (16UC1 in mm, or 32FC1 in m) to float32 meters."""
    if depth_raw.dtype == np.uint16:
        return depth_raw.astype(np.float32) * depth_scale
    depth = depth_raw.astype(np.float32)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def transform_to_matrix(translation, quaternion_xyzw):
    """Build a 4x4 homogeneous transform from a translation and an (x, y, z, w) quaternion."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    T[:3, 3] = translation
    return T


def transform_points(points, T):
    """Apply a 4x4 transform to an (N, 3) array of points."""
    if len(points) == 0:
        return points.reshape(0, 3)
    return points @ T[:3, :3].T + T[:3, 3]


def backproject(mask, depth_m, K, min_depth=0.1, max_depth=1.5, max_points=20000):
    """Return (N, 3) camera-frame points for mask pixels with valid depth."""
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_m[vs, us]
    valid = (z > min_depth) & (z < max_depth)
    us, vs, z = us[valid], vs[valid], z[valid]
    if len(z) > max_points:
        keep = np.random.default_rng(0).choice(len(z), max_points, replace=False)
        us, vs, z = us[keep], vs[keep], z[keep]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    return np.column_stack((x, y, z)).astype(np.float32)


def pixels_to_plane(mask, K, T_base_cam, plane_z, max_points=20000):
    """Intersect the camera ray through every mask pixel with the plane z = plane_z (base frame).

    Returns (N, 3) points in the base frame.
    """
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 3))
    if len(us) > max_points:
        keep = np.random.default_rng(0).choice(len(us), max_points, replace=False)
        us, vs = us[keep], vs[keep]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # +0.5 so we use the center of each pixel
    rays_cam = np.column_stack((
        (us + 0.5 - cx) / fx,
        (vs + 0.5 - cy) / fy,
        np.ones(len(us)),
    ))
    R, origin = T_base_cam[:3, :3], T_base_cam[:3, 3]
    rays = rays_cam @ R.T
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (plane_z - origin[2]) / rays[:, 2]
    valid = np.isfinite(s) & (s > 0)
    return origin + s[valid, None] * rays[valid]


def ring_around(mask, inner_px, outer_px):
    """Boolean ring of pixels between inner_px and outer_px away from the mask."""
    m = mask.astype(np.uint8)
    outer = cv2.dilate(m, _disk(outer_px))
    inner = cv2.dilate(m, _disk(inner_px)) if inner_px > 0 else m
    return (outer > 0) & (inner == 0)


def estimate_table_height(depth_m, K, mask, T_base_cam, inner_px=6, outer_px=30,
                          min_depth=0.1, max_depth=1.5, exclude_mask=None, min_points=30):
    """Median base-frame z of the table in a ring around the mask, or None if too few points.

    ``exclude_mask`` should contain the other tools' masks, so a neighbouring tool in the ring
    doesn't drag the table height up.
    """
    ring = ring_around(mask, inner_px, outer_px)
    if exclude_mask is not None:
        ring &= ~exclude_mask
    pts = transform_points(backproject(ring, depth_m, K, min_depth, max_depth), T_base_cam)
    if len(pts) < min_points:
        return None
    return float(np.median(pts[:, 2]))


def clean_mask(mask, box=None, box_pad_px=10, open_px=2):
    """Clip the mask to (a padded) box, remove speckle, and keep the largest blob."""
    mask = mask.astype(bool).copy()
    h, w = mask.shape
    if box is not None:
        x1, y1, x2, y2 = box
        x1 = max(int(x1) - box_pad_px, 0)
        y1 = max(int(y1) - box_pad_px, 0)
        x2 = min(int(x2) + box_pad_px, w)
        y2 = min(int(y2) + box_pad_px, h)
        clipped = np.zeros_like(mask)
        clipped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
        mask = clipped
    m = mask.astype(np.uint8)
    if open_px > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(open_px))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m > 0
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def erode_mask(mask, px):
    """Shrink the mask so edge pixels (where depth mixes tool and table) are dropped."""
    if px <= 0:
        return mask
    return cv2.erode(mask.astype(np.uint8), _disk(px)) > 0


def _disk(radius):
    size = 2 * int(radius) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
