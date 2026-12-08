"""Meta's Segment Anything (SAM / SAM 2) wrapper: box prompts in, pixel masks out.

YOLO only gives a rectangle around each tool. A wrench lying diagonally fills maybe a third
of its box, so using the box as the tool's shape would put the centroid and long axis in
the wrong place. SAM takes each box as a prompt and returns the exact pixels of the tool.

Weights are loaded through ultralytics and download on first use:
  sam2.1_t.pt / sam2.1_s.pt  fast, fine for these tools
  sam2.1_b.pt                default, better edges
  mobile_sam.pt              fastest, CPU-friendly
"""
import cv2
import numpy as np


class SamSegmenter:
    def __init__(self, weights='sam2.1_b.pt', device=None):
        from ultralytics import SAM  # imported here so the rest of the package loads without it
        self.model = SAM(weights)
        self.device = device or None

    def segment(self, image_bgr, boxes_xyxy):
        """Return an (N, H, W) bool array, one mask per box (same order as boxes_xyxy)."""
        h, w = image_bgr.shape[:2]
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, h, w), dtype=bool)

        result = self.model.predict(
            image_bgr, bboxes=boxes.tolist(), device=self.device, verbose=False)[0]
        if result.masks is None or len(result.masks.data) != len(boxes):
            # SAM failed for some reason: fall back to the boxes themselves
            return box_masks((h, w), boxes)

        masks = result.masks.data.cpu().numpy() > 0.5
        if masks.shape[1:] != (h, w):
            masks = np.stack([
                cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                for m in masks
            ])
        return masks


def box_masks(shape, boxes_xyxy):
    """Filled-rectangle masks, used when SAM is disabled or fails."""
    h, w = shape
    masks = np.zeros((len(boxes_xyxy), h, w), dtype=bool)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes_xyxy).reshape(-1, 4)):
        masks[i, max(int(y1), 0):min(int(y2), h), max(int(x1), 0):min(int(x2), w)] = True
    return masks
