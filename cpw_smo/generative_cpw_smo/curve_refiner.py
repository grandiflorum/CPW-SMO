import cv2
import numpy as np


def signed_distance_map(target_np, ext: float, R: int) -> np.ndarray:
    binary = (target_np > 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return np.zeros((R, R), dtype=np.float32)
    dist_in = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 3)
    return ((dist_in - dist_out) * (ext / float(R)) / 50.0).astype(np.float32)
