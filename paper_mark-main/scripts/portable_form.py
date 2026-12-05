"""Detect additional ink against a registered blank answer form."""

import cv2
import numpy as np
from PIL import Image


def raster(path):
    with Image.open(path) as image:
        gray = image.convert('L')
        gray.thumbnail((450, 1050), Image.Resampling.LANCZOS)
        return np.asarray(gray)


def locate_print(reference, scan):
    height, width = reference.shape
    margin = max(2, round(.018 * width))
    py, px = np.where(reference[:round(.20 * height)] < 145)
    valid = (px > margin * 2) & (px < width - margin * 2) & (py > margin * 2)
    py, px = py[valid], px[valid]
    if len(py) < 12:
        return None
    dark = scan < 175
    candidates = [(float(dark[py + dy, px + dx].mean()), -abs(dx) - abs(dy), dx, dy)
                  for dx in range(-margin, margin + 1) for dy in range(-margin, margin + 1)]
    best, _, dx, dy = max(candidates)
    return (best, dx, dy) if best >= .67 else None


def inspect_blank(reference, scan):
    if min(*reference.shape, *scan.shape) < 60 or abs(scan.shape[0] / scan.shape[1]
                                                    / (reference.shape[0] / reference.shape[1]) - 1) > .025:
        return {'status': 'registration_uncertain'}
    height, width = reference.shape
    scan = cv2.resize(scan, (width, height), interpolation=cv2.INTER_AREA)
    aligned = locate_print(reference, scan)
    if not aligned:
        return {'status': 'registration_uncertain'}
    overlap, dx, dy = aligned
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Shift the print mask, not the scanned image, so actual handwriting never wraps.
    print_mask = cv2.dilate((reference < 205).astype(np.uint8), kernel, iterations=1)
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    print_mask = cv2.warpAffine(print_mask, transform, (width, height), flags=cv2.INTER_NEAREST)
    local = cv2.GaussianBlur(scan, (0, 0), 4).astype(np.int16) - scan.astype(np.int16)
    residual = ((scan < 183) | ((scan < 220) & (local >= 28))) & ~print_mask.astype(bool)

    _, _, components, _ = cv2.connectedComponentsWithStats(residual.astype(np.uint8), connectivity=8)
    # A scan frame may be broken into segments. Keep every mark that reaches the writable interior.
    edge = max(2, round(.019 * width))
    residual_areas = [int(area) for x, _, w, h, area in components[1:]
                      if not (w <= 3 and h >= 2 * w and (x + w <= edge or x >= width - edge))]
    largest = max(residual_areas, default=0)
    significant = sum(size for size in residual_areas if size >= 3)
    status = 'blank_candidate' if largest < 6 and significant <= 10 else 'residual_ink'
    return {'status': status, 'printed_anchor_overlap': round(overlap, 4), 'translation': [dx, dy],
            'largest_residual_component': largest, 'significant_residual_pixels': significant}
