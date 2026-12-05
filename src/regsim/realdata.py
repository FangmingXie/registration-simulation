"""Load real image pairs (TRU-FACT example data) into centroid lists.

ImageJ ROI zips are read with `roifile`; each ROI is filled on the image grid and its centroid is the mean of the
filled pixels (as Soma-print's `Somaprint_ComputePeak` uses the mask). Coordinates are (x, y) in pixels.
"""
from pathlib import Path

import numpy as np
import roifile
import tifffile
from PIL import Image
from skimage.draw import polygon


def load_rois(zip_path, shape):
    """Centroids (N, 2) as (x, y) px and areas (N,) px of every ROI in an ImageJ zip, filled on a grid of `shape`."""
    rois = roifile.roiread(str(zip_path))
    cents, areas = [], []
    for i, r in enumerate(rois):
        xy = r.coordinates()
        rr, cc = polygon(xy[:, 1], xy[:, 0], shape)
        if len(rr) == 0:
            raise ValueError(f"ROI {i} ({r.name}) in {zip_path} fills no pixel inside an image of shape {shape}")
        cents.append((cc.mean(), rr.mean()))
        areas.append(len(rr))
    return np.array(cents, float), np.array(areas, float)


def load_image_2d(path):
    """2D image: max over channels for multi-channel TIFFs (CYX) and mean over RGB for colour files."""
    path = Path(path)
    if path.suffix.lower() in ('.tif', '.tiff'):
        a = tifffile.imread(path)
    else:
        a = np.asarray(Image.open(path))
    if a.ndim == 3 and a.shape[-1] == 3:
        return a.mean(axis=-1)
    if a.ndim == 3:
        return a.max(axis=0).astype(float)
    if a.ndim != 2:
        raise ValueError(f"Unexpected image shape {a.shape} in {path}")
    return a.astype(float)


def load_pair(invivo_image, invivo_roi, exvivo_image, exvivo_roi):
    """One in vivo / ex vivo pair: images and centroids in each image's own pixels."""
    img_a, img_b = load_image_2d(invivo_image), load_image_2d(exvivo_image)
    xy_a, area_a = load_rois(invivo_roi, img_a.shape)
    xy_b, area_b = load_rois(exvivo_roi, img_b.shape)
    return dict(img_a=img_a, img_b=img_b, xy_a=xy_a, xy_b=xy_b, area_a=area_a, area_b=area_b)
