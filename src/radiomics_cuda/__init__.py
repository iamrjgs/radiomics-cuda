"""radiomics-cuda public API.

THIS IS A PLACEHOLDER. Both functions return dummy numbers so that the validation
harness can run end to end. To plug in the real library:

  1. replace the two function bodies below (signatures are the contract);
  2. set ``IS_PLACEHOLDER = False``.

Nothing in ``validation/`` or ``tests/`` needs to change. While IS_PLACEHOLDER is
True, every result is reported as PLACEHOLDER and can never count as a pass.
"""
from __future__ import annotations

import numpy as np

from .feature_names import MAP_FEATURES, SHAPE2D_FEATURES, SHAPE_FEATURES

IS_PLACEHOLDER = True
__version__ = "0.0.0.dev0"


def extract_features(image, mask, spacing, settings, *, shape_mask=None, levels=None):
    """One value per feature for the whole ROI.

    image       float64 array, (z, y, x), already cropped and preprocessed
    mask        bool array, same shape: voxels used for intensity and texture
    spacing     (z, y, x) voxel size in mm
    settings    dict with PyRadiomics setting names (binWidth, binCount, force2D,
                distances, weightingNorm, ...) plus ``classes``: feature classes to compute
    shape_mask  bool array for shape features (IBSI "morphological mask"); default: mask
    levels      optional int array of gray levels (>= 1 inside mask). When given, use it
                as the discretised image and do no binning
    returns     {"glcm_Contrast": float, ...}; undefined features are NaN
    """
    classes = settings.get("classes")
    names = MAP_FEATURES + SHAPE_FEATURES + SHAPE2D_FEATURES
    return {n: 0.0 for n in names if classes is None or n.split("_")[0] in classes}


def extract_feature_maps(image, mask, spacing, settings, *, levels=None):
    """One map per feature: the value at voxel v describes the kernel centred on v.

    Same arguments as extract_features; ``settings`` also holds ``kernelRadius`` and
    ``maskedKernel``. With maskedKernel=True, gray levels are binned over the ROI and only
    ROI voxels count inside each kernel; with False, over the whole (cropped) image.
    returns     {"glcm_Contrast": float array shaped like image, ...}; 0 outside the ROI
    """
    classes = settings.get("classes")
    return {
        n: np.zeros(image.shape)
        for n in MAP_FEATURES
        if classes is None or n.split("_")[0] in classes
    }
