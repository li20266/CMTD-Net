import numpy as np
import random
from scipy.ndimage import rotate, zoom


def crop_or_pad_center(vol, target_shape):
    d, h, w = vol.shape
    td, th, tw = target_shape
    if d > td:
        start_d = (d - td) // 2
        vol = vol[start_d:start_d + td, :, :]
    if h > th:
        start_h = (h - th) // 2
        vol = vol[:, start_h:start_h + th, :]
    if w > tw:
        start_w = (w - tw) // 2
        vol = vol[:, :, start_w:start_w + tw]
    pad_d = max(0, td - vol.shape[0])
    pad_h = max(0, th - vol.shape[1])
    pad_w = max(0, tw - vol.shape[2])
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        pad_width = [(pad_d // 2, pad_d - pad_d // 2),
                     (pad_h // 2, pad_h - pad_h // 2),
                     (pad_w // 2, pad_w - pad_w // 2)]
        vol = np.pad(vol, pad_width, mode='constant', constant_values=vol.min())
    return vol


def augment_3d(image, mask, angle_choices, scale_range):
    angle = random.choice(angle_choices)
    scale = random.uniform(*scale_range)
    D, H, W = image.shape
    zoom_factors = (scale, scale, scale)
    scaled_img = zoom(image, zoom_factors, order=3)
    scaled_mask = zoom(mask, zoom_factors, order=0)
    rotated_img = rotate(scaled_img, angle, axes=(1, 2), reshape=True, order=3, cval=-1.0)
    rotated_mask = rotate(scaled_mask, angle, axes=(1, 2), reshape=True, order=0, cval=0)
    final_img = crop_or_pad_center(rotated_img, (D, H, W))
    final_mask = crop_or_pad_center(rotated_mask, (D, H, W))
    return final_img, final_mask