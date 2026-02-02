import numpy as np


def low_light(img):
    return (img * 0.5).clip(0, 255).astype(np.uint8)


def over_light(img):
    return (img * 1.5).clip(0, 255).astype(np.uint8)


def color_shift(img):
    img = img.astype(np.float32)
    img[..., 1] *= 0.8
    return img.clip(0, 255).astype(np.uint8)
