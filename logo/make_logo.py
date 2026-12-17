"""Builds the Quimera.jax logo from the original artwork logo/quimera-jax-v1.png (a chimera forming the letter Q:
goat head, lion head breathing circuit fire, serpent tail as the stroke of the Q).

The script removes the textured grey background (alpha matte with colour unmixing, so no grey fringe is left on the
edges and the glow of the fire stays translucent), and writes a light and a dark version with a transparent
background: logo/quimera-jax-logo.png and logo/quimera-jax-logo-dark.png.

Run from the repository folder: python logo/make_logo.py
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
TEXT_TOP = 1500                      # the wordmark lies below this row of the artwork
TEXT_LIGHT = np.array([27, 54, 84]) / 255.0
TEXT_DARK = np.array([232, 238, 246]) / 255.0
OUTPUT_WIDTH = 1400


def smoothstep(x, low, high):
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def matte(image):
    """Alpha and unmixed foreground colour of the artwork. image: float RGB in [0, 255]."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]

    def alpha_for(background):
        distance = np.linalg.norm(image - background, axis=-1)
        blue = smoothstep((b - r) - (background[..., 2] - background[..., 0]), 22, 48)      # the navy body
        fire = smoothstep((r - b) - (background[..., 0] - background[..., 2]), 22, 100)      # fire and its glow
        light = image.mean(axis=-1)
        shade = light - background.mean(axis=-1)
        # teeth, eyes, nose, text: darker than the background or nearly white (the pale halo of the artwork is neither)
        other = smoothstep(distance, 48, 80) * np.maximum(smoothstep(-shade, 15, 35), smoothstep(light, 205, 225))
        return np.maximum(np.maximum(blue, fire), other)

    flat = np.broadcast_to(np.median(image.reshape(-1, 3), axis=0), image.shape)
    alpha = alpha_for(flat)
    # local background colour: blur of the pixels that are certainly background
    sure = (ndimage.maximum_filter(alpha, size=25) < 0.02).astype(float)
    weight = ndimage.gaussian_filter(sure, 60) + 1e-6
    background = np.stack([ndimage.gaussian_filter(image[..., k] * sure, 60) / weight for k in range(3)], axis=-1)
    alpha = alpha_for(background)

    solid = alpha > 0.5
    # fill small enclosed gaps (light facets, highlights); the bowl of the Q and the loop of the snake stay open
    holes, count = ndimage.label(~solid)
    sizes = ndimage.sum(np.ones_like(holes), holes, index=np.arange(1, count + 1))
    cool = (b - r) - (background[..., 2] - background[..., 0])
    apart = ndimage.mean(cool, holes, index=np.arange(1, count + 1))
    small = np.isin(holes, 1 + np.flatnonzero((sizes < 5000) & (apart > 10)))     # gaps of background colour stay
    alpha = np.where(small, 1.0, alpha)
    # drop specks of background texture: small components that are not sparks of the fire
    parts, count = ndimage.label(alpha > 0.08)
    index = np.arange(1, count + 1)
    sizes = ndimage.sum(np.ones_like(parts), parts, index=index)
    warmth = ndimage.mean(r - b, parts, index=index)
    peak = ndimage.maximum(alpha, parts, index=index)
    centre = np.array(ndimage.center_of_mass(alpha, parts, index=index))
    spark = (warmth > 60) & (centre[:, 1] > 1350) & (centre[:, 0] < 1000)        # sparks next to the fire stay
    body = ndimage.mean(alpha, parts, index=index)
    speck = np.isin(parts, index[((sizes < 1500) | (peak < 0.6) | (body < 0.5)) & ~spark])
    alpha = np.where(speck, 0.0, alpha)
    alpha[1880:, 1700:] = 0.0                                                    # generator mark in the corner
    # pale halo caught between the horns of the goat: the neutral light patch around this point is background
    pale = (np.abs(cool) < 30) & (image.mean(axis=-1) > 150) & (alpha > 0.05)
    patches, _ = ndimage.label(pale)
    window = patches[300:400, 570:670]
    for label in np.unique(window[window > 0]):
        if (patches == label).sum() < 20000:
            alpha[ndimage.binary_dilation(patches == label, iterations=2)] = 0.0
    stray = ndimage.binary_dilation((r - b > 60) & (np.arange(alpha.shape[1])[None, :] < 1300), iterations=3)
    alpha[stray] = 0.0                                                           # orange specks away from the fire

    safe = np.maximum(alpha, 1e-3)[..., None]
    colour = np.clip((image - (1 - alpha[..., None]) * background) / safe, 0, 255)
    # thin glow of the fire: unmixing is noisy at low alpha, so the glow takes one clean orange
    warm = smoothstep(colour[..., 0] - colour[..., 2], 40, 110) * (1 - smoothstep(alpha, 0.25, 0.75))
    colour = colour * (1 - warm[..., None]) + np.array([238.0, 96.0, 40.0]) * warm[..., None]
    return alpha, colour / 255.0


def compose(alpha, colour, dark):
    colour = colour.copy()
    rows = np.arange(alpha.shape[0])[:, None] >= TEXT_TOP
    text = rows & np.ones_like(alpha, dtype=bool)
    colour[text] = TEXT_DARK if dark else TEXT_LIGHT
    if dark:
        # lift the navy body so it stands out on a dark page; the fire keeps its colour
        r, b = colour[..., 0], colour[..., 2]
        cool = smoothstep(b - r, -0.02, 0.10)[..., None] * (~text)[..., None]
        lifted = 1 - (1 - colour) ** 1.22
        lifted = lifted * 1.06 + 0.035
        colour = np.clip(colour * (1 - cool) + lifted * cool, 0, 1)
    rgba = np.dstack([colour, alpha])
    return Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA")


def main():
    image = np.asarray(Image.open(HERE / "quimera-jax-v1.png").convert("RGB")).astype(float)
    alpha, colour = matte(image)
    ys, xs = np.nonzero(alpha > 0.05)
    pad = 40
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, alpha.shape[1]),
           min(ys.max() + pad, alpha.shape[0]))
    for dark, name in ((False, "quimera-jax-logo.png"), (True, "quimera-jax-logo-dark.png")):
        picture = compose(alpha, colour, dark).crop(box)
        height = round(picture.height * OUTPUT_WIDTH / picture.width)
        picture.resize((OUTPUT_WIDTH, height), Image.LANCZOS).save(HERE / name, optimize=True)
        print("wrote", HERE / name, (OUTPUT_WIDTH, height))


if __name__ == "__main__":
    main()
