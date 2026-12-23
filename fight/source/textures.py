"""Paints the repeating fabric and leather pictures with numpy, so no photos are needed."""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

N = 1024


def srgb(hex_):
    return np.array([int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def tile_noise(sigma, seed):
    r = np.random.default_rng(seed).standard_normal((N, N))
    g = gaussian_filter(r, sigma, mode="wrap")
    return g / g.std()


def save(path, a):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def height(path, h):
    """Bump heights are saved with 16 bits, because 8 bits would show as little stairs."""
    h = (h - h.min()) / (h.max() - h.min())
    Image.fromarray((h * 65535).astype(np.uint16)).save(path)


def plaid(out):
    """Tartan: the same stripe list is used across and down, then woven together thread by thread."""
    teal, dark, cream, line = (srgb(c) for c in ("#234B4C", "#122A2F", "#BFB294", "#0A181C"))
    stripe = np.zeros((N, 3))
    x = np.arange(N) / N
    for a, b, c in [(0, .30, teal), (.30, .52, dark), (.52, .82, cream), (.82, 1, teal)]:
        stripe[(x >= a) & (x < b)] = c
    for p in (.06, .10, .24, .60, .645, .74, .90, .94):
        stripe[np.abs(x - p) < .006] = line if p > .5 else cream * .8
    stripe = gaussian_filter(stripe, (2.0, 0), mode="wrap")
    yy, xx = np.mgrid[0:N, 0:N]
    twill = ((xx + yy) // 4) % 2                                   # diagonal weave: warp over, weft over
    warp, weft = stripe[xx], stripe[yy]
    fine = np.where(twill[..., None] == 0, warp, weft)
    soft = (warp + weft) / 2
    c = fine * .45 + soft * .55
    c = c * (1 + .05 * tile_noise(1.0, 1)[..., None]) * (1 + .06 * tile_noise(40, 2)[..., None])
    save(f"{out}/plaid_color.png", c)
    height(f"{out}/plaid_height.png", gaussian_filter(twill * 1.0, .8, mode="wrap") + .3 * tile_noise(1.5, 3))


def leather(out):
    """Pebbled grain from cell noise, with long scuffs."""
    rng = np.random.default_rng(5)
    pts = rng.random((1800, 2)) * N
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts, boxsize=N).query(np.stack(np.mgrid[0:N, 0:N], -1).reshape(-1, 2) + .0, k=2, workers=-1)
    cell = np.clip((d[:, 1] - d[:, 0]).reshape(N, N) / 9, 0, 1) ** .6
    h = cell + .25 * tile_noise(2, 6)
    wear = np.clip(tile_noise(60, 7) * .5 + tile_noise(14, 8) * .35, -1, 2)
    height(f"{out}/leather_height.png", gaussian_filter(h, 1, mode="wrap"))
    save(f"{out}/leather_wear.png", np.repeat((np.clip(.5 + wear * .28 + (cell - .6) * .15, 0, 1))[..., None], 3, -1))


def cloth(out):
    yy, xx = np.mgrid[0:N, 0:N]
    w = np.sin(xx * 2 * np.pi / 8) * np.cos(yy * 2 * np.pi / 8)
    folds = tile_noise(26, 11)
    warped = map_coordinates(tile_noise(14, 12), [(yy + folds * 10) % N, (xx * .35 + folds * 16) % N], order=1, mode="wrap")
    height(f"{out}/cloth_height.png", w * .35 + .2 * tile_noise(1.2, 13))
    height(f"{out}/fold_height.png", gaussian_filter(warped, 3, mode="wrap"))


def build(out):
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/fold_height.png"):
        plaid(out), leather(out), cloth(out)
    return out
