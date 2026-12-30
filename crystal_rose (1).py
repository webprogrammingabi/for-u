from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
BACKGROUND = (0, 0, 0)
SEED = 41
VIEW_WIDTH = 1.0

FRAME_WIDTH = 512.0
CAMERA_CENTER = (252.0, 446.0)

HEART_CENTER, HEART_SCALE, HEART_TILT, HEART_DEPTH = (266.0, 168.0), 11.2, 13.0, 92.0
FACET_RINGS = ((1.00, 46), (0.90, 32), (0.75, 22), (0.55, 14), (0.30, 7))
FACET_STRAY, FACET_DENT = 0.22, 9.0
HEART_YAW = -3.78
GLASS_LIGHT, GLASS_RIM, GLASS_GLINT, GLASS_LINE = 0.050, 0.46, 1.25, 0.40
BACK_LIGHT, CLEAR_LIGHT = 0.50, 0.22
GLINT_POWER = 16
GLINT_LIGHTS = ((-0.747, -0.338, 1.00), (0.847, 0.032, 0.65), (-0.002, 0.832, 0.40))
OUTLINE_WIDTH = 0.9

ROSE_PLACE, ROSE_SIZE, ROSE_AXIS, ROSE_SPIN = (246.0, 294.0), 196.0, (0.16, -0.80, 0.60), 3.6
ROSE_SPREAD, ROSE_REACH = 0.40, 1.05
ROSE_GLOW, SILK = 0.873, 1.8
POSE_SHIFT = (-1.19, 1.17)
PETAL_LAYERS = ((0.00, 2), (0.15, 3), (0.32, 3), (0.52, 4), (0.76, 4), (1.00, 5))
PETAL_STRAY, LEAN_STRAY = 0.22, 0.12
PETAL_RUFFLE, PETAL_POINT, PETAL_ROLL = 0.022, 0.12, 0.14
FOLD_SHADOW = 0.62
SUPERSAMPLE = 2
ROSE_LIGHT, HEART_LIGHT, RIM_WIDTH, RIM_LIGHT, RIM_FLOW = 0.86, 0.16, 1.2, 0.85, 0.45

GLASS, PINK, STEM, LEAF = range(4)
STRIPS = (
    (STEM, 0, 0.0, ((236, 912, 3.0, 0), (256, 826, 3.0, 0), (265, 758, 3.4, 0), (268, 690, 3.2, 0), (262, 640, 3.6, 0), (265, 575, 3.3, 0), (263, 510, 3.8, 0), (252, 438, 3.6, 0), (243, 372, 4.2, 0), (237, 305, 5.0, 0))),
    (LEAF, 0, 0.0, ((262, 548, 0, 0), (254, 535, 6, -3), (247, 524, 4, -2), (241, 514, 0, 0))),
    (LEAF, 0, 0.0, ((264, 636, 0, 0), (272, 620, 6, 4), (281, 606, 5, 3), (291, 592, 0, 0))),
    (LEAF, 0, 0.0, ((266, 694, 0, 0), (274, 674, 8, 4), (283, 656, 6, 3), (292, 638, 0, 0))),
    (LEAF, 0, 0.0, ((268, 758, 0, 0), (260, 742, 7, -3), (255, 726, 6, -2), (252, 707, 0, 0))),
    (GLASS, 1, 7.0, ((214, 912, 12, 5), (224, 868, 15, 9), (254, 828, 9, 13), (296, 794, 5, 11), (324, 746, 9, 5), (308, 690, 23, -8), (254, 640, 16, -21), (202, 590, 17, -14), (176, 540, 15, -2), (188, 484, 9, 4), (218, 430, 7, 4), (240, 372, 5, 2))),
    (GLASS, 1, 6.0, ((298, 742, 0, 1), (338, 704, 2, 3), (364, 650, 4, 1), (368, 596, 5, -1), (350, 536, 7, -3), (322, 474, 9, -4), (284, 418, 10, -4), (244, 370, 5, -2))),
    (GLASS, 2, 4.0, ((242, 364, 1, 10), (196, 348, 3, 14), (138, 342, 4, 15), (82, 356, 14, 15), (44, 392, 17, 7), (50, 434, 19, -12), (92, 458, 7, 21), (138, 446, 5, 25), (186, 414, 9, 15), (242, 368, 3, 9))),
    (GLASS, 2, 4.0, ((242, 364, 1, 9), (282, 344, 5, 15), (330, 318, 8, 20), (378, 304, 12, 17), (402, 332, 14, 2), (404, 376, 18, -4), (392, 414, 10, 18), (348, 410, 3, 20), (298, 390, 4, 15), (242, 368, 2, 8))),
    (GLASS, 1, 3.0, ((242, 366, 3, 5), (268, 392, 15, -9), (298, 424, 23, -17), (338, 462, 31, -19))),
    (GLASS, 2, 2.0, ((242, 366, 3, 6), (214, 344, 8, 15), (184, 342, 14, 14), (186, 384, 16, -4), (214, 404, 12, 11), (242, 370, 4, 6))),
    (PINK, 1, 3.5, ((236, 324, 1, 8), (196, 286, -8, 13), (152, 240, -10, 15), (110, 204, -7, 15), (68, 184, 0, 13), (38, 196, 10, 6), (36, 240, 0, 0))),
    (PINK, 1, 3.5, ((238, 322, 1, 7), (296, 296, 4, 13), (356, 268, 4, 14), (412, 240, 4, 11), (452, 236, -4, 11), (474, 268, -10, 3), (444, 314, 0, 0))),
    (PINK, 1, 2.0, ((238, 332, 1, 6), (204, 322, 3, 9), (170, 306, 2, 6), (132, 300, 0, 0))),
    (PINK, 1, 2.0, ((238, 332, 1, 6), (276, 314, 2, 10), (322, 306, 2, 7), (372, 312, 0, 0))),
)
STRIP_LIGHT = (0.34, 0.46, 0.95, 0.95)
STRIP_RIM = (0.72, 0.85, 0.35, 0.80)
STRIP_SHEEN, STRIP_FLOW, STRIP_DUST = 1.10, 1.10, 0.14
STRIP_COVER = 0.30
KNOT, KNOT_LIGHT = (242.0, 366.0), 0.695

STARS = (
    (373, 70, 46, 1.0, 0.28), (45, 320, 50, 1.0, 0.87), (470, 396, 52, 1.0, 0.23), (178, 506, 38, 0.9, 0.82),
    (63, 241, 32, 0.8, 0.22), (378, 626, 34, 0.8, 0.37), (130, 604, 24, 0.6, 1.00), (160, 27, 24, 0.9, 0.22),
    (397, 330, 20, 0.9, 0.53), (452, 176, 18, 0.5, 0.51), (92, 742, 26, 0.6, 0.22), (420, 780, 30, 0.7, 0.94),
)
STAR_LIGHT, STAR_THIN = 2.0, 0.95
SPARKLES, SPARKLE_LIGHT, SPARKLE_SIZE = 46, 2.0, (6.0, 13.0)
MOTES, MOTE_LIGHT, MOTE_RISE = 90, 0.19, 250.0
SMOKE_LIGHT, SMOKE_LINES, HALO_LIGHT = 0.68, (2, 5), 0.16

ROSE_COLORS = ((96, 14, 42), (232, 78, 118), (255, 158, 182), (255, 120, 150))
RIM_COLOR = (255, 232, 238)
GLASS_COLORS = ((206, 218, 246), (232, 214, 246), (255, 206, 224), (244, 246, 255), (190, 206, 240))
LINE_COLOR = (255, 226, 238)
STRIP_COLORS = (((172, 154, 188), (252, 238, 252)), ((226, 92, 128), (255, 214, 226)), ((150, 66, 92), (255, 196, 212)), ((236, 62, 118), (255, 190, 212)))
SMOKE_PINK, SMOKE_GREY, HALO_COLOR = (120, 52, 86), (88, 82, 112), (190, 62, 104)
STAR_COLOR, STAR_CORE, SPARKLE_COLOR, MOTE_COLOR = (255, 110, 170), (255, 236, 246), (255, 232, 244), (255, 150, 186)

CHAR_SIZE = 6.75
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.58
BRIGHTNESS = 1.22
SHARPNESS = 0.75
GLOW_INTENSITY = 0.962
GLOW_TINT = 0.15
EDGE_CONTRAST, EDGE_SHARE = 0.09, 0.30
EDGE_FILL = 0.35
EDGE_LIGHT = 1.10
DARKEST_LETTER = 0.030
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"
HUD_SIZE, HUD_MARGIN = 26, 56
USERNAME = "diamondart.dev"
HUD_COLOR = (225, 225, 230)
HUD_DIM = (142, 112, 128)

BLOOM_SCALE = 4
BLOOM_RADII = (2, 7, 22)
BLOOM_GAINS = (0.26, 0.26, 0.32)
BLOOM_THRESHOLD = 0.28
BLOOM_CEILING = 1.1
BLOOM_TINT = (1.0, 0.70, 0.86)

SMOKE_M, GLASS_M, PETAL_M, STEM_M, SPARK_M = range(5)
WORDS = {
    SMOKE_M: "mist",
    GLASS_M: "crystal",
    PETAL_M: "rose",
    STEM_M: "light",
    SPARK_M: "*+\u00b7",
}
EDGE_CHARS = "/\\|_-=()[]<>^v~'`\",.:;+*LJTYV7rjilcoxzbdpq"
LUMA = np.array([0.30, 0.59, 0.11], np.float32)
TAU = 2 * math.pi


def tone(color) -> np.ndarray:
    return np.array(color, np.float32) / 255.0


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(first, second, amount) -> np.ndarray:
    amount = np.asarray(amount, np.float32)
    return first + (second - first) * amount[..., None]


def spline(points, t: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float32)
    padded = np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
    place = np.clip(t, 0.0, 1.0) * (len(points) - 1)
    index = np.minimum(place.astype(np.int64), len(points) - 2)
    f = (place - index).astype(np.float32)[..., None]
    a, b, c, d = (padded[index + k] for k in range(4))
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def value_noise(x, y, seed: int) -> np.ndarray:
    table = np.random.default_rng(seed).random((64, 64)).astype(np.float32)
    column, row = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - column, y - row
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    corner = lambda i, j: table[(row + j) % 64, (column + i) % 64]
    return (corner(0, 0) * (1 - fx) + corner(1, 0) * fx) * (1 - fy) + (corner(0, 1) * (1 - fx) + corner(1, 1) * fx) * fy


def fbm(x, y, octaves: int, seed: int) -> np.ndarray:
    total = sum(value_noise(x * 2 ** i, y * 2 ** i, seed + i) * 0.5 ** i for i in range(octaves))
    return total / sum(0.5 ** i for i in range(octaves))


def box_blur(image: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * image.ndim
    pad[axis] = (radius + 1, radius)
    total = np.cumsum(np.pad(image, pad), axis=axis, dtype=np.float32)
    size, width = image.shape[axis], 2 * radius + 1
    high = np.take(total, np.arange(width, width + size), axis=axis)
    return ((high - np.take(total, np.arange(size), axis=axis)) / width).astype(np.float32)


def soft_blur(image: np.ndarray, radius: int) -> np.ndarray:
    for _ in range(3):
        image = box_blur(box_blur(image, radius, 0), radius, 1)
    return image


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, np.float32)
    return vector / np.linalg.norm(vector)


def facing(axis, spin: float) -> np.ndarray:
    normal = unit(axis)
    side = unit(np.cross((0.0, 0.0, 1.0) if abs(normal[1]) > 0.8 else (0.0, 1.0, 0.0), normal))
    up = np.cross(normal, side)
    c, s = math.cos(spin), math.sin(spin)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32) @ np.stack([side, up, normal]).astype(np.float32)


def surface_normals(place: np.ndarray) -> np.ndarray:
    normal = np.cross(np.gradient(place, axis=0), np.gradient(place, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    return normal * np.where(normal[..., 2:] < 0, -1.0, 1.0)


def gather(x, y, weight, width: int, height: int) -> np.ndarray:
    x, y = x - 0.5, y - 0.5
    column, row = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - column, y - row
    total = np.zeros(width * height, np.float64)
    for right, down in ((0, 0), (1, 0), (0, 1), (1, 1)):
        col, line = column + right, row + down
        inside = (col >= 0) & (col < width) & (line >= 0) & (line < height)
        part = weight * (fx if right else 1 - fx) * (fy if down else 1 - fy)
        total += np.bincount((line * width + col)[inside], part[inside], width * height)
    return total.astype(np.float32)


def rose_profile(layer: float, spread: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 1, 96)
    lean = math.radians(-9 * (1 - layer) + spread * (5 + 64 * layer ** 1.25))
    curl = math.radians(spread * (20 + 72 * layer ** 1.3))
    angle = math.radians(80) * (1 - smoothstep(0, 0.40, u)) + lean * smoothstep(0.08, 0.55, u) + curl * smoothstep(0.66, 1.0, u)
    length = (0.60 + 0.42 * layer) / len(u)
    radius = 0.14 * layer * (0.5 + 0.5 * spread) + length * np.cumsum(np.sin(angle))
    radius *= 0.42 + 0.58 * smoothstep(0.0, 0.24, layer)
    return u, radius, 0.05 * (1 - layer) + length * np.cumsum(np.cos(angle))


def rose_petal(u, v, layer: float, around: float, spread: float, wave, size: float) -> np.ndarray:
    spots, radii, heights = rose_profile(layer, spread)
    ripple = np.sin(4.4 * v + wave[0]) + 0.6 * np.sin(9.5 * v + wave[1])
    tip = 1 - (0.10 + 0.20 * layer) * np.abs(v) ** 3 - PETAL_POINT * layer * (1 - np.exp(-(v / 0.30) ** 2))
    along = u * tip
    half = math.radians(118 - 66 * layer ** 0.8) * (0.52 + 0.48 * smoothstep(0.0, 0.6, u))
    angle = around + half * v
    ruffle = PETAL_RUFFLE * (0.4 + layer) * ripple * u ** 4
    spiral = 1 + 0.17 * v * (1 - 0.45 * layer) + 0.10 * layer * v ** 4 * u ** 2
    radius = size * (np.interp(along, spots, radii) * spiral + ruffle)
    height = size * (np.interp(along, spots, heights) + 0.8 * ruffle - PETAL_ROLL * spread * layer * np.abs(v) ** 3 * u ** 3)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), height], -1).astype(np.float32)


class Rose:
    def __init__(self, k: float):
        self.size, self.detail = ROSE_SIZE, k
        self.reach = ROSE_REACH * self.size
        self.side = math.ceil(2 * self.reach * self.detail)
        fine, scale = self.side * SUPERSAMPLE, self.detail * SUPERSAMPLE
        self.image = np.zeros((fine * fine, 7), np.float32)
        self.height = np.full(fine * fine, -np.inf, np.float32)
        self.top = np.empty(fine * fine, np.int64)
        self.lines = np.zeros(self.side * self.side, np.float32)
        rng, matrix = np.random.default_rng((SEED, 10)), facing(ROSE_AXIS, ROSE_SPIN)
        for level, (layer, count) in enumerate(PETAL_LAYERS):
            for petal in range(count):
                around = TAU * (petal + 0.5 * (level % 2)) / count + 0.8 * level + PETAL_STRAY * (0.4 + 0.6 * layer) * rng.normal()
                self._petal(rng.uniform(0, TAU, 6), rng.uniform(-1, 1, 3), layer, around, matrix, scale)
        self._shade_folds(fine, scale * self.size / 200)
        image = self.image.reshape(self.side, SUPERSAMPLE, self.side, SUPERSAMPLE, 7).mean(axis=(1, 3))
        self.layers = np.concatenate([image, self.lines.reshape(self.side, self.side, 1)], -1).reshape(-1, 8)
        solid = self.layers[:, 3] > 0
        self.near = solid.copy()
        for step in (1, self.side, self.side + 1):
            self.near[:-step] |= solid[step:]
        self.image = self.height = self.top = self.lines = None

    def _petal(self, wave, chance, layer: float, around: float, matrix, scale: float) -> None:
        size = self.size * (1 + 0.05 * chance[0])
        rows, columns = (max(26, round(side * size * scale)) for side in (0.85 + 0.15 * layer, 0.80 + 1.10 * layer))
        u, v = np.meshgrid(np.linspace(0.10 * (1 - layer), 1, rows, dtype=np.float32), np.linspace(-1, 1, columns, dtype=np.float32), indexing="ij")
        place = rose_petal(u, v, layer, around, ROSE_SPREAD * (1 + LEAN_STRAY * chance[1] * (0.3 + layer)), wave, size)
        place = place @ matrix
        light = np.clip(0.34 + 0.62 * (surface_normals(place) @ unit((-0.45, -0.62, 0.62))) + 0.10 * chance[2] + 0.16 * (u - 0.4), 0, 1.1)
        shadow, body, pale, warm = (tone(color) for color in ROSE_COLORS)
        color = mix(mix(shadow, body, smoothstep(0.05, 0.45, light)), pale, smoothstep(0.45, 0.95, light + 0.30 * (u - 0.55)))
        gleam = smoothstep(0.62, 0.70, light + 0.12 * np.sin(5.2 * v + 3 * u + wave[2])) * smoothstep(0.35, 0.6, u)
        color = color * (0.40 + 0.62 * light)[..., None] + 0.13 * gleam[..., None] * tone(RIM_COLOR)
        color = color + HEART_LIGHT * ((1 - 0.6 * layer) * smoothstep(1.0, 0.2, u))[..., None] * warm
        half = 0.62 * size * (0.35 + 0.65 * layer)
        border = np.minimum((1 - np.abs(v)) * half, (1 - u) * 0.8 * size)
        rim = np.exp(-(border / RIM_WIDTH) ** 2) * (0.55 + 0.45 * np.sin(2.6 * v + wave[4])) * smoothstep(0.2, 0.6, u)
        swirl = wave[3] + 2.4 * v
        paint = np.empty((*u.shape, 7), np.float32)
        paint[..., :3], paint[..., 3] = ROSE_LIGHT * color, 1
        paint[..., 4], paint[..., 5], paint[..., 6] = rim, rim * np.cos(swirl), rim * np.sin(swirl)
        area = np.full(u.size, 0.7 * size / rows * 2 * half / columns * self.detail ** 2, np.float32)
        self._cover(place.reshape(-1, 3), paint.reshape(-1, 7), area, scale)

    def _cover(self, place, paint, area, scale: float) -> None:
        fine = self.side * SUPERSAMPLE
        cell = ((place[:, :2] + self.reach) * scale).astype(np.int64)
        inside = ((cell >= 0) & (cell < fine)).all(axis=1)
        place, paint, cell, area = place[inside], paint[inside], cell[inside], area[inside]
        coarse = cell[:, 1] // SUPERSAMPLE * self.side + cell[:, 0] // SUPERSAMPLE
        self.lines += np.bincount(coarse, paint[:, 4] * area, self.side ** 2).astype(np.float32)
        flat, order = cell[:, 1] * fine + cell[:, 0], np.argsort(place[:, 2], kind="stable")
        self.top[flat[order]] = order
        chosen = order[(self.top[flat[order]] == order) & (place[order, 2] >= self.height[flat[order]])]
        self.image[flat[chosen]], self.height[flat[chosen]] = paint[chosen], place[chosen, 2]

    def _shade_folds(self, fine: int, scale: float) -> None:
        filled = np.flatnonzero(np.isfinite(self.height))
        tall = self.height[filled] - self.height[filled].min()
        depth = np.zeros((fine, fine, 2), np.float32)
        depth.reshape(-1, 2)[filled] = np.stack([tall, np.ones_like(tall)], -1)
        dark = np.zeros(len(filled), np.float32)
        for radius, reach, weight in ((2.0, 9.0, 0.60), (6.0, 24.0, 0.60)):
            soft = soft_blur(depth, max(1, round(radius * scale))).reshape(-1, 2)[filled]
            dark += weight * np.clip((soft[:, 0] / np.maximum(soft[:, 1], 1e-3) - tall) / reach, 0, 1)
        dark = np.clip(dark, 0, 1)[:, None] * FOLD_SHADOW
        self.image[filled, :3] *= 1 - dark * np.array([0.62, 1.0, 0.86], np.float32)

    def sample(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip((x + self.reach) * self.detail - 0.5, 0, self.side - 1.01).ravel()
        y = np.clip((y + self.reach) * self.detail - 0.5, 0, self.side - 1.01).ravel()
        column, row = x.astype(np.int64), y.astype(np.int64)
        flat = row * self.side + column
        seen = np.flatnonzero(self.near[flat])
        flat, fx, fy = flat[seen], (x - column)[seen, None].astype(np.float32), (y - row)[seen, None].astype(np.float32)
        upper = self.layers[flat] * (1 - fx) + self.layers[flat + 1] * fx
        lower = self.layers[flat + self.side] * (1 - fx) + self.layers[flat + self.side + 1] * fx
        return seen, upper * (1 - fy) + lower * fy


def heart_outline(count: int) -> np.ndarray:
    t = np.linspace(0, TAU, 2000)
    line = np.stack([16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)], -1)
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    place = np.linspace(0, length[-1], count, endpoint=False)
    return np.stack([np.interp(place, length, line[:, 0]), -np.interp(place, length, line[:, 1])], -1)


class Crystal:
    def __init__(self):
        rng = np.random.default_rng((SEED, 20))
        front, back = self._shell(rng, 1.0), self._shell(rng, -0.8)
        self.corners = np.concatenate([back, front]).astype(np.float32)
        self.front = np.arange(len(self.corners)) >= len(back)
        count = len(self.corners)
        rng.normal(size=(count, 7)), rng.random((count, 2))  # rastgele sayıların sırasını korur
        self.body, self.grade = rng.uniform(0.25, 1.35, count), rng.uniform(0.35, 1.45, (count, 3))
        self.color = np.array([tone(GLASS_COLORS[i]) for i in rng.integers(0, len(GLASS_COLORS), count)])
        self.twinkle = (0.5 + 0.5 * np.cos(TAU * (rng.random(count) - rng.integers(1, 4, count) / 11))) ** 6

    @staticmethod
    def _shell(rng, side: float) -> np.ndarray:
        c, s = math.cos(math.radians(HEART_TILT)), math.sin(math.radians(HEART_TILT))
        rings, turns = [], []
        for number, (size, count) in enumerate(FACET_RINGS):
            stray = 0 if number == 0 else FACET_STRAY
            turn = (np.arange(count) + 0.5 * (number % 2) + stray * rng.uniform(-1, 1, count)) / count
            line = heart_outline(720)[np.round(turn * 720).astype(int) % 720] * HEART_SCALE
            size = size * (1 + 0.25 * stray * rng.uniform(-1, 1, count))
            flat = line * size[:, None]
            deep = side * (HEART_DEPTH * np.sqrt(np.clip(1 - size ** 2, 0, 1)) + (rng.normal(0, FACET_DENT, count) if number else 0))
            rings.append(np.stack([flat[:, 0] * c - flat[:, 1] * s, flat[:, 0] * s + flat[:, 1] * c, np.broadcast_to(deep, count)], -1))
            turns.append(turn)
        facets = []
        for (outer, inner), (first, second) in zip(zip(rings, rings[1:]), zip(turns, turns[1:])):
            i = j = 0
            while i < len(outer) or j < len(inner):
                a, b = outer[i % len(outer)], inner[j % len(inner)]
                next_outer = first[i % len(outer)] + i // len(outer) + 1 / len(outer)
                next_inner = second[j % len(inner)] + j // len(inner) + 1 / len(inner)
                if j >= len(inner) or (i < len(outer) and next_outer <= next_inner):
                    facets.append((a, outer[(i + 1) % len(outer)], b))
                    i += 1
                else:
                    facets.append((a, inner[(j + 1) % len(inner)], b))
                    j += 1
        last, top = rings[-1], np.array([0.0, 0.0, side * HEART_DEPTH])
        return np.array(facets + [(last[i], last[(i + 1) % len(last)], top) for i in range(len(last))])

    def pose(self) -> np.ndarray:
        x, y, z = np.moveaxis(self.corners, -1, 0)
        yaw = math.radians(HEART_YAW)
        return np.stack([x * math.cos(yaw) + z * math.sin(yaw), y, z * math.cos(yaw) - x * math.sin(yaw)], -1)

    def shine(self, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        normal = np.cross(place[:, 1] - place[:, 0], place[:, 2] - place[:, 0])
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        normal = normal * np.where(normal[:, 2:] < 0, -1, 1)
        glint = sum(power * np.clip(normal @ unit((x, y, 0.75)), 0, 1) ** GLINT_POWER for x, y, power in GLINT_LIGHTS)
        slope = 1 - normal[:, 2]
        light = (GLASS_LIGHT + GLASS_RIM * slope) * self.body + GLASS_GLINT * glint * (0.16 + 0.84 * np.clip(1.6 * slope, 0, 1)) * (0.45 + 0.55 * self.body)
        light = light + 0.34 * self.twinkle * (0.15 + slope)
        clear = np.where(self.front, CLEAR_LIGHT + (1 - CLEAR_LIGHT) * smoothstep(0.10, 0.42, slope), 1.0)
        return light * clear, clear * GLASS_LINE * (0.16 + 1.5 * slope + 0.9 * glint)


class Strips:
    def __init__(self, k: float):
        rng, parts = np.random.default_rng((SEED, 30)), []
        for number, (kind, anchor, swing, points) in enumerate(STRIPS):
            points = np.array(points, np.float32)
            if kind == STEM:
                points[:, 3] = 0.12 * points[:, 2]
            length = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum()
            wide = 2 * np.linalg.norm(points[:, 2:], axis=1).max()
            t, v = np.meshgrid(np.linspace(0, 1, math.ceil(1.45 * length * k), dtype=np.float32), np.linspace(-1, 1, max(6, math.ceil(1.45 * wide * k)), dtype=np.float32), indexing="ij")
            line = spline(points, t[:, 0])
            for _ in range(8):
                line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
            place = line[:, None, :2] + line[:, None, 2:] * v[..., None]
            along, across = np.gradient(place, axis=0), np.gradient(place, axis=1)
            area = np.abs(along[..., 0] * across[..., 1] - along[..., 1] * across[..., 0]) * k * k
            half = np.linalg.norm(line[:, 2:], axis=1)[:, None]
            step = np.linalg.norm(along, axis=-1) * np.linalg.norm(across, axis=-1) * k * k
            turned = 1 - np.clip(area / np.maximum(step, 1e-6), 0, 1)
            dark, pale = (tone(color) for color in STRIP_COLORS[kind])
            band = (0.5 + 0.5 * np.sin(9.5 * t * length / 260 + 1.1 * v + number)) ** 3
            sheen = np.clip(0.18 + 0.75 * band + 0.55 * turned, 0, 1.4)
            if kind == STEM:
                sheen = np.exp(-((v + 0.3) / 0.45) ** 2) + 0.4 * np.exp(-((np.sin(length * t / 21)) / 0.10) ** 2)
            dust = smoothstep(0.80, 0.94, value_noise(t * length / 2.4, v * wide / 4.8 + 7 * number, SEED + 6)) * (kind == GLASS)
            rim = np.exp(-((1 - np.abs(v)) * half / 0.75) ** 2)
            light = STRIP_LIGHT[kind] * (0.35 + STRIP_SHEEN * sheen)
            color = mix(dark, pale, np.clip(sheen, 0, 1)) * light[..., None] + (STRIP_RIM[kind] * rim + STRIP_DUST * dust)[..., None] * pale
            weight = np.minimum(area + 0.12 * step, 1.3)
            hold = (np.zeros_like(t), (1 - t) if number in (5, 6) else t, np.clip(np.sin(math.pi * t), 0, 1))[anchor]
            shape = t.size
            parts.append((place.reshape(-1, 2), (color * weight[..., None]).reshape(-1, 3), weight.ravel(), t.ravel(), (swing * hold ** 1.2).ravel(),
                          np.full(shape, rng.random()), np.full(shape, kind)))
        columns = [np.concatenate(part) for part in zip(*parts)]
        self.place, self.color, self.weight, self.share, self.swing, self.twist = (part.astype(np.float32) for part in columns[:6])
        self.kind = columns[6]

    def light(self):
        wave = TAU * (1.4 * self.share + self.twist + 0.091)
        place = self.place + self.swing[:, None] * np.stack([np.sin(wave), 0.6 * np.cos(wave + 1.1)], -1)
        shine = (0.5 + 0.5 * np.cos(TAU * (self.share + self.twist + 0.182))) ** 14
        return place, self.color * (0.86 + STRIP_FLOW * shine)[:, None]


class Mist:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        u, w = x / FRAME_WIDTH + 3, y / FRAME_WIDTH + 3
        first, second = fbm(u * 1.6, w * 1.6, 4, 21), fbm(u * 1.6 + 5.2, w * 1.6 + 1.3, 4, 23)
        self.wide = fbm(u * 1.5 + 1.4 * first, w * 1.0 + 1.2 * second, 4, 25)
        self.thin = fbm(u * 2.4 + 1.6 * second, w * 1.0 - 0.8 * first + 2, 4, 29)
        self.drift = fbm(u * 2, w * 2, 3, 31) - 0.5, fbm(u * 2 + 3.3, w * 2, 3, 37) - 0.5
        self.halo = np.exp(-((x - HEART_CENTER[0]) / 215) ** 2 - ((y - HEART_CENTER[1] - 20) / 200) ** 2)
        self.aura = np.clip(self.halo + 0.55 * np.exp(-((x - 255) / 170) ** 2 - ((y - 560) / 330) ** 2), 0, 1)
        self.color = mix(tone(SMOKE_PINK), tone(SMOKE_GREY), smoothstep(0.38, 0.64, fbm(u * 1.8 + 9, w * 1.8, 3, 43)))

    def light(self) -> np.ndarray:
        along, across = self.drift
        veil = 0.5 + 0.5 * np.cos(TAU * SMOKE_LINES[0] * self.wide + 1.6 * (0.841 * along - 0.541 * across) + 0.571)
        wisp = (0.5 + 0.5 * np.cos(TAU * SMOKE_LINES[1] * self.thin + 1.4 * (0.841 * across + 0.541 * along) + 1.142)) ** 4
        strength = SMOKE_LIGHT * self.aura ** 1.3 * (0.12 + 0.60 * veil ** 2 + 0.40 * wisp * veil)
        return (self.color * strength[..., None] + HALO_LIGHT * self.halo[..., None] ** 2 * tone(HALO_COLOR)).astype(np.float32)


class Scene:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.k = width / (FRAME_WIDTH * VIEW_WIDTH)
        self.rose, self.crystal, self.strips = Rose(self.k), Crystal(), Strips(self.k)
        rows, columns = math.ceil(height / CELL_SAMPLES[1]), math.ceil(width / CELL_SAMPLES[0])
        x = ((np.arange(columns) + 0.5) * CELL_SAMPLES[0] - width / 2) / self.k + CAMERA_CENTER[0]
        y = ((np.arange(rows) + 0.5) * CELL_SAMPLES[1] - height / 2) / self.k + CAMERA_CENTER[1]
        self.mist = Mist(*np.meshgrid(x.astype(np.float32), y.astype(np.float32)))
        rng = np.random.default_rng((SEED, 5))
        edge = heart_outline(SPARKLES) * HEART_SCALE * rng.uniform(0.45, 1.12, SPARKLES)[:, None]
        self.sparkle_place = edge + HEART_CENTER
        self.sparkle_place[::3] = rng.uniform((60, 340), (440, 800), (len(self.sparkle_place[::3]), 2))
        self.sparkle_glow = (0.5 + 0.5 * np.cos(TAU * (rng.random(SPARKLES) - rng.integers(3, 7, SPARKLES) / 11))) ** 7
        self.sparkle_size = rng.uniform(*SPARKLE_SIZE, SPARKLES)
        rng.random(SPARKLES)  # rastgele sayıların sırasını korur
        self.mote_height = (rng.random(MOTES) - rng.integers(1, 3, MOTES) / 11) % 1.0
        self.mote_side, self.mote_wave = rng.normal(0, 1, MOTES), rng.uniform(0, TAU, MOTES)

    def project(self, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return ((place[..., 0] - CAMERA_CENTER[0]) * self.k + self.width / 2, (place[..., 1] - CAMERA_CENTER[1]) * self.k + self.height / 2)

    def _gather(self, place: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return gather(*self.project(place), weight, self.width, self.height)

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        mist = self.mist.light()
        mist = np.repeat(np.repeat(mist, CELL_SAMPLES[1], 0)[:self.height], CELL_SAMPLES[0], 1)[:, :self.width]
        self.image = mist.copy()
        self.kind = np.full((self.height, self.width), SMOKE_M, np.uint8)
        place = self.crystal.pose()
        light, line = self.crystal.shine(place)
        place = place[..., :2] + HEART_CENTER + POSE_SHIFT
        self._facets(place, light, line, ~self.crystal.front)
        self._rose()
        self._facets(place, light, line, self.crystal.front)
        self._strips()
        self._motes()
        self._stars()
        return self.image, self.kind

    def _facets(self, place, light, line, chosen) -> None:
        x, y = self.project(place)
        back = 1.0 if chosen[-1] else BACK_LIGHT
        thin = max(0.75, OUTLINE_WIDTH * self.k)
        for i in np.flatnonzero(chosen & (light + line > 0.004)):
            left, right = max(0, math.floor(x[i].min()) - 1), min(self.width, math.ceil(x[i].max()) + 2)
            top, bottom = max(0, math.floor(y[i].min()) - 1), min(self.height, math.ceil(y[i].max()) + 2)
            turned = (x[i, 1] - x[i, 0]) * (y[i, 2] - y[i, 0]) - (x[i, 2] - x[i, 0]) * (y[i, 1] - y[i, 0])
            if left >= right or top >= bottom or abs(turned) < 0.5:
                continue
            across, down = np.arange(left, right, dtype=np.float32) + 0.5, np.arange(top, bottom, dtype=np.float32)[:, None] + 0.5
            nearest, level = None, 0.0
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                area = ((x[i, c] - x[i, b]) * (down - y[i, b]) - (across - x[i, b]) * (y[i, c] - y[i, b])) / turned
                depth = area * abs(turned) / max(math.hypot(x[i, c] - x[i, b], y[i, c] - y[i, b]), 1e-3)
                nearest = depth if nearest is None else np.minimum(nearest, depth)
                level = level + area * self.crystal.grade[i, a]
            inside = np.clip(nearest + 0.5, 0, 1)
            fill = inside * np.clip(level, 0.1, 1.6) * light[i] * back
            edge = inside * np.exp(-(nearest / thin) ** 2) * line[i] * back
            spot = self.image[top:bottom, left:right]
            spot *= (1 - np.clip(0.55 * fill, 0, 0.6))[..., None]
            spot += fill[..., None] * self.crystal.color[i] + edge[..., None] * tone(LINE_COLOR)
            self.kind[top:bottom, left:right][(inside > 0.5) & (fill + edge > 0.05)] = GLASS_M

    def _rose(self) -> None:
        rose = self.rose
        center = np.array(ROSE_PLACE, np.float32) + np.array(POSE_SHIFT, np.float32)
        (left, right), (top, bottom) = self.project(center[None] + rose.reach * np.array([[-1], [1]], np.float32))
        left, right = max(0, int(left)), min(self.width, int(right) + 1)
        top, bottom = max(0, int(top)), min(self.height, int(bottom) + 1)
        x = (np.arange(left, right, dtype=np.float32) + 0.5 - self.width / 2) / self.k + CAMERA_CENTER[0] - center[0]
        y = (np.arange(top, bottom, dtype=np.float32) + 0.5 - self.height / 2) / self.k + CAMERA_CENTER[1] - center[1]
        x, y = np.meshgrid(x, y)
        far = np.clip(-y / rose.size, 0, 1) ** 2
        seen, data = rose.sample(x - SILK * far * np.sin(3 * y / rose.size - 0.571), y - SILK * far * np.sin(3 * x / rose.size + 1.329))
        target = (np.arange(top, bottom)[:, None] * self.width + np.arange(left, right)).ravel()[seen]
        alpha = data[:, 3]
        rim = data[:, 4] * (1 - 0.5 * RIM_FLOW) - 1.3 * RIM_FLOW * (0.142 * data[:, 5] + 0.990 * data[:, 6])
        lines = RIM_LIGHT * np.maximum(rim, 0.15 * data[:, 4]) + 0.05 * data[:, 7]
        image, kind = self.image.reshape(-1, 3), self.kind.reshape(-1)
        image[target] = image[target] * (1 - 0.88 * alpha)[:, None] + ROSE_GLOW * data[:, :3] + lines[:, None] * tone(RIM_COLOR)
        kind[target[alpha > 0.35]] = PETAL_M

    def _strips(self) -> None:
        weight, kind = self.strips.weight, self.strips.kind
        place, color = self.strips.light()
        place = place + np.array(POSE_SHIFT, np.float32) * np.clip((900 - place[:, 1:]) / 560, 0, 1) ** 2
        cover = np.clip(self._gather(place, weight), 0, 1).reshape(self.height, self.width)
        solid = np.clip(self._gather(place[kind == STEM], weight[kind == STEM]), 0, 1).reshape(self.height, self.width)
        light = np.stack([self._gather(place, color[:, i]) for i in range(3)], -1).reshape(self.height, self.width, 3)
        self.image = self.image * (1 - STRIP_COVER * cover)[..., None] + light
        self.kind[light.max(axis=2) > 0.06] = GLASS_M
        self.kind[solid > 0.4] = STEM_M
        self._star(*self.project(np.array(KNOT) + POSE_SHIFT), 20, KNOT_LIGHT, tone(STAR_CORE))

    def _motes(self) -> None:
        high = self.mote_height
        x = HEART_CENTER[0] - 12 + self.mote_side * (38 + 70 * high) + 9 * np.sin(TAU * high + self.mote_wave)
        y = HEART_CENTER[1] + 60 - MOTE_RISE * high
        light = MOTE_LIGHT * np.sin(math.pi * high) ** 1.5
        spread = np.array([(0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6)])
        place = (np.stack([x, y], -1)[:, None] + spread).reshape(-1, 2)
        glow = self._gather(place, np.repeat(light, 5) * self.k ** 2 * 0.9).reshape(self.height, self.width)
        self.image += glow[..., None] * tone(MOTE_COLOR)
        self.kind[glow > 0.25] = SPARK_M

    def _star(self, x: float, y: float, size: float, light: float, color: np.ndarray, glow=None) -> None:
        arm = size * self.k
        reach = math.ceil(1.5 * arm)
        left, right = max(0, int(x) - reach), min(self.width, int(x) + reach + 1)
        top, bottom = max(0, int(y) - reach), min(self.height, int(y) + reach + 1)
        if left >= right or top >= bottom or light < 0.03:
            return
        dx = np.abs(np.arange(left, right) + 0.5 - x)[None]
        dy = np.abs(np.arange(top, bottom) + 0.5 - y)[:, None]
        thin = max(0.6, STAR_THIN * self.k)
        star = np.exp(-(dy / thin) ** 2 - dx / (0.42 * arm)) + np.exp(-(dx / thin) ** 2 - dy / (0.42 * arm))
        core = np.exp(-(dx ** 2 + dy ** 2) / (0.10 * arm + 1.2 * self.k) ** 2)
        spot = self.image[top:bottom, left:right]
        if glow is None:
            spot += (light * (star + 0.9 * core))[..., None] * color
        else:
            halo = np.exp(-(dx ** 2 + dy ** 2) / (0.34 * arm) ** 2)
            spot += (light * (0.75 * star + 0.22 * halo))[..., None] * glow + (light * (0.35 * star ** 3 + 1.1 * core))[..., None] * color
        self.kind[top:bottom, left:right][light * star > 0.30] = SPARK_M

    def _stars(self) -> None:
        for x, y, size, light, glow in STARS:
            self._star(*self.project(np.array((x, y), np.float32)), size * (0.55 + 0.45 * glow), STAR_LIGHT * light * glow, tone(STAR_CORE), tone(STAR_COLOR))
        x, y = self.project(self.sparkle_place)
        for i in np.flatnonzero(self.sparkle_glow > 0.03):
            glow = float(self.sparkle_glow[i])
            self._star(x[i], y[i], self.sparkle_size[i] * (0.45 + 0.55 * glow), SPARKLE_LIGHT * glow, tone(SPARKLE_COLOR))


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    def __init__(self, width: int, height: int):
        self.size = (width, height)
        self.k = width / WIDTH
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(5, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.cols, self.rows = width // self.cell_w, height // self.cell_h
        self.grid_size = (self.cols * self.cell_w, self.rows * self.cell_h)
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.sample = (self.cols * CELL_SAMPLES[0], self.rows * CELL_SAMPLES[1])
        self.scene = Scene(self.sample[0], round(self.sample[0] * self.grid_size[1] / self.grid_size[0]))
        self._build_atlas(font)
        self._build_letters()
        self._build_bloom()

    def _build_atlas(self, font: pygame.font.Font) -> None:
        self.chars = sorted(set(" " + "".join(WORDS.values()) + EDGE_CHARS))
        self.blank = self.chars.index(" ")
        self.atlas = np.zeros((len(self.chars), self.cell_w, self.cell_h), np.uint32)
        shapes = np.zeros((len(self.chars), CELL_SAMPLES[0] * CELL_SAMPLES[1]), np.float32)
        for i, char in enumerate(self.chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(char, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            self.atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].astype(np.uint32) * 0x010101
            small = pygame.transform.smoothscale(cell, CELL_SAMPLES)
            shapes[i] = pygame.surfarray.array3d(small)[:, :, 0].T.ravel() / 255.0
        self.edge_codes = np.array([self.chars.index(char) for char in dict.fromkeys(EDGE_CHARS)])
        shapes = shapes[self.edge_codes]
        shapes = shapes - shapes.mean(axis=1, keepdims=True)
        self.edge_shapes = (shapes / np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-6)).T

    def _build_letters(self) -> None:
        row, col = np.mgrid[0:self.rows, 0:self.cols]
        self.letters = np.full((SPARK_M + 1, self.rows, self.cols), self.blank, np.int64)
        for kind, word in WORDS.items():
            codes = np.array([self.chars.index(char) for char in word])
            self.letters[kind] = codes[(col + 5 * row) % len(word)]

    def _build_bloom(self) -> None:
        self.shrink = max(1, round(BLOOM_SCALE * self.scene.width / WIDTH))
        self.small = tuple(math.ceil(side / self.shrink) for side in (self.scene.height, self.scene.width))
        self.lerp = []
        for full, small in zip((self.scene.height, self.scene.width), self.small):
            place = np.clip((np.arange(full) + 0.5) / self.shrink - 0.5, 0, small - 1)
            low = np.minimum(place.astype(np.int64), small - 2)
            self.lerp.append((low, (place - low).astype(np.float32)))

    def _bloom(self, image: np.ndarray) -> np.ndarray:
        rows, cols = self.small
        padded = np.zeros((rows * self.shrink, cols * self.shrink, 3), np.float32)
        padded[:image.shape[0], :image.shape[1]] = np.minimum(image, BLOOM_CEILING)
        small = padded.reshape(rows, self.shrink, cols, self.shrink, 3).mean(axis=(1, 3))
        peak = small.max(axis=2, keepdims=True)
        bright = small * np.clip((peak - BLOOM_THRESHOLD) / (1 - BLOOM_THRESHOLD), 0, 1)
        glow = sum(gain * soft_blur(bright, max(1, round(radius * self.scene.width / WIDTH * BLOOM_SCALE / self.shrink))) for radius, gain in zip(BLOOM_RADII, BLOOM_GAINS))
        glow = np.maximum(glow * np.array(BLOOM_TINT, np.float32) * GLOW_INTENSITY - 0.003, 0)
        (low, part), (left, share) = self.lerp
        glow = glow[low] * (1 - part)[:, None, None] + glow[low + 1] * part[:, None, None]
        return glow[:, left] * (1 - share)[None, :, None] + glow[:, left + 1] * share[None, :, None]

    def _cells(self, image: np.ndarray, kind: np.ndarray):
        across, down = CELL_SAMPLES
        if image.shape[:2] != self.sample[::-1]:
            surface = pygame.surfarray.make_surface((np.clip(image, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
            surface = pygame.transform.smoothscale(surface, self.sample)
            image = pygame.surfarray.array3d(surface).transpose(1, 0, 2).astype(np.float32) / 255.0
        blocks = image.reshape(self.rows, down, self.cols, across, 3).transpose(0, 2, 1, 3, 4)
        row = ((np.arange(self.sample[1]) + 0.5) * kind.shape[0] / self.sample[1]).astype(np.int64)
        col = ((np.arange(self.sample[0]) + 0.5) * kind.shape[1] / self.sample[0]).astype(np.int64)
        kind = kind[row[:, None], col].reshape(self.rows, down, self.cols, across).max(axis=(1, 3))
        return blocks.reshape(self.rows, self.cols, down * across, 3), kind

    def _characters(self, blocks: np.ndarray, kind: np.ndarray):
        color = blocks.mean(axis=2)
        char = np.take_along_axis(self.letters, kind[None].astype(np.int64), axis=0)[0]
        char[color.max(axis=2) < DARKEST_LETTER] = self.blank
        level = np.maximum(color @ LUMA, 1e-4)
        around = box_blur(box_blur(level, 1, 0), 1, 1)
        color = color * np.clip(1 + SHARPNESS * (1 - around / level), 0.65, 1.5)[..., None]
        front = self._expose(color)
        back = front * CELL_FILL
        light = blocks @ LUMA
        low, high = light.min(axis=2), light.max(axis=2)
        edge = np.flatnonzero(((high - low) > np.maximum(EDGE_CONTRAST, EDGE_SHARE * high)).ravel())
        block, light = blocks.reshape(-1, *blocks.shape[2:])[edge], light.reshape(-1, light.shape[2])[edge]
        low, high = low.ravel()[edge, None], high.ravel()[edge, None]
        share = (light - low) / (high - low)
        match = (share - share.mean(axis=1, keepdims=True)) @ self.edge_shapes
        star = kind.ravel()[edge] == SPARK_M
        char.reshape(-1)[edge] = np.where(star, char.ravel()[edge], self.edge_codes[np.argmax(match, axis=1)])
        bright = (block * (share ** 2)[..., None]).sum(axis=1) / (share ** 2).sum(axis=1, keepdims=True)
        dark = (block * ((1 - share) ** 2)[..., None]).sum(axis=1) / ((1 - share) ** 2).sum(axis=1, keepdims=True)
        front.reshape(-1, 3)[edge] = self._expose(bright * EDGE_LIGHT)
        back.reshape(-1, 3)[edge] = self._expose(dark + (block.mean(axis=1) - dark) * EDGE_FILL) * CELL_FILL
        return char, front, back

    @staticmethod
    def _expose(color: np.ndarray) -> np.ndarray:
        color = color * BRIGHTNESS
        peak = np.maximum(color.max(axis=-1, keepdims=True), 1e-6)
        shown = np.where(peak > 0.75, 1 - 0.25 * np.exp(-(np.maximum(peak, 0.75) - 0.75) / 0.25), peak)
        soft = np.where(color > 0.75, 1 - 0.25 * np.exp(-(np.maximum(color, 0.75) - 0.75) / 0.25), color)
        return 0.5 * (color * (shown / peak) + soft)

    def _layer(self, color: np.ndarray) -> pygame.Surface:
        pixels = (np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.scale(pygame.surfarray.make_surface(pixels), self.grid_size).convert(self.canvas)

    def draw(self) -> pygame.Surface:
        image, kind = self.scene.render()
        glow = self._bloom(image)
        char, front, back = self._characters(*self._cells(image + GLOW_TINT * glow, kind))
        ink = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        mask = pygame.Surface(self.grid_size, 0, 32)
        pygame.surfarray.blit_array(mask, ink)
        letters = self._layer(front)
        letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
        ground = self._layer(back)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        light = pygame.surfarray.make_surface((np.clip(glow, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2))
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(pygame.transform.smoothscale(light, self.grid_size), (0, 0))
        self.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_hud(int((char != self.blank).sum()))
        return self.canvas

    def _draw_hud(self, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"facets {len(self.scene.crystal.corners)}   stars {len(STARS)}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (text, color) in enumerate(lines):
            self.canvas.blit(font.render(text, True, color), (margin, top + i * line))


def show(image: pygame.Surface) -> None:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / image.get_width(), desk_h * 0.88 / image.get_height())
    size = (round(image.get_width() * fit), round(image.get_height() * fit))
    window = pygame.display.set_mode(size)
    window.blit(pygame.transform.smoothscale(image, size), (0, 0))
    pygame.display.flip()
    while True:
        event = pygame.event.wait()
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            return


def main() -> None:
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        pygame.display.set_mode((1, 1), pygame.HIDDEN)
        print("Görsel çiziliyor...")
        image = Painter(WIDTH, HEIGHT).draw()
        path = Path(__file__).with_suffix(".png")
        pygame.image.save(image, str(path))
        print(f"Kaydedildi: {path}")
        pygame.display.set_caption(f"{path.name} - kapatmak için Esc")
        show(image)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
