"""Seeded low-light and directional motion augmentation for RGB training crops."""

import numpy as np


def adverse_crop(image: np.ndarray, seed: int) -> np.ndarray:
    """Simulate motion during exposure followed by sensor noise in low light."""
    import cv2

    rng = np.random.default_rng(seed)
    light = np.power(image.astype(np.float32) / 255, 2.2)
    size = int(rng.choice([3, 5, 7, 9]))
    mid = size // 2
    dy = round(mid * rng.uniform(-0.6, 0.6))
    kernel = np.zeros((size, size), np.uint8)
    cv2.line(kernel, (0, mid - dy), (size - 1, mid + dy), 255, 1, cv2.LINE_AA)
    light = cv2.filter2D(light, -1, kernel.astype(np.float32) / kernel.sum())
    exposure = rng.uniform(0.12, 0.7)
    gradient = np.linspace(-1, 1, image.shape[1], dtype=np.float32)
    light *= exposure * (1 + rng.uniform(-0.55, 0.55) * gradient[None, :, None])
    gain = rng.uniform(180, 800)
    noisy = rng.poisson(light * gain) / gain
    noisy += rng.normal(0, 0.0015, image.shape)
    return np.rint(255 * np.clip(noisy, 0, 1) ** (1 / 2.2)).astype(np.uint8)
