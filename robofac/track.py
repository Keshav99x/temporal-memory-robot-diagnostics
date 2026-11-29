"""Track the objects in the real-robot (SO-100) overhead videos by colour.

The scene is a grey mat seen from above, a bright red cube, and a target: a
brown cardboard box (pick-and-place) or a green cube (stacking). Each sampled
frame gives the red cube's centre and visible area, and the target's position.
An erosion step removes thin red structures (the arm's red cable) so that only
the solid cube remains. Distances are reported in cube widths, measured from
the cube's size in the first frame.

No learning and no labels are involved; the thresholds are colour ranges.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

STRIDE = 3   # analyse every third video frame


def masks(frame: np.ndarray) -> dict[str, np.ndarray]:
    r, g, b = (frame[..., i].astype(int) for i in range(3))
    red = (r > 140) & (r - g > 70) & (r - b > 60)
    green = (g > 100) & (g - r > 40) & (g - b > 20)
    brown = (r > 110) & (g > 75) & (b < 120) & (r - b > 35) & (r - g < 60) & (r - g > 8)
    grey = (np.abs(r - g) < 14) & (np.abs(g - b) < 14) & (r < 120) & (r > 40)
    return {"red": red, "green": green, "brown": brown, "grey": grey}


def solid(mask: np.ndarray, size: int = 7) -> np.ndarray:
    """Erode then dilate (opening): removes thin structures such as cables."""
    image = Image.fromarray((mask * 255).astype(np.uint8))
    image = image.filter(ImageFilter.MinFilter(size)).filter(ImageFilter.MaxFilter(size))
    return np.asarray(image) > 127


def blob(mask: np.ndarray) -> tuple[float, float, int] | None:
    """Centre (x, y) and area of the mask's pixels, if enough of them exist."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 40:
        return None
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def largest(mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected region of a mask."""
    from scipy import ndimage
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def track(video: str) -> dict:
    import av
    frames, times = [], []
    with av.open(video) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if index % STRIDE == 0:
                frames.append(np.asarray(frame.to_image()))
                times.append(float(frame.pts * stream.time_base))
    first = masks(frames[0])
    mat = first["grey"]
    rows, cols = np.nonzero(mat)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    on_mat = np.zeros_like(mat)
    on_mat[top:bottom, left:right] = True
    box = largest(solid(first["brown"] & on_mat, 9))
    states = []
    for t, frame in zip(times, frames):
        m = masks(frame)
        red = blob(largest(solid(m["red"] & on_mat)))
        green = blob(largest(solid(m["green"] & on_mat)))
        states.append({"t": round(t, 2), "red": red, "green": green})
    start = next((s["red"] for s in states if s["red"]), None)
    width = float(np.sqrt(start[2])) if start else 20.0
    box_blob = blob(box)
    box_extent = None
    if box_blob:
        ys, xs = np.nonzero(box)
        box_extent = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    return {"states": states, "cube_width_px": width, "box": box_blob, "box_extent": box_extent}
