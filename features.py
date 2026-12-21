import numpy as np
from PIL import Image, ImageOps


def read_gray(path):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        gray = ImageOps.fit(gray, (64, 64), method=Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255


def grid_means(values):
    return values.reshape(8, 8, 8, 8).mean(axis=(1, 3)).ravel()


def extract_features(paths):
    rows = []
    for path in paths:
        gray = read_gray(path)
        horizontal = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        vertical = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
        rows.append(np.concatenate([grid_means(gray), grid_means(horizontal), grid_means(vertical)]))
    return np.asarray(rows)


def detail(path):
    """128×128 사진에서 구역별 11개 특징과 상하단 요약값을 추출한다."""
    with Image.open(path) as image:
        rgb = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (128, 128),
                           method=Image.Resampling.LANCZOS)
        pixels = np.asarray(rgb, dtype=float) / 255
    red, green, blue = pixels.transpose(2, 0, 1)
    gray = .299*red + .587*green + .114*blue
    pad = np.pad(gray, 1, mode="edge")
    left, up = pad[1:-1, :-2], pad[:-2, 1:-1]
    lap = abs(4*gray - left - up - pad[1:-1, 2:] - pad[2:, 1:-1])

    def blocks(a):
        return a.reshape(8, 16, 8, 16).transpose(0, 2, 1, 3).reshape(64, 256)

    def avg(a):
        return blocks(a).mean(axis=1)

    g = blocks(gray)
    m = avg(gray)
    local = np.column_stack([m, avg(abs(gray-left)), avg(abs(gray-up)), g.std(axis=1),
                             avg(red-green), avg(green-blue), avg(np.ptp(pixels, axis=2)),
                             avg(lap), m-g.min(axis=1), g.max(axis=1)-m, avg(abs(left-up))])
    halves = local.reshape(2, 32, 11).transpose(0, 2, 1)
    ordered = np.sort(halves, axis=2)
    summary = np.concatenate([ordered[:, :, [0, 3, 15, 28, 31]],
                              halves.mean(axis=2, keepdims=True)], axis=2)
    return np.r_[local.ravel(), summary.ravel()]
