"""Regenerate the illustrative demo swatches in static/sample_fabrics.

Replace any file with a real photo of the shop roll (same file name) for better results.
Run from the project root: python -m scripts.make_sample_fabrics
"""
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import math
import random

from PIL import Image, ImageDraw, ImageFilter

from app.utils.swatch_library import PRESETS, SAMPLE_DIR

SIZE = 640
GOLD = (212, 175, 55)


def base(color: tuple[int, int, int], grain: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    image = Image.new("RGB", (SIZE, SIZE), color)
    pixels = image.load()
    for y in range(SIZE):
        for x in range(SIZE):
            shift = rng.randint(-grain, grain)
            pixels[x, y] = tuple(max(0, min(255, channel + shift)) for channel in color)
    return image


def sheen(image: Image.Image, strength: int) -> Image.Image:
    overlay = Image.new("L", image.size)
    draw = ImageDraw.Draw(overlay)
    for x in range(-SIZE, SIZE * 2, 4):
        value = int(strength * (0.5 + 0.5 * math.sin(x / 70)))
        draw.line([(x, 0), (x + SIZE // 2, SIZE)], fill=value, width=4)
    overlay = overlay.filter(ImageFilter.GaussianBlur(12))
    return Image.composite(Image.new("RGB", image.size, "white"), image, overlay)


def border(image: Image.Image, color, height: int = 90) -> None:
    draw = ImageDraw.Draw(image)
    top = SIZE - height
    draw.rectangle([0, top, SIZE, SIZE], fill=color)
    for x in range(0, SIZE, 32):
        draw.polygon([(x, top + 20), (x + 16, top + 45), (x + 32, top + 20)], outline=(120, 90, 20), width=3)
    draw.line([(0, top + 65), (SIZE, top + 65)], fill=(150, 110, 30), width=3)


def dots(image: Image.Image, color, step: int, radius: int, jitter: int, seed: int, ring=None) -> None:
    rng = random.Random(seed)
    draw = ImageDraw.Draw(image)
    for row, y in enumerate(range(step // 2, SIZE, step)):
        for x in range(step // 2 if row % 2 else 0, SIZE + step, step):
            cx, cy = x + rng.randint(-jitter, jitter), y + rng.randint(-jitter, jitter)
            if ring:
                draw.ellipse([cx - radius - 3, cy - radius - 3, cx + radius + 3, cy + radius + 3], fill=ring)
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)


def buti(image: Image.Image, color, step: int, limit: int) -> None:
    draw = ImageDraw.Draw(image)
    for row, y in enumerate(range(step // 2, limit - step // 3, step)):
        for x in range(step // 2 if row % 2 else 0, SIZE + step, step):
            for angle in range(0, 360, 60):
                dx, dy = 9 * math.cos(math.radians(angle)), 9 * math.sin(math.radians(angle))
                draw.ellipse([x + dx - 6, y + dy - 6, x + dx + 6, y + dy + 6], fill=color)
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 235, 160))


def block_print(image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    for y in range(0, SIZE, 80):
        for x in range(0, SIZE, 80):
            cx, cy = x + 40, y + 40
            draw.polygon([(cx, cy - 28), (cx + 28, cy), (cx, cy + 28), (cx - 28, cy)], outline=(235, 240, 250), width=4)
            draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(235, 240, 250))
        draw.line([(0, y), (SIZE, y)], fill=(200, 210, 235), width=2)


def mesh(image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    for i in range(-SIZE, SIZE * 2, 12):
        draw.line([(i, 0), (i + SIZE, SIZE)], fill=(250, 210, 185), width=1)
        draw.line([(i, SIZE), (i + SIZE, 0)], fill=(250, 210, 185), width=1)


def make(slug: str) -> Image.Image:
    if slug == "royal_blue_velvet":
        return sheen(base((22, 38, 120), 10, 1), 70).filter(ImageFilter.GaussianBlur(1.2))
    if slug == "gold_zari_organza":
        image = sheen(base((226, 196, 120), 14, 2), 90)
        dots(image, (255, 240, 190), 26, 2, 6, 2)
        return image
    if slug == "maroon_banarasi_silk":
        image = sheen(base((110, 18, 34), 8, 3), 45)
        buti(image, GOLD, 90, SIZE - 90)
        border(image, GOLD)
        return image
    if slug == "bottle_green_katan_silk":
        image = sheen(base((14, 82, 52), 8, 4), 80)
        border(image, GOLD, 70)
        return image
    if slug == "blush_pink_georgette":
        return sheen(base((236, 180, 186), 12, 5), 40).filter(ImageFilter.GaussianBlur(0.8))
    if slug == "ivory_chikankari_cotton":
        image = base((240, 234, 218), 8, 6)
        buti(image, (255, 255, 252), 70, SIZE + 70)
        return image
    if slug == "mustard_bandhani":
        image = base((214, 160, 32), 10, 7)
        dots(image, (250, 245, 230), 34, 3, 4, 7, ring=(180, 30, 40))
        return image
    if slug == "indigo_block_print":
        image = base((32, 48, 104), 12, 8)
        block_print(image)
        return image
    if slug == "peach_net_zari":
        image = base((246, 186, 160), 8, 9)
        mesh(image)
        dots(image, GOLD, 60, 5, 18, 9)
        return image
    if slug == "black_sequin_chiffon":
        image = sheen(base((16, 16, 20), 6, 10), 30)
        dots(image, (205, 210, 220), 22, 3, 5, 10)
        return image
    raise ValueError(f"No recipe for {slug}")


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for preset in PRESETS:
        make(preset.slug).save(preset.path, format="JPEG", quality=90)
        print(f"Wrote {preset.path}")


if __name__ == "__main__":
    main()
