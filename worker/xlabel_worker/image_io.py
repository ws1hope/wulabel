"""Read images in the same orientation as desktop annotations."""

from pathlib import Path

from PIL import Image, ImageOps


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")
