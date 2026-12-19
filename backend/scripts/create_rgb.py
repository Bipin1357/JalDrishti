from pathlib import Path

import cv2
import numpy as np
import rasterio

try:
    from PIL import Image
except ImportError:
    Image = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AFTER_DIR = (
    PROJECT_ROOT
    / "data"
    / "after"
    / "S2B_MSIL2A_20250222T052739_N0511_R105_T43RGM_20250222T073727.SAFE"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "results"
OUTPUT_FILE = OUTPUT_DIR / "after_20250222_rgb.png"


def stretch_band(band: np.ndarray) -> np.ndarray:
    """Convert Sentinel-2 L2A reflectance values into uint8 display values."""
    arr = np.clip(band / 10000.0, 0.0, 0.3)
    return (arr / 0.3 * 255).astype(np.uint8)


def main() -> None:
    if not AFTER_DIR.exists():
        raise FileNotFoundError(f"Sentinel-2 directory not found: {AFTER_DIR}")

    b02_path = next(AFTER_DIR.rglob("*_B02_10m.jp2"))
    b03_path = next(AFTER_DIR.rglob("*_B03_10m.jp2"))
    b04_path = next(AFTER_DIR.rglob("*_B04_10m.jp2"))

    print("Reading Sentinel-2 bands...")
    with rasterio.open(b02_path) as src:
        blue = src.read(1).astype(np.float32)
    with rasterio.open(b03_path) as src:
        green = src.read(1).astype(np.float32)
    with rasterio.open(b04_path) as src:
        red = src.read(1).astype(np.float32)

    print("Preparing RGB image...")
    rgb = np.dstack((stretch_band(red), stretch_band(green), stretch_band(blue)))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if Image is not None:
        Image.fromarray(rgb, mode="RGB").save(OUTPUT_FILE)
    else:
        cv2.imwrite(str(OUTPUT_FILE), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    print(f"\nSUCCESS\nRGB image created at:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
