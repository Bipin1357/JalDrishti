import sys
from pathlib import Path

import numpy as np
import rasterio

# Ensure `backend/` is importable regardless of working directory
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.indices import (  # noqa: E402
    calculate_before_after,
    calculate_indices_for_period,
)

PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "results"


def save_geotiff(output_path: Path, array: np.ndarray, profile: dict) -> None:
    prof = profile.copy()
    prof.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        compress="deflate",
        nodata=-9999.0,
    )
    with rasterio.open(output_path, "w", **prof) as dst:
        out = np.where(np.isfinite(array), array, np.float32(-9999.0)).astype(np.float32)
        dst.write(out, 1)
    print(f"Created: {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Calculating before/after NDVI & NDWI...")
    summary = calculate_before_after(before_date="20250212", after_date="20250222")
    print("Summary stats:", summary["ndvi"]["after"])

    b_idx, b_prof = calculate_indices_for_period(DATA_DIR / "before", "20250212")
    a_idx, a_prof = calculate_indices_for_period(DATA_DIR / "after", "20250222")

    save_geotiff(OUTPUT_DIR / "ndvi_before.tif", b_idx["ndvi"], b_prof)
    save_geotiff(OUTPUT_DIR / "ndvi_after.tif", a_idx["ndvi"], a_prof)
    save_geotiff(OUTPUT_DIR / "ndvi_change.tif", (a_idx["ndvi"] - b_idx["ndvi"]).astype(np.float32), a_prof)
    save_geotiff(OUTPUT_DIR / "ndwi_before.tif", b_idx["ndwi"], b_prof)
    save_geotiff(OUTPUT_DIR / "ndwi_after.tif", a_idx["ndwi"], a_prof)
    save_geotiff(OUTPUT_DIR / "ndwi_change.tif", (a_idx["ndwi"] - b_idx["ndwi"]).astype(np.float32), a_prof)


if __name__ == "__main__":
    main()
