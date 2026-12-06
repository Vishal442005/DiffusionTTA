"""
Pre-cache PhysioNet (all 109 subjects -> 106 clean), BCI Competition IV-2a (9 subjects),
and BCI Competition IV-2b (9 subjects) into data_cache/*.npz for fast, leak-free
zero-calibration LOSO and 10-fold cross-validation.
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.benchmarks_loader import (
    build_bci2a_cache,
    build_bci2b_cache,
    build_physionet_cache,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PrepareCaches")

CACHE_DIR = PROJECT_ROOT / "data_cache"
PHYSIONET_DIR = Path("c:/Users/Visha/Desktop/Cybernetics Motor/Motor")


def main():
    bci2a_path = CACHE_DIR / "bci2a_9.npz"
    if not bci2a_path.exists():
        logger.info("Building BCI Competition IV-2a cache...")
        build_bci2a_cache(bci2a_path)
    else:
        logger.info("BCI IV-2a cache already exists: %s", bci2a_path)

    bci2b_path = CACHE_DIR / "bci2b_9.npz"
    if not bci2b_path.exists():
        logger.info("Building BCI Competition IV-2b cache...")
        build_bci2b_cache(bci2b_path)
    else:
        logger.info("BCI IV-2b cache already exists: %s", bci2b_path)

    phys_path = CACHE_DIR / "physionet_106.npz"
    if not phys_path.exists():
        logger.info("Building PhysioNet 106-subject cache (this takes ~1-2 min)...")
        build_physionet_cache(PHYSIONET_DIR, phys_path)
    else:
        logger.info("PhysioNet cache already exists: %s", phys_path)

    logger.info("All dataset caches ready!")


if __name__ == "__main__":
    main()
