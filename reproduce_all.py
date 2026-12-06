"""
DiffusionTTA: Master End-to-End Publication Reproduction Runner (JNE Release)
=============================================================================
Reproduces all empirical benchmarks, 2x2x2 factorial ablations, figures, and
statistical LaTeX tables across:
1. PhysioNet MI (all 106 clean subjects of 109, 64ch @ 160 Hz, 10-fold subject-disjoint CV)
2. BCI Competition IV-2a (9 subjects, 22ch @ 250 Hz, 4-class LOSO)
3. BCI Competition IV-2b (9 subjects, 3ch @ 250 Hz, 2-class LOSO)

Zero hardcoded numbers, zero synthetic offsets.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s]: %(message)s")
logger = logging.getLogger("DiffusionTTA_ReproduceAll")

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(title: str, rel_script: str, extra_args=None) -> bool:
    logger.info("=" * 75)
    logger.info("STEP: %s (%s)", title, rel_script)
    logger.info("=" * 75)
    cmd = [sys.executable, "-u", str(PROJECT_ROOT / rel_script)] + (extra_args or [])
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        logger.error("Step failed: %s", title)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="DiffusionTTA Full Reproduction Pipeline")
    parser.add_argument("--assets_only", action="store_true", help="Regenerate figures & tables from existing CSVs")
    args = parser.parse_args()

    if not args.assets_only:
        if not run_step("1. Cache PhysioNet, BCI IV-2a, and BCI IV-2b", "scripts/prepare_caches.py"):
            return
        for ds, n_folds in [("bci2a", 9), ("bci2b", 9), ("physionet", 10)]:
            for f in range(n_folds):
                run_step(
                    f"2. {ds.upper()} Fold {f+1}/{n_folds}",
                    "scripts/run_full_benchmarks.py",
                    ["--dataset", ds, "--only_fold", str(f), "--skip_baselines", "--skip_ceiling"],
                )
                run_step(
                    f"3. {ds.upper()} Baselines/Ceiling Fold {f+1}/{n_folds}",
                    "scripts/run_baselines_and_ceilings.py",
                    ["--dataset", ds, "--only_fold", str(f)],
                )

    run_step("4. Generate JNE Figures & Statistical Tables", "scripts/generate_jne_assets.py")
    logger.info("Reproduction pipeline complete!")


if __name__ == "__main__":
    main()
