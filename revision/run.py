"""Recompute one or more V3 analyses on authorized, locally held feature data."""

from pathlib import Path
import argparse
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STEPS = {
    "baseline": ["baseline"],
    "regional": ["revision_cluster_v2", "audit_word_v3"],
    "robustness": ["run_revision_1201_robustness"],
    "subsample": ["sample_sub500", "run_revision_1201_e45", "fit_csd_sub500"],
    "composition": ["run_revision_1201_cc_composition", "run_revision_1201_cc_tests"],
    "density": ["fit_lobe_gt_compare"],
    "ancillary": ["ancillary"],
    "clinical": ["clinical_checks"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tables",
        type=Path,
        required=True,
        help="Private results/tables directory. Only use trusted pickle inputs.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New empty local directory for this run.",
    )
    ap.add_argument("--stage", choices=["all", *STEPS], default="all")
    args = ap.parse_args()
    src = args.tables.resolve(strict=True)
    dest = args.out.resolve()
    if (
        dest == src
        or dest.is_relative_to(src)
        or dest.is_relative_to(HERE.parent / "results")
    ):
        ap.error(
            "Keep outputs separate from the input directory and published snapshots."
        )
    if not __debug__:
        ap.error("Run without -O so all consistency checks are enabled.")
    dest.mkdir(exist_ok=True, parents=True)
    if any(dest.iterdir()):
        ap.error("Choose a new empty output directory.")
    env = dict(
        os.environ, HBN_TABLES=str(src), HBN_OUTPUT=str(dest), PYTHONIOENCODING="utf-8"
    )
    for stage, scripts in STEPS.items():
        if args.stage not in (stage, "all"):
            continue
        for script in scripts:
            print("Running", script, flush=True)
            subprocess.run(
                [sys.executable, "-B", str(HERE / (script + ".py"))],
                env=env,
                check=True,
            )
    print("Completed", args.stage)


if __name__ == "__main__":
    main()
