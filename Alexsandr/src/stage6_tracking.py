"""Publish completed Stage 6 runs in the experiment registry."""

import pandas as pd

from .stage0_data import ROOT
from .stage1 import MAIN
from .stage4 import run_lock
from .stage4_store import atomic


def update(out):
    registry = ROOT / "results/experiment_results.csv"
    results = pd.read_csv(out / "stage6_results.csv")
    new = results.loc[results.phase.eq("development")].assign(
        stage="stage6",
        run_id=out.name,
        protocol=MAIN,
        status="complete",
        artifact_dir=str(out.relative_to(ROOT)),
    )
    with run_lock(ROOT / "results/stage6_tracking.lock"):
        prior = pd.read_csv(registry, low_memory=False)
        same_run = prior.stage.eq("stage6") & prior.run_id.eq(out.name)
        merged = pd.concat([prior.loc[~same_run], new], ignore_index=True)
        atomic(registry, lambda p: merged.to_csv(p, index=False))
