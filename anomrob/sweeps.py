"""Experiment grid: job definitions and a resumable, crash-isolated runner.

Every job runs in its own subprocess (a CUDA failure cannot take the notebook down) and
writes one JSON. Finished jobs are skipped, so any session can pick up where the last stopped.

Stages
------
repro    Q1: native MVTec AD, all 15 categories, PatchCore and PaDiM.
robust   Q2: fit once on clean resized data, evaluate on clean + 5 corruptions x 3 severities.
fewshot  Q3: fit on n in {5, 10, 25, 50} normal images (seeded subsets), evaluate on clean test.
coreset  Q4: PatchCore with coreset ratio in {1%, 10%, 25%}, evaluate on clean test.
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .corruptions import NAMES as CORRUPTIONS
from .data import (
    CATEGORIES, ROBUSTNESS_CATEGORIES, build_resized_base, build_variant,
    download_mvtec_hf, variant_name,
)

STAGES = ("repro", "robust", "fewshot", "coreset")
SEVERITY_LEVELS = (1, 2, 3)
FEWSHOT_N = (5, 10, 25, 50)
CORESET_RATIOS = (0.01, 0.10, 0.25)
REPO = Path(__file__).resolve().parents[1]

# A dataset "spec" is ("native",) or ("variant", corruption, severity, n_train, data_seed)
NATIVE = ("native",)


def variant_spec(corruption=None, severity=0, n_train=None, seed=0) -> tuple:
    return ("variant", corruption, severity, n_train, seed)


def spec_name(spec: tuple) -> str:
    return "native" if spec[0] == "native" else variant_name(*spec[1:])


@dataclass
class Roots:
    native: str
    base: str
    variants: str
    raw: str


@dataclass
class Job:
    stage: str
    model: str
    category: str
    seed: int
    fit: tuple
    evals: list = field(default_factory=list)
    coreset_ratio: float = 0.10
    n_train: int | None = None

    @property
    def tag(self) -> str:
        t = f"{self.stage}__{self.model}__{self.category}__s{self.seed}"
        if self.stage == "fewshot":
            t += f"__n{self.n_train}"
        if self.stage == "coreset":
            t += f"__cr{self.coreset_ratio:g}"
        return t


def make_jobs(stage: str, models=("patchcore", "padim"), seeds=(0,), categories=None) -> list[Job]:
    """Seeds are the outermost loop, so a partial run still covers every cell for seed 0 first."""
    jobs: list[Job] = []
    clean = variant_spec()
    if stage == "repro":
        cats = categories or CATEGORIES
        for s, m, c in itertools.product(seeds, models, cats):
            jobs.append(Job(stage, m, c, s, NATIVE, [NATIVE]))
    elif stage == "robust":
        cats = categories or ROBUSTNESS_CATEGORIES
        evals = [clean] + [variant_spec(k, v) for k in CORRUPTIONS for v in SEVERITY_LEVELS]
        for s, m, c in itertools.product(seeds, models, cats):
            jobs.append(Job(stage, m, c, s, clean, list(evals)))
    elif stage == "fewshot":
        cats = categories or ROBUSTNESS_CATEGORIES
        for s, m, c, n in itertools.product(seeds, models, cats, FEWSHOT_N):
            spec = variant_spec(None, 0, n, s)  # subset depends on the seed
            jobs.append(Job(stage, m, c, s, spec, [spec], n_train=n))
    elif stage == "coreset":
        cats = categories or ROBUSTNESS_CATEGORIES
        for s, c, r in itertools.product(seeds, cats, CORESET_RATIOS):  # PatchCore only
            jobs.append(Job(stage, "patchcore", c, s, clean, [clean], coreset_ratio=r))
    else:
        raise ValueError(f"unknown stage {stage!r}; choose from {STAGES}")
    return jobs


def prepare_spec(spec: tuple, category: str, roots: Roots) -> Path:
    """Make sure the dataset for ``spec`` exists on disk and return its root directory."""
    download_mvtec_hf(category, roots.native)
    if spec[0] == "native":
        return Path(roots.native)
    _, corruption, severity, n_train, seed = spec
    build_resized_base(roots.native, roots.base, category)
    return build_variant(
        roots.base, roots.variants, category,
        corruption=corruption, severity=severity, n_train=n_train, seed=seed,
    )


def job_command(job: Job, fit_root, eval_roots: dict, out, python=None, work_dir=None) -> list[str]:
    cmd = [
        python or sys.executable, "-m", "anomrob.experiment",
        "--model", job.model, "--category", job.category, "--seed", str(job.seed),
        "--fit-root", str(fit_root),
        "--eval", *[f"{k}={v}" for k, v in eval_roots.items()],
        "--out", str(out), "--coreset-ratio", str(job.coreset_ratio),
    ]
    if work_dir:
        cmd += ["--work-dir", str(work_dir)]
    return cmd


def _is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()).get("status") == "complete"
    except json.JSONDecodeError:
        return False


def run_job(job: Job, roots: Roots, dry_run: bool = False) -> tuple[str, float]:
    out = Path(roots.raw) / f"{job.tag}.json"
    if _is_complete(out):
        return "skipped", 0.0
    if dry_run:
        return "dry", 0.0
    t0 = time.time()
    fit_root = prepare_spec(job.fit, job.category, roots)
    eval_roots = {spec_name(s): str(prepare_spec(s, job.category, roots)) for s in job.evals}
    work_dir = Path(tempfile.gettempdir()) / "anomalib_runs"  # local disk, never Google Drive
    cmd = job_command(job, fit_root, eval_roots, out, work_dir=work_dir)
    env = dict(os.environ, TQDM_DISABLE="1",
               PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(cmd, cwd=tempfile.gettempdir(), env=env, capture_output=True, text=True)
    logs = Path(roots.raw) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{job.tag}.log").write_text(r.stdout + "\n" + r.stderr)
    return ("ok" if r.returncode == 0 else "failed"), time.time() - t0


def _tail(path: Path, n: int = 8) -> str:
    try:
        return "\n".join(path.read_text().strip().splitlines()[-n:])
    except OSError:
        return "(log not found)"


def run_stage(stage: str, roots: Roots, models=("patchcore", "padim"), seeds=(0,),
              categories=None, max_minutes: float | None = None, dry_run: bool = False) -> dict:
    """Run (or resume) one stage. ``max_minutes`` stops cleanly before a session limit."""
    Path(roots.raw).mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(stage, models, seeds, categories)
    counts = {"ok": 0, "skipped": 0, "failed": 0, "dry": 0}
    t_start, fails_in_row = time.time(), 0
    for i, job in enumerate(jobs, 1):
        if max_minutes and (time.time() - t_start) / 60 > max_minutes:
            print(f"time limit of {max_minutes} min reached; run the same cell again to continue")
            break
        status, sec = run_job(job, roots, dry_run)
        counts[status] += 1
        extra = f" ({sec:.0f}s)" if status in ("ok", "failed") else ""
        print(f"[{i}/{len(jobs)}] {job.tag}: {status}{extra}", flush=True)
        if status == "failed":
            fails_in_row += 1
            print(_tail(Path(roots.raw) / "logs" / f"{job.tag}.log"))
        elif status == "ok":
            fails_in_row = 0
        if fails_in_row >= 3:
            print("3 failures in a row: stopping, this is probably not a one-off. Send me the log above.")
            break
    print(counts)
    return counts


def status(roots: Roots, models=("patchcore", "padim"), seeds=(0, 1, 2)) -> dict:
    """How many jobs of each stage are complete, for the given models/seeds."""
    res = {}
    for stage in STAGES:
        jobs = make_jobs(stage, models, seeds)
        done = sum(_is_complete(Path(roots.raw) / f"{j.tag}.json") for j in jobs)
        res[stage] = f"{done}/{len(jobs)}"
    return res
