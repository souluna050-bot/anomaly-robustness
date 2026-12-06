"""CPU-only tests of the job grid, command construction, aggregation parsing and reporting."""
import json
from pathlib import Path

import pytest

from anomrob import aggregate, report, sweeps
from anomrob.data import variant_name
from anomrob.experiment import build_parser


def test_grid_sizes_match_the_plan():
    seeds = (0, 1, 2)
    assert len(sweeps.make_jobs("repro", seeds=seeds)) == 2 * 15 * 3
    assert len(sweeps.make_jobs("robust", seeds=seeds)) == 2 * 5 * 3
    assert len(sweeps.make_jobs("fewshot", seeds=seeds)) == 2 * 5 * 4 * 3
    assert len(sweeps.make_jobs("coreset", seeds=seeds)) == 5 * 3 * 3
    robust = sweeps.make_jobs("robust")[0]
    assert len(robust.evals) == 1 + 5 * 3  # clean + 5 corruptions x 3 severities


def test_job_tags_are_unique_across_all_stages():
    tags = [j.tag for st in sweeps.STAGES for j in sweeps.make_jobs(st, seeds=(0, 1, 2))]
    assert len(tags) == len(set(tags))


def test_seed_zero_is_covered_first():
    jobs = sweeps.make_jobs("repro", seeds=(0, 1, 2))
    n_per_seed = 2 * 15
    assert {j.seed for j in jobs[:n_per_seed]} == {0}


def test_unknown_stage():
    with pytest.raises(ValueError):
        sweeps.make_jobs("nope")


def test_fewshot_eval_set_is_the_fit_set_with_seeded_subset():
    j = [j for j in sweeps.make_jobs("fewshot", seeds=(2,)) if j.n_train == 10][0]
    assert j.fit == j.evals[0] and j.fit[3] == 10 and j.fit[4] == 2
    assert sweeps.spec_name(j.fit) == variant_name(None, 0, 10, 2)


def test_command_matches_the_experiment_cli():
    for stage in sweeps.STAGES:
        job = sweeps.make_jobs(stage, seeds=(1,))[0]
        eval_roots = {sweeps.spec_name(s): f"/data/{i}" for i, s in enumerate(job.evals)}
        cmd = sweeps.job_command(job, "/data/fit", eval_roots, "/out/x.json", python="python", work_dir="/tmp/w")
        assert cmd[:3] == ["python", "-m", "anomrob.experiment"]
        a = build_parser().parse_args(cmd[3:])
        assert a.model == job.model and a.category == job.category and a.seed == 1
        assert a.fit_root == "/data/fit" and a.out == "/out/x.json" and a.work_dir == "/tmp/w"
        assert a.coreset_ratio == job.coreset_ratio
        assert len(a.eval) == len(job.evals)


def test_dry_run_and_resume(tmp_path):
    roots = sweeps.Roots(str(tmp_path / "n"), str(tmp_path / "b"), str(tmp_path / "v"), str(tmp_path / "raw"))
    counts = sweeps.run_stage("repro", roots, models=("padim",), seeds=(0,), categories=["bottle"], dry_run=True)
    assert counts["dry"] == 1
    job = sweeps.make_jobs("repro", models=("padim",), seeds=(0,), categories=["bottle"])[0]
    (tmp_path / "raw" / f"{job.tag}.json").write_text(json.dumps({"status": "complete"}))
    counts = sweeps.run_stage("repro", roots, models=("padim",), seeds=(0,), categories=["bottle"], dry_run=True)
    assert counts["skipped"] == 1
    (tmp_path / "raw" / f"{job.tag}.json").write_text("{broken")  # a half-written file is not "complete"
    counts = sweeps.run_stage("repro", roots, models=("padim",), seeds=(0,), categories=["bottle"], dry_run=True)
    assert counts["dry"] == 1


@pytest.mark.parametrize("name,expected", [
    ("native", ("native", "none", 0, "all")),
    ("clean_nall_d0", ("resized256", "none", 0, "all")),
    ("gaussian_noise-s3_nall_d0", ("resized256", "gaussian_noise", 3, "all")),
    ("jpeg-s1_nall_d7", ("resized256", "jpeg", 1, "all")),
    ("clean_n25_d2", ("resized256", "none", 0, "25")),
])
def test_parse_variant(name, expected):
    p = aggregate.parse_variant(name)
    assert (p["protocol"], p["corruption"], p["severity"], p["n_setting"]) == expected


def _write_fake_run(raw, stage, model, category, seed, evals, ratio=0.1, n_train=100, n_tag=""):
    tag = f"{stage}__{model}__{category}__s{seed}{n_tag}"
    metrics = {}
    for name, (ia, pa) in evals.items():
        metrics[name] = {"metrics_raw": [{"image_AUROC": ia, "pixel_AUROC": pa}],
                         "test_seconds": 5.0, "n_test": 80}
    rec = {"status": "complete", "fit_seconds": 60.0 * (1 + 4 * ratio), "peak_gpu_mem_mb": 2000 + 8000 * ratio,
           "n_train": n_train, "config": {"model": model, "category": category, "seed": seed,
                                          "coreset_ratio": ratio}, "evals": metrics}
    (raw / f"{tag}.json").write_text(json.dumps(rec))


def test_report_end_to_end_on_synthetic_runs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cats = ["bottle", "carpet"]
    for model in ("patchcore", "padim"):
        for cat in cats:
            for seed in (0, 1):
                _write_fake_run(raw, "repro", model, cat, seed, {"native": (0.99, 0.97)})
                ev = {"clean_nall_d0": (0.99, 0.97)}
                for c in ("gaussian_noise", "jpeg"):
                    for sv in (1, 2, 3):
                        ev[f"{c}-s{sv}_nall_d0"] = (0.99 - 0.05 * sv, 0.97 - 0.05 * sv)
                _write_fake_run(raw, "robust", model, cat, seed, ev, n_train=200)
                for n in (5, 10):
                    _write_fake_run(raw, "fewshot", model, cat, seed,
                                    {f"clean_n{n}_d{seed}": (0.80 + n / 100, 0.9)}, n_train=n, n_tag=f"__n{n}")
    for cat in cats:
        for seed in (0, 1):
            for r in (0.01, 0.1, 0.25):
                _write_fake_run(raw, "coreset", "patchcore", cat, seed, {"clean_nall_d0": (0.98, 0.96)},
                                ratio=r, n_tag=f"__cr{r:g}")
    ref = tmp_path / "ref.csv"
    ref.write_text("model,category,image_auroc,pixel_auroc\npatchcore,bottle,1.0,0.98\n")

    written = report.make_all(raw, tmp_path / "out", reference_csv=ref)
    for key in ("repro_table", "robustness", "fewshot", "coreset"):
        assert Path(written[key]).exists() and Path(written[key]).stat().st_size > 0, key
    table = (tmp_path / "out" / "repro_table.md").read_text()
    assert "delta_image" in table and "paper_image" in table

    df = aggregate.load_results(raw)
    s = aggregate.summarize(df)
    robust = s[(s.stage == "robust") & (s.model == "padim") & (s.category == "bottle")
               & (s.corruption == "gaussian_noise") & (s.severity == 3)]
    assert len(robust) == 1 and robust.iloc[0].n_seeds == 2
    assert robust.iloc[0].image_auroc_mean == pytest.approx(0.84)
