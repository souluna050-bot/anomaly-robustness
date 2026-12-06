"""CPU-only tests for the dashboard: data selection/plots on the real CSV, and the language switch."""
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from dashboard import plots, texts

SUMMARY = Path(__file__).resolve().parents[1] / "results" / "summary_metrics.csv"


def _s():
    return plots.load_csv(SUMMARY)


def test_both_languages_have_the_same_keys():
    assert set(texts.TEXT["English"]) == set(texts.TEXT["Русский"])


def test_comparison_keeps_models_separate():
    d = plots.comparison_data(_s(), "All", "Image AUROC")
    got = dict(zip(d.model, d.y))
    assert set(got) == {"padim", "patchcore"}
    assert got["patchcore"] == pytest.approx(0.9823, abs=1e-3)
    assert got["padim"] == pytest.approx(0.8864, abs=1e-3)


def test_robustness_lines_one_per_model_with_clean_baseline():
    lines = plots.robustness_data(_s(), "All", "All", "gaussian_noise", "Image AUROC")
    assert set(lines) == {"padim", "patchcore"}
    for g in lines.values():
        assert list(g["x"]) == [0, 1, 2, 3]
    assert lines["patchcore"]["y"].iloc[0] == pytest.approx(0.98, abs=0.01)  # clean
    assert lines["padim"]["y"].iloc[3] == pytest.approx(0.69, abs=0.01)  # severity 3


def test_robustness_all_corruptions_gives_model_x_corruption_lines():
    lines = plots.robustness_data(_s(), "All", "All", "All", "Image AUROC")
    assert len(lines) == 2 * 5
    assert all("/" in k for k in lines)


def test_error_bars_only_for_a_single_category():
    one = plots.robustness_data(_s(), "bottle", "padim", "gaussian_noise", "Image AUROC")["padim"]
    allc = plots.robustness_data(_s(), "All", "padim", "gaussian_noise", "Image AUROC")["padim"]
    assert one["err"].notna().all() and allc["err"].isna().all()


def test_fewshot_and_coreset_axes_and_values():
    f = plots.fewshot_data(_s(), "All", "All", "Image AUROC")
    assert set(f) == {"padim", "patchcore"} and list(f["patchcore"]["x"]) == [5, 10, 25, 50]
    assert f["patchcore"]["y"].iloc[3] == pytest.approx(0.95, abs=0.005)
    c = plots.coreset_data(_s(), "All", "All", "Image AUROC")
    assert set(c) == {"patchcore"} and list(c["patchcore"]["x"]) == [0.01, 0.1, 0.25]
    assert plots.coreset_data(_s(), "All", "padim", "Image AUROC") == {}


@pytest.mark.parametrize("lang", ["English", "Русский"])
def test_every_tab_draws_a_figure_and_a_table(lang):
    s = _s()
    outs = [
        plots.comparison_results(s, "All", "Pixel AUROC", lang),
        plots.robustness_results(s, "carpet", "All", "jpeg", "Image AUROC", lang),
        plots.fewshot_results(s, "All", "patchcore", "Image F1", lang),
        plots.coreset_results(s, "bottle", "All", "Pixel F1", lang),
        plots.coreset_results(s, "All", "padim", "Image AUROC", lang),  # no data -> message figure, empty table
    ]
    for fig, table in outs:
        assert fig is not None
        plt.close(fig)
    assert outs[0][1].shape[0] > 0 and outs[4][1].shape[0] == 0


def _stub_gradio():
    class C:
        def __init__(self, *a, **k):
            self.args, self.kw = a, k

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

        def change(self, *a, **k):
            pass

        click = load = launch = change

    mod = types.ModuleType("gradio")
    for name in ("Blocks", "Radio", "Markdown", "Tab", "Row", "Column", "Dropdown", "Button", "Image", "Plot", "Dataframe"):
        setattr(mod, name, type(name, (C,), {}))
    mod.update = lambda **kw: kw
    mod.themes = types.SimpleNamespace(Soft=lambda *a, **k: None)
    return mod


def test_language_switch_outputs_and_updates_are_aligned():
    old = sys.modules.get("gradio")
    sys.modules["gradio"] = _stub_gradio()
    sys.modules.pop("dashboard.app", None)
    try:
        from dashboard import app

        demo, i18n = app.build_demo()
        comps = [c for c, _ in i18n]
        assert len(i18n) >= 25 and len({id(c) for c in comps}) == len(comps)  # no component twice
        en, ru = demo.update_language("English"), demo.update_language("Русский")
        assert len(en) == len(ru) == len(i18n)
        assert en != ru
        assert all(len(u) == 1 and next(iter(u)) in ("label", "value") for u in en)
    finally:
        sys.modules.pop("dashboard.app", None)
        if old is not None:
            sys.modules["gradio"] = old
        else:
            sys.modules.pop("gradio", None)
