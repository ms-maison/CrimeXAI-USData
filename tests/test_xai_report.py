from __future__ import annotations

from crime_xai.reports import xai_report
from tests.conftest import REPO_ROOT

RUN = REPO_ROOT / "experiments" / "kaggle" / "e3_xai"


def test_report_has_every_section_and_its_figures(tmp_path):
    text = xai_report.build_report(RUN, tmp_path).read_text()
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8."):
        assert heading in text
    assert "| LIME quartile | 0,0226 | 0,701" in text
    for name in ("ground_truth", "removal", "global_agreement", "effects"):
        assert (tmp_path / "figures" / f"e3_{name}.png").stat().st_size > 0
    # Thousands separators must not leak into the prose as full stops.
    assert "L1, giữ" in text


def test_agreement_matrix_is_symmetric_with_a_unit_diagonal():
    import pandas as pd

    glob = pd.read_csv(RUN / "results" / "e3_global_agreement.csv")
    m = xai_report.agreement_matrix(glob)
    assert (m.to_numpy() == m.to_numpy().T).all()
    assert (m.to_numpy().diagonal() == 1).all()
    assert m.loc["xgb:tree_shap", "ebm"] > 0.8
