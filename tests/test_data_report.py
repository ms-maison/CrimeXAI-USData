from __future__ import annotations

import pandas as pd
import pytest

from crime_xai.reports.data_report import (
    city_share_sensitivity,
    concentration,
    group_features,
    label_shares,
    markdown_table,
    target_by_split,
    unmapped_residential,
)


def panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_id": [1, 1, 2, 2, 3, 3],
            "week": [0, 1, 0, 1, 0, 1],
            "split": ["train", "val"] * 3,
            "n_events": [3, 0, 1, 2, 0, 0],
            "y": [1, 0, 1, 1, 0, 0],
            "city_share": [1.0, 1.0, 0.3, 0.3, 1.0, 1.0],
        }
    )


def test_group_features_uses_prefixes_and_keeps_leftovers():
    columns = ["cell_id", "y", "lag_1w", "ring1_1w", "lu_vacant", "temp_c", "new_thing"]
    out = group_features(columns, {"Thời tiết": ["temp_c", "missing_column"]})
    assert out == {
        "Lịch sử crime": ["lag_1w", "ring1_1w"],
        "Sử dụng đất": ["lu_vacant"],
        "Thời tiết": ["temp_c"],
        "Khác": ["new_thing"],
    }


def test_target_by_split_counts_events_and_multi_event_rows():
    out = target_by_split(panel())
    assert out.index.tolist() == ["train", "val"]
    assert out.loc["train", "Số vụ"] == 4
    assert out.loc["train", "Tỷ lệ dương (%)"] == pytest.approx(200 / 3)
    assert out.loc["val", "Ô–tuần ≥ 2 vụ"] == 1


def test_concentration_ranks_cells_by_events():
    out = concentration(panel(), "train", shares=(0.34, 1.0))
    assert out.tolist() == pytest.approx([0.75, 1.0])


def test_label_shares_and_unmapped_labels():
    by_year = pd.DataFrame(
        {2018: [0.5, 0.1, 0.3, 0.1], 2019: [0.4, 0.2, 0.3, 0.1]},
        index=["RESIDENCE", "DRIVEWAY - RESIDENTIAL", "STREET", "PARKING LOT (NON RESIDENTIAL)"],
    )
    groups = {"dwelling": ("Residence", "APARTMENT")}

    shares = label_shares(by_year, groups)
    assert shares.loc[("dwelling", "RESIDENCE")].tolist() == pytest.approx([50.0, 40.0])
    assert shares.loc[("dwelling", "APARTMENT")].tolist() == [0.0, 0.0]
    assert unmapped_residential(by_year, groups).index.tolist() == ["DRIVEWAY - RESIDENTIAL"]


def test_city_share_sensitivity_splits_cells_by_threshold():
    out = city_share_sensitivity(panel(), 0.5)
    assert out.loc["≥ 0.5", ("Số ô", "train")] == 2
    assert out.loc["< 0.5", ("Số vụ", "val")] == 2


def test_markdown_table_uses_vietnamese_number_format():
    table = markdown_table(pd.DataFrame({"a": [1234567, 0.5], "b": ["x", "y"]}), index=False)
    assert table.splitlines()[2:] == ["| 1.234.567 | x |", "| 0,50 | y |"]
