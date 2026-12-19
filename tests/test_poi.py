from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crime_xai.config import PoiSpec
from crime_xai.features.poi import feature_names, poi_features, read_pois

SPEC = PoiSpec(
    url="http://fake/il.osm.pbf",
    classes={
        "bar": {"amenity": ("bar", "pub")},
        "liquor_store": {"shop": ("alcohol",)},
        "shop": {"shop": ("*",)},
    },
    radius_m=150,
    margin_m=1000,
)

OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="test">
  <node id="1" version="1" lat="41.900" lon="-87.700"><tag k="amenity" v="pub"/></node>
  <node id="2" version="1" lat="41.900" lon="-87.600"><tag k="amenity" v="bench"/></node>
  <node id="10" version="1" lat="41.000" lon="-87.000"/>
  <node id="11" version="1" lat="41.000" lon="-86.998"/>
  <node id="12" version="1" lat="41.002" lon="-86.998"/>
  <node id="13" version="1" lat="41.002" lon="-87.000"/>
  <way id="100" version="1">
    <nd ref="10"/><nd ref="11"/><nd ref="12"/><nd ref="13"/><nd ref="10"/>
    <tag k="shop" v="alcohol"/><tag k="building" v="yes"/>
  </way>
  <way id="101" version="1">
    <nd ref="10"/><nd ref="11"/><nd ref="12"/>
    <tag k="shop" v="kiosk"/>
  </way>
</osm>
"""


def test_match_uses_wildcards_and_allows_several_classes():
    assert SPEC.match({"shop": "alcohol"}) == ["liquor_store", "shop"]
    assert SPEC.match({"shop": "bakery"}) == ["shop"]
    assert SPEC.match({"amenity": "bench"}) == []


def test_read_pois_takes_nodes_and_area_centroids_but_not_lines(tmp_path):
    path = tmp_path / "small.osm"
    path.write_text(OSM)

    out = read_pois(path, SPEC).sort_values(["class", "lon"]).reset_index(drop=True)

    assert out["class"].tolist() == ["bar", "liquor_store", "shop"]
    assert out.loc[0, ["lon", "lat"]].tolist() == pytest.approx([-87.7, 41.9])
    assert out.loc[1, ["lon", "lat"]].tolist() == pytest.approx([-86.999, 41.001])


def test_poi_features_nearest_distance_and_count_within_radius():
    points = pd.DataFrame(
        {
            "class": ["bar", "bar", "liquor_store", "shop"],
            "x": [100.0, 200.0, 1000.0, 0.0],
            "y": [0.0, 0.0, 0.0, 0.0],
        }
    )
    centres = np.array([[0.0, 0.0], [1000.0, 0.0]])

    out = poi_features(centres, points, SPEC)

    assert list(out.columns) == feature_names(SPEC)
    assert out["dist_bar"].tolist() == pytest.approx([100.0, 800.0])
    assert out["cnt_bar"].tolist() == [1, 0]
    assert out["dist_liquor_store"].tolist() == pytest.approx([1000.0, 0.0])


def test_poi_features_reject_a_class_with_no_points():
    points = pd.DataFrame({"class": ["bar"], "x": [0.0], "y": [0.0]})
    with pytest.raises(ValueError, match="liquor_store"):
        poi_features(np.zeros((1, 2)), points, SPEC)
