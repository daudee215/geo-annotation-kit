"""The geopandas loaders, exercised against a real GeoPackage.

These tests exist because the loaders were written and never run. Shipping a
code path that claims to read a GeoPackage without ever reading one is worse
than not shipping it, and the first thing that happened when the fixture was
built was a bug: a column with a null income reported zero percent null,
because pandas represents missing numbers as NaN and `nan not in (None, "")`
is True. Neither the CSV nor the GeoJSON reader can produce NaN, so nothing in
the dependency-free suite could have caught it.

The whole module skips when geopandas is absent, and the skip message says so,
because the core of this package is meant to install without it.
"""

import os
import tempfile
import unittest

from gak import corpus

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(os.path.dirname(HERE), "fixtures")
GEOPACKAGE = os.path.join(FIXTURES, "amsterdam_sample.gpkg")

try:
    import geopandas  # noqa: F401
    HAVE_GEOPANDAS = True
except ImportError:
    HAVE_GEOPANDAS = False


@unittest.skipUnless(
    HAVE_GEOPANDAS,
    "geopandas absent; the GeoPackage loaders were NOT exercised in this run. "
    "Install with: pip install 'geo-annotation-kit[geo]'",
)
class TestGeoPackage(unittest.TestCase):
    def test_a_named_layer_is_read(self):
        units = corpus.from_vector(GEOPACKAGE, layer="districts")
        self.assertIn("districts.population", units.keys)
        self.assertIn("districts.density_class", units.keys)

    def test_the_geometry_column_is_not_offered_for_annotation(self):
        units = corpus.from_vector(GEOPACKAGE, layer="districts")
        self.assertNotIn("districts.geometry", units.keys)

    def test_the_layer_geometry_type_is_carried_onto_every_unit(self):
        polygons = corpus.from_vector(GEOPACKAGE, layer="districts")
        points = corpus.from_vector(GEOPACKAGE, layer="stations")
        self.assertEqual(polygons.get("districts.population").geometry_type, "Polygon")
        self.assertEqual(points.get("stations.elevation_m").geometry_type, "Point")

    def test_nan_is_counted_as_missing(self):
        """The regression. pandas writes a missing float as NaN, and NaN is not
        None and not the empty string, so a membership test counted it as
        present and every geodata null vanished from the annotator's evidence."""
        units = corpus.from_vector(GEOPACKAGE, layer="districts")
        income = units.get("districts.mean_income_eur")
        self.assertAlmostEqual(income.null_share, 0.25, places=4)
        self.assertEqual(income.distinct, 3)

    def test_nan_is_missing_in_a_point_layer_too(self):
        units = corpus.from_vector(GEOPACKAGE, layer="stations")
        self.assertAlmostEqual(
            units.get("stations.temperature_c").null_share, 0.25, places=4
        )

    def test_a_nan_does_not_appear_among_the_example_values(self):
        units = corpus.from_vector(GEOPACKAGE, layer="districts")
        examples = units.get("districts.mean_income_eur").examples
        self.assertTrue(examples)
        for value in examples:
            self.assertNotIn("nan", value.lower())

    def test_pandas_dtypes_are_reported_rather_than_re_inferred(self):
        """A file that declares its types is believed. Re-inferring would throw
        away information the standard library readers do not have."""
        units = corpus.from_vector(GEOPACKAGE, layer="districts")
        self.assertEqual(units.get("districts.population").dtype, "int64")
        self.assertEqual(units.get("districts.area_ha").dtype, "float64")

    def test_a_datetime_column_survives_as_a_datetime(self):
        units = corpus.from_vector(GEOPACKAGE, layer="stations")
        self.assertIn("datetime", units.get("stations.measured_at").dtype)

    def test_load_dispatches_a_gpkg_to_the_geopandas_reader(self):
        units = corpus.load(GEOPACKAGE, layer="stations")
        self.assertIn("stations.station_id", units.keys)

    def test_a_frame_can_be_used_without_touching_disk(self):
        """The path a caller takes with a frame straight from a PDOK WFS call."""
        import geopandas as gpd
        from shapely.geometry import Point

        frame = gpd.GeoDataFrame(
            {
                "code": ["a", "b"],
                "value": [1.5, None],
                "geometry": [Point(0, 0), Point(1, 1)],
            },
            crs="EPSG:28992",
        )
        units = corpus.from_geodataframe(frame, layer="wfs_result", source="pdok")
        self.assertEqual(units.keys, ("wfs_result.code", "wfs_result.value"))
        self.assertAlmostEqual(units.get("wfs_result.value").null_share, 0.5, places=4)
        self.assertEqual(units.get("wfs_result.code").geometry_type, "Point")

    def test_a_mixed_geometry_layer_is_reported_as_mixed(self):
        """A mixed layer is a data quality finding in itself and the annotator
        should see it rather than be told the layer is whatever came first."""
        import geopandas as gpd
        from shapely.geometry import Point, Polygon

        frame = gpd.GeoDataFrame(
            {
                "code": ["a", "b"],
                "geometry": [Point(0, 0), Polygon([(0, 0), (1, 0), (1, 1)])],
            },
            crs="EPSG:28992",
        )
        units = corpus.from_geodataframe(frame, layer="mixed")
        self.assertTrue(units.get("mixed.code").geometry_type.startswith("mixed:"))

    def test_a_corpus_from_a_geopackage_round_trips(self):
        units = corpus.from_vector(GEOPACKAGE, layer="districts")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "corpus.jsonl")
            units.write(path)
            restored = corpus.Corpus.read(path)
        self.assertEqual(restored.keys, units.keys)
        self.assertAlmostEqual(
            restored.get("districts.mean_income_eur").null_share, 0.25, places=4
        )

    def test_both_layers_can_be_combined_into_one_corpus(self):
        combined = corpus.Corpus()
        for layer in ("districts", "stations"):
            for unit in corpus.from_vector(GEOPACKAGE, layer=layer):
                combined.add(unit)
        self.assertEqual(combined.layers, ("districts", "stations"))
        self.assertGreaterEqual(len(combined), 14)


class TestMissingValueDetection(unittest.TestCase):
    """Runs with or without geopandas: the predicate is standard library."""

    def test_none_and_empty_string_are_missing(self):
        self.assertTrue(corpus._is_missing(None))
        self.assertTrue(corpus._is_missing(""))

    def test_nan_is_missing_without_needing_pandas(self):
        self.assertTrue(corpus._is_missing(float("nan")))

    def test_zero_and_false_are_not_missing(self):
        """The trap next door. A population of 0 and a flag of False are values,
        and a truthiness test would have discarded both."""
        self.assertFalse(corpus._is_missing(0))
        self.assertFalse(corpus._is_missing(0.0))
        self.assertFalse(corpus._is_missing(False))

    def test_ordinary_values_are_not_missing(self):
        self.assertFalse(corpus._is_missing("Nominal"))
        self.assertFalse(corpus._is_missing(42))


if __name__ == "__main__":
    unittest.main()
