"""Schema, storage, corpus loading, disagreement and adjudication.

The adjudication tests are the ones that matter for anyone reusing a gold
standard this package produces: a tie must not become a label, and a human
decision must not be recordable without a reason.
"""

import json
import os
import tempfile
import unittest

from gak import adjudicate, corpus, disagreement, report
from gak.schema import CCD_SCHEMA, Axis, Schema, ordinal_difference
from gak.store import AnnotationSet

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(os.path.dirname(HERE), "fixtures")


class TestSchema(unittest.TestCase):
    def test_the_quality_axis_is_ordinal_and_the_others_are_not(self):
        self.assertTrue(CCD_SCHEMA.axis("quality").is_ordinal)
        self.assertFalse(CCD_SCHEMA.axis("concept").is_ordinal)
        self.assertFalse(CCD_SCHEMA.axis("support").is_ordinal)

    def test_stevens_order_is_the_declared_order(self):
        self.assertEqual(
            CCD_SCHEMA.axis("quality").labels,
            ("Nominal", "Ordinal", "Interval", "Ratio"),
        )

    def test_ordinal_distance_respects_the_scale(self):
        difference = ordinal_difference(CCD_SCHEMA.axis("quality").labels)
        near = difference("Interval", "Ratio")
        far = difference("Interval", "Nominal")
        self.assertLess(near, far)
        self.assertEqual(difference("Ratio", "Ratio"), 0.0)

    def test_an_unknown_label_is_rejected(self):
        with self.assertRaises(ValueError):
            CCD_SCHEMA.validate({"quality": "Categorical"}, partial=True)

    def test_a_missing_axis_is_allowed_only_when_partial(self):
        CCD_SCHEMA.validate({"quality": "Ratio"}, partial=True)
        with self.assertRaises(ValueError):
            CCD_SCHEMA.validate({"quality": "Ratio"}, partial=False)

    def test_duplicate_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            Axis(name="broken", labels=("a", "a"))

    def test_an_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            Axis(name="broken", labels=("a", "b"), kind="interval")

    def test_a_schema_round_trips_through_a_dict(self):
        restored = Schema.from_dict(CCD_SCHEMA.as_dict())
        self.assertEqual(restored.axis_names, CCD_SCHEMA.axis_names)
        self.assertTrue(restored.axis("quality").is_ordinal)


class TestStore(unittest.TestCase):
    def _set(self):
        annotations = AnnotationSet(CCD_SCHEMA)
        annotations.add("l.f1", "ana", {"concept": "Field", "quality": "Interval"})
        annotations.add("l.f1", "bram", {"concept": "Field", "quality": "Ratio"})
        annotations.add("l.f2", "ana", {"concept": "Object", "quality": "Nominal"})
        return annotations

    def test_a_matrix_omits_blank_axes_rather_than_inventing_a_label(self):
        annotations = self._set()
        annotations.add("l.f3", "cato", {"support": "Point"})
        matrix = annotations.matrix("quality")
        self.assertNotIn("l.f3", matrix)

    def test_a_second_opinion_supersedes_without_erasing_the_first(self):
        annotations = self._set()
        annotations.add("l.f1", "ana", {"quality": "Ratio"}, note="changed my mind")
        self.assertEqual(annotations.matrix("quality")["l.f1"]["ana"], "Ratio")
        self.assertEqual(len(annotations), 4)

    def test_round_trip_through_a_file_preserves_the_schema(self):
        annotations = self._set()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.jsonl")
            annotations.write(path)
            restored = AnnotationSet.read(path)
        self.assertEqual(len(restored), len(annotations))
        self.assertTrue(restored.schema.axis("quality").is_ordinal)

    def test_a_file_without_a_schema_header_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "bad.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"unit": "x", "annotator": "a"}) + "\n")
            with self.assertRaises(ValueError):
                AnnotationSet.read(path)

    def test_merging_the_same_file_twice_adds_nothing(self):
        annotations = self._set()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.jsonl")
            annotations.write(path)
            annotations.append_to(path)
            self.assertEqual(len(AnnotationSet.read(path)), len(annotations))

    def test_coverage_counts_double_annotated_units(self):
        self.assertEqual(self._set().coverage()["double_annotated"], 1)


class TestCorpus(unittest.TestCase):
    def test_geojson_units_carry_the_geometry_type(self):
        units = corpus.from_geojson(os.path.join(FIXTURES, "noise_contours.geojson"))
        self.assertGreater(len(units), 0)
        self.assertEqual(units.get("noise_contours.level_db").geometry_type, "Polygon")

    def test_the_geometry_column_is_not_a_unit(self):
        units = corpus.from_csv(os.path.join(FIXTURES, "districts.csv"))
        self.assertNotIn("districts.geometry", units.keys)

    def test_dtype_inference_stays_coarse_on_purpose(self):
        """A year and a count are both integers here. Guessing harder would put
        a wrong answer in front of the annotator and bias the labels."""
        units = corpus.from_csv(os.path.join(FIXTURES, "districts.csv"))
        self.assertEqual(units.get("districts.survey_year").dtype, "integer")
        self.assertEqual(units.get("districts.population").dtype, "integer")

    def test_sampling_is_reproducible_and_stratified(self):
        combined = corpus.Corpus()
        for path, loader in (
            ("noise_contours.geojson", corpus.from_geojson),
            ("districts.csv", corpus.from_csv),
            ("stations.csv", corpus.from_csv),
        ):
            for unit in loader(os.path.join(FIXTURES, path)):
                combined.add(unit)
        first = combined.sample(6).keys
        second = combined.sample(6).keys
        self.assertEqual(first, second)
        self.assertGreaterEqual(len({k.split(".")[0] for k in first}), 2)

    def test_a_corpus_round_trips_through_a_file(self):
        units = corpus.from_csv(os.path.join(FIXTURES, "stations.csv"))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "corpus.jsonl")
            units.write(path)
            restored = corpus.Corpus.read(path)
        self.assertEqual(restored.keys, units.keys)

    def test_the_missing_geopandas_message_names_the_package(self):
        try:
            import geopandas  # noqa: F401
            self.skipTest("geopandas is installed, so the fallback cannot be exercised")
        except ImportError:
            pass
        with self.assertRaises(ImportError) as caught:
            corpus.from_vector("nowhere.gpkg")
        self.assertIn("geopandas", str(caught.exception))


class TestDisagreement(unittest.TestCase):
    MATRIX = {
        "u1": {"a": "Interval", "b": "Ratio", "c": "Interval"},
        "u2": {"a": "Nominal", "b": "Nominal", "c": "Nominal"},
        "u3": {"a": "Nominal", "b": "Ratio", "c": "Nominal"},
    }

    def test_agreed_units_are_not_contested(self):
        rows = disagreement.contested(self.MATRIX, CCD_SCHEMA.axis("quality"))
        self.assertNotIn("u2", [row.unit for row in rows])

    def test_a_distant_split_outranks_a_neighbouring_one(self):
        rows = disagreement.contested(self.MATRIX, CCD_SCHEMA.axis("quality"))
        self.assertEqual(rows[0].unit, "u3")

    def test_confusion_pairs_are_unordered(self):
        pairs = disagreement.confusion_pairs(self.MATRIX)
        for row in pairs:
            self.assertEqual(tuple(sorted(row["labels"])), row["labels"])

    def test_skew_is_reported_so_percent_agreement_can_be_read(self):
        distribution = disagreement.label_distribution(self.MATRIX)
        self.assertGreater(distribution["chance_agreement"], 0.0)
        self.assertEqual(distribution["total"], 9)

    def test_the_outlying_annotator_sorts_first(self):
        rows = disagreement.per_annotator(self.MATRIX, CCD_SCHEMA.axis("quality"))
        self.assertEqual(rows[0]["annotator"], "b")


class TestAdjudication(unittest.TestCase):
    def test_unanimity_resolves_without_a_human(self):
        matrix = {"u1": {"a": "Ratio", "b": "Ratio", "c": "Ratio"}}
        decision = adjudicate.resolve(matrix, "quality")[0]
        self.assertEqual(decision.basis, adjudicate.UNANIMOUS)
        self.assertFalse(decision.contested)

    def test_a_majority_resolves_and_keeps_the_dissent(self):
        matrix = {"u1": {"a": "Ratio", "b": "Ratio", "c": "Interval"}}
        decision = adjudicate.resolve(matrix, "quality")[0]
        self.assertEqual(decision.basis, adjudicate.MAJORITY)
        self.assertEqual(decision.dissent, {"c": "Interval"})

    def test_a_tie_is_left_open_rather_than_broken(self):
        """The rule that matters. A coin toss recorded as ground truth is worse
        than a smaller benchmark."""
        matrix = {"u1": {"a": "Ratio", "b": "Interval"}}
        decision = adjudicate.resolve(matrix, "quality")[0]
        self.assertFalse(decision.resolved)
        self.assertIn("tie", decision.reason)

    def test_a_single_opinion_is_not_a_gold_label(self):
        matrix = {"u1": {"a": "Ratio"}}
        self.assertFalse(adjudicate.resolve(matrix, "quality")[0].resolved)

    def test_requiring_unanimity_rejects_a_majority(self):
        matrix = {"u1": {"a": "Ratio", "b": "Ratio", "c": "Interval"}}
        decision = adjudicate.resolve(matrix, "quality", require_unanimous=True)[0]
        self.assertFalse(decision.resolved)

    def test_adjudication_without_a_reason_is_refused(self):
        decisions = adjudicate.resolve({"u1": {"a": "Ratio", "b": "Interval"}}, "quality")
        with self.assertRaises(ValueError):
            adjudicate.adjudicate(decisions, "u1", "Ratio", "someone", "  ")

    def test_adjudication_without_a_named_adjudicator_is_refused(self):
        decisions = adjudicate.resolve({"u1": {"a": "Ratio", "b": "Interval"}}, "quality")
        with self.assertRaises(ValueError):
            adjudicate.adjudicate(decisions, "u1", "Ratio", "", "because")

    def test_an_adjudicated_label_must_be_in_the_schema(self):
        decisions = adjudicate.resolve({"u1": {"a": "Ratio", "b": "Interval"}}, "quality")
        with self.assertRaises(ValueError):
            adjudicate.adjudicate(
                decisions, "u1", "Categorical", "me", "reason", schema=CCD_SCHEMA
            )

    def test_adjudication_records_who_and_why(self):
        decisions = adjudicate.resolve({"u1": {"a": "Ratio", "b": "Interval"}}, "quality")
        updated = adjudicate.adjudicate(
            decisions, "u1", "Interval", "m.d.tasleem", "datum-relative height",
            schema=CCD_SCHEMA,
        )
        decision = updated[0]
        self.assertEqual(decision.basis, adjudicate.ADJUDICATED)
        self.assertEqual(decision.adjudicator, "m.d.tasleem")
        self.assertIn("datum", decision.reason)
        self.assertEqual(decision.dissent, {"a": "Ratio"})

    def test_unresolved_units_are_not_written_to_the_gold_standard(self):
        matrix = {
            "u1": {"a": "Ratio", "b": "Ratio"},
            "u2": {"a": "Ratio", "b": "Interval"},
        }
        decisions = adjudicate.resolve(matrix, "quality")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "gold.jsonl")
            adjudicate.write_gold(decisions, path, CCD_SCHEMA)
            _schema, restored = adjudicate.read_gold(path)
        self.assertEqual([d.unit for d in restored], ["u1"])

    def test_scoring_ignores_units_the_gold_standard_left_open(self):
        matrix = {
            "u1": {"a": "Ratio", "b": "Ratio"},
            "u2": {"a": "Ratio", "b": "Interval"},
        }
        decisions = adjudicate.resolve(matrix, "quality")
        scored = adjudicate.score_against_gold(matrix, decisions)
        self.assertEqual(scored["gold_units"], 1)
        for row in scored["annotators"]:
            self.assertEqual(row["scored"], 1)


class TestReport(unittest.TestCase):
    def _annotations(self):
        annotations = AnnotationSet(CCD_SCHEMA)
        data = {
            "l.a": {"ana": "Interval", "bram": "Ratio", "cato": "Interval"},
            "l.b": {"ana": "Nominal", "bram": "Nominal", "cato": "Nominal"},
            "l.c": {"ana": "Ordinal", "bram": "Nominal", "cato": "Ordinal"},
            "l.d": {"ana": "Ratio", "bram": "Ratio", "cato": "Ratio"},
        }
        for unit, votes in data.items():
            for annotator, label in votes.items():
                annotations.add(unit, annotator, {"quality": label})
        return annotations

    def test_the_report_warns_when_the_sample_is_small(self):
        text = report.build(self._annotations(), resamples=50)
        self.assertIn("Fewer than 20 units", text)

    def test_the_report_states_a_verdict(self):
        text = report.build(self._annotations(), resamples=50)
        self.assertIn("## Verdict", text)

    def test_an_axis_with_no_annotations_is_reported_not_skipped(self):
        text = report.build(self._annotations(), resamples=50)
        self.assertIn("No annotations on this axis.", text)

    def test_the_report_carries_no_em_dashes(self):
        self.assertNotIn("—", report.build(self._annotations(), resamples=50))


if __name__ == "__main__":
    unittest.main()
