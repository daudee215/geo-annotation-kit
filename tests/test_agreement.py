"""The statistics, checked against a reference implementation and against theory.

The cross-check in TestAgainstReference is the important one. Agreement
coefficients are easy to write plausibly and wrongly, and an implementation
that has only been tested against its own output is worth nothing. It skips
when the reference package is absent so the suite still runs with no
dependencies, and the skip message says what was not checked rather than
passing silently.
"""

import unittest

from gak import agreement as ag

# Krippendorff (2011), three observers, missing data. Reproduced here as the
# canonical shape the coincidence method has to handle: uneven annotator counts
# per unit and units nobody can pair.
KRIPPENDORFF_A = [None, None, None, None, None, "3", "4", "1", "2", "1", "1", "3", "3", None, "3"]
KRIPPENDORFF_B = ["1", None, "2", "1", "3", "3", "4", "3", None, None, None, None, None, None, None]
KRIPPENDORFF_C = [None, None, "2", "1", "3", "4", "4", None, "2", "1", "1", "3", "3", None, "4"]
KRIPPENDORFF_LABELS = ["1", "2", "3", "4"]


def krippendorff_matrix():
    matrix = {}
    for index, values in enumerate(
        zip(KRIPPENDORFF_A, KRIPPENDORFF_B, KRIPPENDORFF_C), start=1
    ):
        row = {}
        for name, value in zip("ABC", values):
            if value is not None:
                row[name] = value
        matrix[str(index)] = row
    return matrix


PERFECT = {
    "u1": {"a": "Nominal", "b": "Nominal"},
    "u2": {"a": "Ordinal", "b": "Ordinal"},
    "u3": {"a": "Interval", "b": "Interval"},
    "u4": {"a": "Ratio", "b": "Ratio"},
    "u5": {"a": "Nominal", "b": "Nominal"},
}
SCALE = ["Nominal", "Ordinal", "Interval", "Ratio"]


class TestAgainstReference(unittest.TestCase):
    """Cross-check against the `krippendorff` package if it is installed."""

    def setUp(self):
        try:
            import krippendorff  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest(
                "reference packages absent; alpha was NOT cross-checked in this "
                "run. Install with: pip install krippendorff numpy"
            )

    def _reference(self, level):
        import numpy as np
        import krippendorff as kd

        rows = []
        for series in (KRIPPENDORFF_A, KRIPPENDORFF_B, KRIPPENDORFF_C):
            rows.append([np.nan if v is None else float(v) for v in series])
        return kd.alpha(
            reliability_data=np.array(rows, dtype=float),
            level_of_measurement=level,
        )

    def test_nominal_alpha_matches_the_reference(self):
        mine = ag.krippendorff_alpha(
            krippendorff_matrix(), KRIPPENDORFF_LABELS, "nominal"
        ).value
        self.assertAlmostEqual(mine, self._reference("nominal"), places=6)

    def test_ordinal_alpha_matches_the_reference(self):
        mine = ag.krippendorff_alpha(
            krippendorff_matrix(), KRIPPENDORFF_LABELS, "ordinal"
        ).value
        self.assertAlmostEqual(mine, self._reference("ordinal"), places=6)


class TestAlphaProperties(unittest.TestCase):
    """Properties that hold whether or not the reference package is present."""

    def test_perfect_agreement_is_one(self):
        result = ag.krippendorff_alpha(PERFECT, SCALE, "nominal")
        self.assertAlmostEqual(result.value, 1.0, places=9)

    def test_systematic_opposition_is_negative(self):
        opposed = {
            "u1": {"a": "Nominal", "b": "Ratio"},
            "u2": {"a": "Ratio", "b": "Nominal"},
            "u3": {"a": "Nominal", "b": "Ratio"},
            "u4": {"a": "Ratio", "b": "Nominal"},
            "u5": {"a": "Nominal", "b": "Ratio"},
            "u6": {"a": "Ratio", "b": "Nominal"},
        }
        self.assertLess(ag.krippendorff_alpha(opposed, SCALE, "nominal").value, 0.0)

    def test_ordinal_beats_nominal_when_errors_are_neighbours(self):
        """The claim the package exists to make.

        Every disagreement here is one step on Stevens' scale. A nominal
        statistic charges each as a full error; an ordinal one charges what it
        is worth, and the gap between the two figures is the cost of scoring an
        ordered axis as though it were unordered.
        """
        neighbours = {
            "u1": {"a": "Interval", "b": "Ratio"},
            "u2": {"a": "Nominal", "b": "Ordinal"},
            "u3": {"a": "Ordinal", "b": "Interval"},
            "u4": {"a": "Ratio", "b": "Ratio"},
            "u5": {"a": "Nominal", "b": "Nominal"},
            "u6": {"a": "Interval", "b": "Interval"},
        }
        nominal = ag.krippendorff_alpha(neighbours, SCALE, "nominal").value
        ordinal = ag.krippendorff_alpha(neighbours, SCALE, "ordinal").value
        self.assertGreater(ordinal, nominal)

    def test_ordinal_requires_an_order(self):
        with self.assertRaises(ValueError):
            ag.krippendorff_alpha(PERFECT, None, "ordinal")

    def test_a_label_absent_from_the_declared_order_is_an_error(self):
        """Silently extending the order would make the ordinal metric depend on
        the order labels happened to appear in."""
        with self.assertRaises(ValueError):
            ag.krippendorff_alpha(PERFECT, ["Nominal", "Ordinal"], "ordinal")

    def test_unpairable_units_are_excluded_not_counted_as_agreement(self):
        singletons = dict(PERFECT)
        singletons["lonely"] = {"a": "Ratio"}
        result = ag.krippendorff_alpha(singletons, SCALE, "nominal")
        self.assertEqual(result.units, len(PERFECT))

    def test_an_unknown_level_is_rejected(self):
        with self.assertRaises(ValueError):
            ag.krippendorff_alpha(PERFECT, SCALE, "interval")


class TestKappas(unittest.TestCase):
    def test_cohen_needs_exactly_two_annotators(self):
        three = {"u1": {"a": "Nominal", "b": "Nominal", "c": "Nominal"}}
        self.assertIsNone(ag.cohen_kappa(three).value)

    def test_cohen_on_perfect_agreement(self):
        self.assertAlmostEqual(ag.cohen_kappa(PERFECT).value, 1.0, places=9)

    def test_kappa_is_undefined_when_one_label_is_used_throughout(self):
        """Not zero. Zero would say the annotators agreed no better than chance
        when in fact the statistic has nothing to work with."""
        flat = {"u{0}".format(i): {"a": "Nominal", "b": "Nominal"} for i in range(5)}
        result = ag.cohen_kappa(flat)
        self.assertIsNone(result.value)
        self.assertIn("undefined", result.note)

    def test_fleiss_reports_units_dropped_for_uneven_counts(self):
        uneven = {
            "u1": {"a": "Nominal", "b": "Nominal", "c": "Nominal"},
            "u2": {"a": "Ratio", "b": "Ratio", "c": "Ratio"},
            "u3": {"a": "Ordinal", "b": "Interval", "c": "Ordinal"},
            "u4": {"a": "Interval", "b": "Interval", "c": "Ratio"},
            "u5": {"a": "Nominal", "b": "Nominal", "c": "Ordinal"},
            "u6": {"a": "Nominal", "b": "Ordinal"},
        }
        result = ag.fleiss_kappa(uneven)
        self.assertIn("dropped", result.note)
        self.assertIn("1 unit ", result.note)


class TestDegenerateData(unittest.TestCase):
    """The cases where a coefficient is arithmetically fine and means nothing.

    All three coefficients have to agree about these, because a reviewer
    reading one figure of 1.0 beside two "not computable" figures on the same
    data will believe the 1.0, and it was the wrong one.
    """

    def test_alpha_refuses_when_one_label_is_used_throughout(self):
        """Not 1.0. Alpha corrects observed disagreement against expected
        disagreement, and when everybody used one label there is none of the
        second, so the ratio is 0/0. Reporting 1.0 said the annotators agreed
        perfectly when the data cannot tell a careful coder from one pressing
        the same key. The reference package raises here."""
        flat = {"u{0}".format(i): {"a": "Ratio", "b": "Ratio"} for i in range(6)}
        result = ag.krippendorff_alpha(flat, SCALE, "ordinal")
        self.assertIsNone(result.value)
        self.assertIn("undefined", result.note)

    def test_all_three_coefficients_refuse_the_same_degenerate_data(self):
        flat = {"u{0}".format(i): {"a": "Ratio", "b": "Ratio"} for i in range(6)}
        self.assertIsNone(ag.krippendorff_alpha(flat, SCALE, "ordinal").value)
        self.assertIsNone(ag.cohen_kappa(flat).value)
        self.assertIsNone(ag.fleiss_kappa(flat).value)


class TestMinimumSample(unittest.TestCase):
    """A coefficient over one unit is a number, not a measurement.

    geodata-server-bench refuses a percentile its sample cannot support and
    names the shortfall. These do the same, so the two packages do not disagree
    about whether a figure too small to mean anything gets printed.
    """

    def test_one_unit_is_refused_by_every_coefficient(self):
        tiny = {"u1": {"a": "Interval", "b": "Ratio"}}
        for result in (ag.krippendorff_alpha(tiny, SCALE, "ordinal"),
                       ag.cohen_kappa(tiny),
                       ag.fleiss_kappa(tiny)):
            self.assertIsNone(result.value, result.statistic)
            self.assertIn("this sample has 1", result.note)

    def test_the_note_names_both_the_requirement_and_the_shortfall(self):
        four = {
            "u1": {"a": "Interval", "b": "Ratio"},
            "u2": {"a": "Interval", "b": "Interval"},
            "u3": {"a": "Nominal", "b": "Ordinal"},
            "u4": {"a": "Ratio", "b": "Ratio"},
        }
        note = ag.krippendorff_alpha(four, SCALE, "ordinal").note
        self.assertIn(str(ag.MINIMUM_FOR["Krippendorff's alpha"]), note)
        self.assertIn("this sample has 4", note)

    def test_the_floor_does_not_bite_on_a_sample_that_clears_it(self):
        self.assertIsNotNone(ag.krippendorff_alpha(PERFECT, SCALE, "nominal").value)
        self.assertIsNotNone(ag.cohen_kappa(PERFECT).value)


class TestPercentAgreement(unittest.TestCase):
    def test_it_is_one_on_perfect_agreement(self):
        self.assertAlmostEqual(ag.percent_agreement(PERFECT).value, 1.0, places=9)

    def test_it_carries_a_warning_not_to_quote_it_alone(self):
        self.assertIn("chance", ag.percent_agreement(PERFECT).note)

    def test_it_is_high_where_alpha_is_zero(self):
        """The reason both are reported. With a skewed label distribution, two
        annotators sharing no judgement still agree most of the time."""
        skewed = {}
        for i in range(18):
            skewed["u{0}".format(i)] = {"a": "Nominal", "b": "Nominal"}
        skewed["x"] = {"a": "Nominal", "b": "Ratio"}
        skewed["y"] = {"a": "Ratio", "b": "Nominal"}
        percent = ag.percent_agreement(skewed).value
        alpha = ag.krippendorff_alpha(skewed, SCALE, "nominal").value
        self.assertGreater(percent, 0.85)
        self.assertLess(alpha, 0.2)


class TestBootstrap(unittest.TestCase):
    def test_an_interval_brackets_the_point_estimate(self):
        matrix = krippendorff_matrix()
        statistic = lambda m: ag.krippendorff_alpha(m, KRIPPENDORFF_LABELS, "nominal")
        result = ag.with_interval(matrix, statistic, resamples=200)
        self.assertIsNotNone(result.low)
        self.assertLessEqual(result.low, result.value + 1e-9)
        self.assertGreaterEqual(result.high, result.value - 1e-9)

    def test_it_is_deterministic(self):
        matrix = krippendorff_matrix()
        statistic = lambda m: ag.krippendorff_alpha(m, KRIPPENDORFF_LABELS, "nominal")
        first = ag.bootstrap_interval(matrix, statistic, resamples=100)
        second = ag.bootstrap_interval(matrix, statistic, resamples=100)
        self.assertEqual(first, second)

    def test_too_few_units_returns_no_interval_rather_than_a_fake_one(self):
        tiny = {"u1": {"a": "Nominal", "b": "Nominal"}}
        statistic = lambda m: ag.krippendorff_alpha(m, SCALE, "nominal")
        self.assertEqual(ag.bootstrap_interval(tiny, statistic), (None, None))


class TestInterpret(unittest.TestCase):
    def test_bands_are_attributed_to_their_source(self):
        self.assertIn("Landis and Koch", ag.interpret(0.9))

    def test_below_zero_is_named_as_worse_than_chance(self):
        self.assertIn("worse than chance", ag.interpret(-0.2))

    def test_none_is_not_reported_as_a_band(self):
        self.assertEqual(ag.interpret(None), "not computable")


if __name__ == "__main__":
    unittest.main()
