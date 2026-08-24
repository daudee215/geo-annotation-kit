"""A calibration round from end to end, on three small layers.

The annotations below are hand written to reproduce the disagreements this task
actually produces, rather than sampled to make the numbers look good. Four of
them are worth knowing about before reading the output, because each is a real
ambiguity rather than carelessness:

  level_db and temperature_c   Interval or Ratio. Decibels are logarithmic and
                               degrees Celsius have an arbitrary zero, so both
                               are interval, and calling either ratio licences
                               multiplication that means nothing. Annotators
                               who work with the data daily still split on it.
  elevation_m                  Interval or Ratio, and the answer depends on
                               the vertical datum. Against NAP, zero is a
                               convention, so interval. Against the geoid as a
                               physical surface, an argument for ratio exists.
                               This one is genuinely contested.
  density_class and band       Nominal or Ordinal. "high" and "70-75" carry an
                               order, and an annotator reading them as codes
                               will call them nominal. The guidance is silent,
                               which is the finding.
  population                   Ratio or Count. Both are defensible and the
                               schema offers only one, which is a schema fault
                               rather than an annotator fault.

Run: python3 demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gak import adjudicate, agreement, corpus, disagreement, report
from gak.schema import CCD_SCHEMA
from gak.store import AnnotationSet

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures")

# unit -> annotator -> (concept, quality, support). None leaves the axis blank,
# which an annotator is allowed to do and which alpha handles.
LABELS = {
    "noise_contours.contour_id":   {"ana": ("Object", "Nominal", "Region"), "bram": ("Object", "Nominal", "Region"), "cato": ("Object", "Nominal", "Region")},
    "noise_contours.level_db":     {"ana": ("Field", "Interval", "Region"), "bram": ("Field", "Ratio", "Region"),   "cato": ("Field", "Interval", "Region")},
    "noise_contours.band":         {"ana": ("Field", "Ordinal", "Region"),  "bram": ("Field", "Nominal", "Region"), "cato": ("Field", "Ordinal", "Region")},
    "noise_contours.source_year":  {"ana": ("Object", "Interval", "Region"),"bram": ("Object", "Interval", "Region"),"cato": ("Object", "Ordinal", "Region")},
    "noise_contours.method":       {"ana": ("Object", "Nominal", "Region"), "bram": ("Object", "Nominal", "Region"), "cato": ("Object", "Nominal", "Region")},
    "noise_contours.road_class":   {"ana": ("Object", "Ordinal", "Region"), "bram": ("Object", "Nominal", "Region"), "cato": ("Object", "Nominal", "Region")},

    "districts.district_code":     {"ana": ("Object", "Nominal", "Region"), "bram": ("Object", "Nominal", "Region"), "cato": ("Object", "Nominal", "Region")},
    "districts.district_name":     {"ana": ("Object", "Nominal", "Region"), "bram": ("Object", "Nominal", "Region"), "cato": ("Object", "Nominal", "Region")},
    "districts.population":        {"ana": ("Object", "Ratio", "Region"),   "bram": ("Object", "Ratio", "Region"),   "cato": ("Object", "Ratio", "Region")},
    "districts.area_ha":           {"ana": ("Object", "Ratio", "Region"),   "bram": ("Object", "Ratio", "Region"),   "cato": ("Object", "Ratio", "Region")},
    "districts.households":        {"ana": ("Object", "Ratio", "Region"),   "bram": ("Object", "Ratio", "Region"),   "cato": ("Object", "Ratio", "Region")},
    "districts.mean_income_eur":   {"ana": ("Object", "Ratio", "Region"),   "bram": ("Object", "Ratio", "Region"),   "cato": ("Object", "Interval", "Region")},
    "districts.density_class":     {"ana": ("Object", "Ordinal", "Region"), "bram": ("Object", "Nominal", "Region"), "cato": ("Object", "Ordinal", "Region")},
    "districts.survey_year":       {"ana": ("Object", "Interval", "Region"),"bram": ("Object", "Interval", "Region"),"cato": ("Object", "Ordinal", "Region")},

    "stations.station_id":         {"ana": ("Object", "Nominal", "Point"),  "bram": ("Object", "Nominal", "Point"),  "cato": ("Object", "Nominal", "Point")},
    "stations.operator":           {"ana": ("Object", "Nominal", "Point"),  "bram": ("Object", "Nominal", "Point"),  "cato": ("Object", "Nominal", "Point")},
    "stations.elevation_m":        {"ana": ("Field", "Interval", "Point"),  "bram": ("Field", "Ratio", "Point"),     "cato": ("Object", "Interval", "Point")},
    "stations.temperature_c":      {"ana": ("Field", "Interval", "Point"),  "bram": ("Field", "Ratio", "Point"),     "cato": ("Field", "Interval", "Point")},
    "stations.measured_at":        {"ana": ("Event", "Interval", "Point"),  "bram": ("Event", "Interval", "Point"),  "cato": ("Object", "Interval", "Point")},
    "stations.quality_flag":       {"ana": ("Object", "Ordinal", "Point"),  "bram": ("Object", "Nominal", "Point"),  "cato": (None, None, "Point")},
    "stations.readings_count":     {"ana": ("Object", "Ratio", "Point"),    "bram": ("Object", "Ratio", "Point"),    "cato": ("Object", "Ratio", "Point")},
}

NOTES = {
    ("cato", "stations.quality_flag"): (
        "valid and suspect look ordered to me but the guidance does not say "
        "whether a two-value flag counts as ordinal, so I have left it blank"
    ),
    ("bram", "noise_contours.level_db"): "treating dB as a measured magnitude",
    ("cato", "stations.elevation_m"): (
        "the station is the thing carrying the value here, not a surface"
    ),
}


def heading(text: str) -> None:
    print()
    print("=" * 74)
    print(text)
    print("=" * 74)


def build_corpus():
    parts = [
        corpus.from_geojson(os.path.join(FIXTURES, "noise_contours.geojson")),
        corpus.from_csv(os.path.join(FIXTURES, "districts.csv")),
        corpus.from_csv(os.path.join(FIXTURES, "stations.csv")),
    ]
    combined = corpus.Corpus()
    for part in parts:
        for unit in part:
            combined.add(unit)
    return combined


def build_annotations() -> AnnotationSet:
    annotations = AnnotationSet(CCD_SCHEMA)
    for unit, by_annotator in LABELS.items():
        for annotator, (concept, quality, support) in by_annotator.items():
            labels = {}
            if concept is not None:
                labels["concept"] = concept
            if quality is not None:
                labels["quality"] = quality
            if support is not None:
                labels["support"] = support
            annotations.add(
                unit, annotator, labels,
                note=NOTES.get((annotator, unit), ""),
                round_name="calibration-1",
            )
    return annotations


def main() -> None:
    units = build_corpus()
    heading("1. The corpus, read from three files")
    print("{0} units across {1} layers: {2}".format(
        len(units), len(units.layers), ", ".join(units.layers)))
    print()
    print(units.get("stations.temperature_c").describe())

    annotations = build_annotations()
    heading("2. What was annotated")
    coverage = annotations.coverage()
    print("{0} annotations, {1} units, {2} annotators".format(
        len(annotations), coverage["units"], coverage["annotators"]))
    print("units by number of opinions:", coverage["by_annotator_count"])

    heading("3. Agreement, per axis")
    for axis in CCD_SCHEMA.axes:
        matrix = annotations.matrix(axis.name)
        level = "ordinal" if axis.is_ordinal else "nominal"
        alpha = agreement.krippendorff_alpha(matrix, axis.labels, level)
        percent = agreement.percent_agreement(matrix)
        print()
        print("  {0} ({1})".format(axis.name, level))
        print("    " + str(percent))
        print("    " + str(alpha))
        print("    reading: " + agreement.interpret(alpha.value))
        if axis.is_ordinal:
            nominal = agreement.krippendorff_alpha(matrix, axis.labels, "nominal")
            print("    scored as nominal instead: {0:.3f}".format(nominal.value))
            print("    The ordinal figure is higher because most of the")
            print("    disagreement is between neighbours on Stevens' scale.")
            print("    Reporting the nominal figure would understate agreement")
            print("    on the one axis where the ordering is the point.")

    heading("4. Where the disagreement sits")
    quality = annotations.matrix("quality")
    for row in disagreement.confusion_pairs(quality, limit=4):
        print("  {0:<24}{1:>3}  {2:>6.0%} of all disagreement on quality".format(
            " and ".join(row["labels"]), row["count"], row["share"]))
    print()
    print("  hardest units on quality:")
    for row in disagreement.contested(quality, CCD_SCHEMA.axis("quality"), limit=5):
        print("   ", row)

    heading("5. By annotator")
    for row in disagreement.per_annotator(quality, CCD_SCHEMA.axis("quality")):
        print("  {0:<8}{1:>3} units  mean distance {2:.3f}  disagreed on {3}".format(
            row["annotator"], row["units"], row["mean_distance"], row["disagreed_on"]))

    heading("6. Building a gold standard")
    decisions = adjudicate.resolve(quality, "quality")
    summary = adjudicate.summarise(decisions)
    print("  {0} units: {1} resolved, {2} left open".format(
        summary["units"], summary["resolved"], summary["unresolved"]))
    print("  by basis:", summary["by_basis"])
    print()
    open_units = [d for d in decisions if not d.resolved]
    if open_units:
        print("  left open rather than tie broken:")
        for decision in open_units:
            print("    {0:<32}{1}".format(decision.unit, decision.reason))
    print()
    print("  Majority decisions that carry dissent:")
    for decision in decisions:
        if decision.resolved and decision.contested:
            print("    {0:<32}{1} over {2}".format(
                decision.unit, decision.label,
                ", ".join(sorted(set(decision.dissent.values())))))

    heading("7. One adjudication, with its reason recorded")
    decisions = adjudicate.adjudicate(
        decisions,
        unit="stations.elevation_m",
        label="Interval",
        adjudicator="m.d.tasleem",
        reason=(
            "Heights are given against NAP, whose zero is a datum convention "
            "rather than an absence of elevation, so the scale is interval. "
            "Ratio would licence saying one station is twice as high as "
            "another, which is not true of a datum-relative height."
        ),
        schema=CCD_SCHEMA,
    )
    decision = [d for d in decisions if d.unit == "stations.elevation_m"][0]
    print("  unit       ", decision.unit)
    print("  label      ", decision.label)
    print("  basis      ", decision.basis)
    print("  by         ", decision.adjudicator)
    print("  votes      ", decision.votes)
    print("  dissent    ", decision.dissent)
    print("  reason     ", decision.reason)

    heading("8. Scoring the annotators against the adjudicated labels")
    scored = adjudicate.score_against_gold(quality, decisions)
    print("  gold units:", scored["gold_units"], "by basis:", scored["gold_by_basis"])
    print()
    print("  " + scored["caveat"])
    print()
    bases = sorted({b for row in scored["annotators"] for b in row["by_basis"]})
    print("  {0:<8}{1:>8}".format("", "overall")
          + "".join("{0:>14}".format(b) for b in bases))
    for row in scored["annotators"]:
        cells = ""
        for basis in bases:
            tally = row["by_basis"].get(basis)
            cells += "{0:>14}".format(
                "-" if tally is None
                else "{0:.0%} of {1}".format(tally["accuracy"], tally["scored"])
            )
        print("  {0:<8}{1:>8}{2}".format(
            row["annotator"], "{0:.0%}".format(row["accuracy"]), cells))
    print()
    for row in scored["annotators"]:
        if row["top_errors"]:
            worst = row["top_errors"][0]
            print("  {0:<8}most often gave {1} where the gold is {2}".format(
                row["annotator"], worst["gave"], worst["gold"]))

    heading("9. The report a reviewer would read")
    text = report.build(annotations, title="Calibration round 1", resamples=200)
    print(text)


if __name__ == "__main__":
    main()
