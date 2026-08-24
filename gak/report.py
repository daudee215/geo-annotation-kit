"""One report, written to be read by whoever decides the corpus is ready.

The order is deliberate and is the argument the report is making. Coverage
first, because a headline alpha over four double-annotated units is not a
finding. Then the statistics, with the chance-corrected figure beside the raw
one and the skew that separates them. Then the disagreements, because that is
the part somebody can act on. The recommendation is last and is allowed to say
that the corpus is not ready.

Markdown, so it can go straight into a repository or a data management plan.
"""

from typing import Dict, Optional, Sequence

from . import agreement, disagreement
from .schema import Schema


def _fmt(value: Optional[float], places: int = 3) -> str:
    return "not computable" if value is None else "{0:.{1}f}".format(value, places)


def _band(value: Optional[float]) -> str:
    """The Landis and Koch band without the attribution trailing it."""
    return agreement.interpret(value).replace(" (Landis and Koch)", "")


# Statistics that treat every disagreement as one error. On an ordered axis
# that is the mistake this package exists to point out, so the name says so in
# the table rather than in a footnote the reader has already passed.
NOMINAL_ONLY = ("Fleiss' kappa", "Cohen's kappa")


def axis_section(
    matrix: Dict[str, Dict[str, str]],
    schema: Schema,
    axis_name: str,
    resamples: int = 500,
) -> str:
    axis = schema.axis(axis_name)
    level = "ordinal" if axis.is_ordinal else "nominal"
    lines = ["## Axis: {0} ({1})".format(axis.name, level)]
    if axis.description:
        lines += ["", axis.description]

    distribution = disagreement.label_distribution(matrix)
    percent = agreement.percent_agreement(matrix)
    alpha = agreement.with_interval(
        matrix,
        lambda m: agreement.krippendorff_alpha(m, axis.labels, level),
        resamples=resamples,
    )
    fleiss = agreement.fleiss_kappa(matrix)
    cohen = agreement.cohen_kappa(matrix)

    lines += [
        "",
        "| statistic | value | 95% interval | n |",
        "| --- | --- | --- | --- |",
    ]
    notes = []
    shown = []
    for result in (alpha, fleiss, cohen, percent):
        if result.value is None and result.statistic != "percent agreement":
            continue
        name = result.statistic
        if axis.is_ordinal and name in NOMINAL_ONLY:
            name += " (nominal, ignores the ordering)"
        interval = (
            "{0} to {1}".format(_fmt(result.low), _fmt(result.high))
            if result.low is not None else "not computed"
        )
        lines.append(
            "| {0} | {1} | {2} | {3} |".format(
                name, _fmt(result.value), interval, result.units
            )
        )
        shown.append(result)
        if result.note:
            notes.append("- {0}: {1}.".format(name, result.note))

    if notes:
        lines += ["", "Notes on the table above:", ""] + notes

    if len({result.units for result in shown}) > 1:
        lines += [
            "",
            "The n column is not the same on every row. A statistic that cannot "
            "use a unit drops it and says so in the notes; alpha keeps units the "
            "kappas discard, which is why its n is the largest.",
        ]

    if axis.is_ordinal:
        marked = [r for r in shown if r.statistic in NOMINAL_ONLY and r.value is not None]
        if marked and alpha.value is not None:
            worst = min(marked, key=lambda r: r.value)
            lines += [
                "",
                "`{0}` is ordered, so the row to read is the ordinal alpha. The "
                "nominal statistics beneath it are shown for comparison and are "
                "not a second opinion on the same question: they charge a full "
                "error for confusing Interval with Ratio, which is one step, and "
                "the same full error for confusing Interval with Nominal, which "
                "is three. That is what the gap between {1} and {2} is measuring. "
                "Quoting the lower figure would send a corpus back to be "
                "re-annotated for a disagreement that is mostly neighbours."
                .format(axis.name, _fmt(alpha.value), _fmt(worst.value)),
            ]

    if alpha.value is None:
        lines += ["", "Reading: not computable. {0}.".format(alpha.note or "no value")]
    elif alpha.low is not None and _band(alpha.low) != _band(alpha.high):
        lines += [
            "",
            "Reading: the point estimate sits in the {0} band, but the interval "
            "runs from {1} to {2}, which covers {3} through {4}. The band is not "
            "quoted on its own here, because on {5} units the data do not "
            "separate those bands (Landis and Koch, 1977)."
            .format(
                _band(alpha.value), _fmt(alpha.low), _fmt(alpha.high),
                _band(alpha.low), _band(alpha.high), alpha.units,
            ),
        ]
    else:
        lines += [
            "",
            "Reading: {0}.".format(agreement.interpret(alpha.value)),
        ]
    if percent.value is not None and distribution.get("chance_agreement") is not None:
        lines.append(
            "Raw agreement is {0} and agreement expected by chance alone is {1}, "
            "because {2} of all labels are `{3}`. The chance-corrected figure is "
            "the one to quote."
            .format(
                _fmt(percent.value, 2),
                _fmt(distribution["chance_agreement"], 2),
                "{0:.0%}".format(distribution["largest_share"]),
                next(iter(distribution["counts"])),
            )
        )

    pairs = disagreement.confusion_pairs(matrix, limit=5)
    if pairs:
        lines += ["", "### Where the disagreement sits", "",
                  "| labels confused | count | share of all disagreement |",
                  "| --- | --- | --- |"]
        for row in pairs:
            lines.append(
                "| {0} and {1} | {2} | {3:.0%} |".format(
                    row["labels"][0], row["labels"][1], row["count"], row["share"]
                )
            )
        top = pairs[0]
        if top["share"] >= 0.4:
            lines += [
                "",
                "One label pair accounts for {0:.0%} of the disagreement on this "
                "axis. That is usually a missing sentence in the guidance rather "
                "than a hard corpus, and is the first thing to fix before "
                "annotating again.".format(top["share"]),
            ]

    contested = disagreement.contested(matrix, axis, limit=8)
    if contested:
        lines += ["", "### Hardest units", "", "```"]
        lines += [str(row) for row in contested]
        lines.append("```")

    people = disagreement.per_annotator(matrix, axis)
    if len(people) > 1:
        lines += ["", "### By annotator", "",
                  "| annotator | units | mean distance to others | disagreed on |",
                  "| --- | --- | --- | --- |"]
        for row in people:
            lines.append(
                "| {0} | {1} | {2:.3f} | {3} |".format(
                    row["annotator"], row["units"], row["mean_distance"],
                    row["disagreed_on"],
                )
            )
        spread = people[0]["mean_distance"] - people[-1]["mean_distance"]
        if spread > 0.15:
            lines += [
                "",
                "`{0}` sits further from the others than `{1}` does. That is where "
                "to look, and it is not evidence that anybody is wrong: an "
                "annotator can be the only one reading the guidance correctly."
                .format(people[0]["annotator"], people[-1]["annotator"]),
            ]
    return "\n".join(lines)


def build(
    annotations,
    schema: Optional[Schema] = None,
    title: str = "Inter-annotator agreement",
    round_name: Optional[str] = None,
    resamples: int = 500,
) -> str:
    """The whole report, one section per axis."""
    schema = schema or annotations.schema
    coverage = annotations.coverage(round_name)
    lines = [
        "# {0}".format(title),
        "",
        "Schema `{0}` version {1}. {2} annotators, {3} units, {4} annotations.".format(
            schema.name, schema.version, coverage["annotators"], coverage["units"],
            len(annotations),
        ),
        "",
        "## Coverage",
        "",
        "| units | double annotated | annotators |",
        "| --- | --- | --- |",
        "| {0} | {1} | {2} |".format(
            coverage["units"], coverage["double_annotated"], coverage["annotators"]
        ),
    ]
    if coverage["double_annotated"] < 20:
        lines += [
            "",
            "Fewer than 20 units carry a second opinion. Every figure below has "
            "a confidence interval for that reason, and a point estimate from "
            "this many units should not be quoted on its own.",
        ]
    if schema.guidance:
        lines += ["", "## Guidance given to annotators", "", "> " + schema.guidance]

    for axis in schema.axes:
        matrix = annotations.matrix(axis.name, round_name)
        if not matrix:
            lines += ["", "## Axis: {0}".format(axis.name), "",
                      "No annotations on this axis."]
            continue
        lines += ["", axis_section(matrix, schema, axis.name, resamples=resamples)]

    lines += ["", "## Verdict", ""]
    verdicts = []
    for axis in schema.axes:
        matrix = annotations.matrix(axis.name, round_name)
        if not matrix:
            continue
        level = "ordinal" if axis.is_ordinal else "nominal"
        value = agreement.krippendorff_alpha(matrix, axis.labels, level).value
        verdicts.append((axis.name, value))
    weakest = [name for name, value in verdicts if value is not None and value < 0.667]
    if not verdicts:
        lines.append("Nothing to judge: no axis carries paired annotations.")
    elif weakest:
        lines.append(
            "Not ready. {0} below 0.667, which is the level Krippendorff calls the "
            "lowest conceivable for drawing tentative conclusions. Revise the "
            "guidance on the confused pairs above and annotate a fresh sample; "
            "do not adjudicate a corpus into looking reliable."
            .format(
                " and ".join("`{0}`".format(n) for n in weakest)
                + (" is" if len(weakest) == 1 else " are")
            )
        )
    else:
        lines.append(
            "Every axis is at or above 0.667. That supports building a gold "
            "standard from these annotations. It does not license training on "
            "the unadjudicated labels."
        )
    return "\n".join(lines)
