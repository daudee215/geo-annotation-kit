"""Where the annotators part company, and what it is costing.

A single alpha tells you a corpus is not ready. It does not tell you what to
fix, and fixing is the point: a calibration round exists to find the places the
guidance is ambiguous, revise it, and annotate again.

Everything here answers "which units, which labels, which annotators", in that
order of usefulness. The confusion pairs are the most useful output, because a
label pair that accounts for most of the disagreement is almost always one
sentence missing from the guidance rather than a difficult corpus.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .schema import Axis


@dataclass(frozen=True)
class ContestedUnit:
    """One unit the annotators did not agree on."""

    unit: str
    labels: Dict[str, str]
    distinct: int
    severity: float

    def __str__(self) -> str:
        opinions = ", ".join(
            "{0}={1}".format(a, v) for a, v in sorted(self.labels.items())
        )
        return "{0:<34}{1:>5.2f}  {2}".format(self.unit, self.severity, opinions)


def contested(
    matrix: Dict[str, Dict[str, str]],
    axis: Optional[Axis] = None,
    limit: Optional[int] = None,
) -> tuple:
    """Units carrying more than one opinion, worst first.

    Severity is the mean pairwise distance between the opinions, so on an
    ordinal axis a unit split between Interval and Ratio sorts below one split
    between Interval and Nominal. On a nominal axis every disagreement has
    distance one and severity reduces to the proportion of disagreeing pairs,
    which is the right behaviour rather than a special case.
    """
    difference = axis.difference() if axis is not None else (
        lambda a, b: 0.0 if a == b else 1.0
    )
    rows: List[ContestedUnit] = []
    for unit, by_annotator in matrix.items():
        values = list(by_annotator.values())
        if len(values) < 2 or len(set(values)) == 1:
            continue
        total = pairs = 0.0
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                total += difference(values[i], values[j])
                pairs += 1
        rows.append(
            ContestedUnit(
                unit=unit,
                labels=dict(by_annotator),
                distinct=len(set(values)),
                severity=round(total / pairs, 4) if pairs else 0.0,
            )
        )
    rows.sort(key=lambda row: (-row.severity, -row.distinct, row.unit))
    return tuple(rows[:limit] if limit else rows)


def confusion_pairs(
    matrix: Dict[str, Dict[str, str]],
    limit: Optional[int] = None,
) -> tuple:
    """Which label pairs are being confused, most frequent first.

    Unordered pairs, because "A said Field and B said Object" and the reverse
    are the same ambiguity in the guidance. Direction matters when comparing an
    annotator against a gold standard, and that is a different question, asked
    in per_annotator.
    """
    counts: Counter = Counter()
    for by_annotator in matrix.values():
        values = list(by_annotator.values())
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                if values[i] != values[j]:
                    counts[tuple(sorted((values[i], values[j])))] += 1
    rows = [
        {"labels": pair, "count": count}
        for pair, count in counts.most_common(limit)
    ]
    total = sum(counts.values())
    for row in rows:
        row["share"] = round(row["count"] / float(total), 4) if total else 0.0
    return tuple(rows)


def confusion_matrix(
    matrix: Dict[str, Dict[str, str]],
    first: str,
    second: str,
    labels: Sequence[str],
) -> dict:
    """A square table for two named annotators, rows first, columns second."""
    table = {a: {b: 0 for b in labels} for a in labels}
    counted = 0
    for by_annotator in matrix.values():
        a, b = by_annotator.get(first), by_annotator.get(second)
        if a is None or b is None:
            continue
        if a in table and b in table[a]:
            table[a][b] += 1
            counted += 1
    return {"rows": first, "columns": second, "n": counted, "table": table}


def render_confusion(result: dict) -> str:
    labels = list(result["table"])
    width = max([len(l) for l in labels] + [8])
    header = " " * (width + 2) + "".join("{0:>{1}}".format(l, width) for l in labels)
    lines = [
        "rows: {0}   columns: {1}   n = {2}".format(
            result["rows"], result["columns"], result["n"]
        ),
        header,
    ]
    for row in labels:
        cells = "".join(
            "{0:>{1}}".format(result["table"][row][col], width) for col in labels
        )
        lines.append("{0:<{1}}  {2}".format(row, width, cells))
    return "\n".join(lines)


def per_annotator(
    matrix: Dict[str, Dict[str, str]],
    axis: Optional[Axis] = None,
) -> tuple:
    """How far each annotator sits from the others, and how often.

    An annotator whose distance is much higher than the rest is either applying
    a different reading of the guidance or is the only one applying it. Which of
    those it is cannot be decided from this table, and the table is not evidence
    that anyone is wrong; it says where to look.
    """
    difference = axis.difference() if axis is not None else (
        lambda a, b: 0.0 if a == b else 1.0
    )
    totals: Dict[str, List[float]] = {}
    labels_used: Dict[str, Counter] = {}
    for by_annotator in matrix.values():
        people = list(by_annotator)
        for person in people:
            labels_used.setdefault(person, Counter())[by_annotator[person]] += 1
        for i in range(len(people)):
            for j in range(len(people)):
                if i == j:
                    continue
                gap = difference(by_annotator[people[i]], by_annotator[people[j]])
                totals.setdefault(people[i], []).append(gap)
    rows = []
    for person, gaps in sorted(totals.items()):
        used = labels_used.get(person, Counter())
        rows.append(
            {
                "annotator": person,
                "units": len(
                    [1 for by in matrix.values() if person in by]
                ),
                "mean_distance": round(sum(gaps) / len(gaps), 4) if gaps else 0.0,
                "disagreed_on": sum(1 for g in gaps if g > 0),
                "label_use": dict(used.most_common()),
            }
        )
    rows.sort(key=lambda row: -row["mean_distance"])
    return tuple(rows)


def label_distribution(matrix: Dict[str, Dict[str, str]]) -> dict:
    """How often each label is used, and how skewed the task is.

    The skew figure is why percent agreement is reported with a warning. When
    one label takes 70 percent of the mass, two annotators who share no
    judgement at all still agree about half the time.
    """
    counts: Counter = Counter()
    for by_annotator in matrix.values():
        counts.update(by_annotator.values())
    total = sum(counts.values())
    if not total:
        return {"total": 0, "counts": {}, "largest_share": 0.0, "chance_agreement": 0.0}
    shares = {label: count / float(total) for label, count in counts.items()}
    return {
        "total": total,
        "counts": dict(counts.most_common()),
        "shares": {k: round(v, 4) for k, v in sorted(shares.items(), key=lambda i: -i[1])},
        "largest_share": round(max(shares.values()), 4),
        "chance_agreement": round(sum(s * s for s in shares.values()), 4),
    }
