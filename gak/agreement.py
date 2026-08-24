"""Inter-annotator agreement, chance corrected, with intervals.

Standard library only, deliberately. The arithmetic here decides whether a
labelled corpus is fit to train on, so it should be readable and checkable by
whoever is deciding, without a numerical stack in the way.

Four statistics, and the reason each exists:

  percent_agreement   Reported because people ask for it, and reported beside a
                      chance-corrected figure because on its own it is
                      misleading. Geodata attribute labels are heavily skewed:
                      most fields are nominal, so two annotators who both guess
                      Nominal every time agree about 70 percent of the time
                      while sharing no judgement at all.
  cohen_kappa         Two annotators, both labelling every unit.
  fleiss_kappa        Any number of annotators, and it does not require the
                      same annotators on every unit, which is what happens as
                      soon as annotation is shared out.
  krippendorff_alpha  The one to report. Handles any number of annotators,
                      missing values, and ordered categories, which the quality
                      axis needs.

The ordinal case is the reason this module is not a thin wrapper round a
library call. On the quality axis, confusing Interval with Ratio is a smaller
error than confusing Interval with Nominal, and a nominal statistic scores both
as one error. Krippendorff's ordinal difference function weights disagreement
by the marginal frequencies of the categories lying between the two labels, so
it is computed from the coincidence matrix rather than from a fixed table.

Bootstrap intervals are here because a kappa of 0.72 over 18 units is not
evidence of anything, and reporting a point estimate without a spread invites
exactly that mistake. MINIMUM_FOR is the same argument taken one step further:
below a floor there is no point estimate worth printing either.
"""

import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MISSING = None

# Paired units each coefficient needs before it will report a number. Below
# this a coefficient is decided by one or two disagreements: a single unit with
# two different labels gives alpha exactly 0.0000, which is arithmetically
# right and says nothing about a corpus. The floor is a floor and not a power
# calculation, chosen so that no reported figure rests on fewer disagreements
# than the bootstrap needs units to put an interval round it.
#
# geodata-server-bench refuses a percentile its sample cannot support and names
# the shortfall in the same way. The two packages should not disagree about
# whether a number too small to mean anything gets printed.
MINIMUM_FOR = {
    "Krippendorff's alpha": 5,
    "Cohen's kappa": 5,
    "Fleiss' kappa": 5,
}


def _shortfall(statistic: str, available: int) -> str:
    """The note a coefficient carries when its sample is too small."""
    return "{0} needs {1} paired units, this sample has {2}".format(
        statistic, MINIMUM_FOR[statistic], available
    )


@dataclass(frozen=True)
class AgreementResult:
    """One statistic, with the sample it was computed over."""

    statistic: str
    value: Optional[float]
    units: int
    annotators: int
    note: str = ""
    low: Optional[float] = None
    high: Optional[float] = None

    def __str__(self) -> str:
        if self.value is None:
            return "{0:<22} not computable: {1}".format(self.statistic, self.note)
        interval = ""
        if self.low is not None and self.high is not None:
            interval = "  [{0:.3f}, {1:.3f}]".format(self.low, self.high)
        return "{0:<22}{1:>7.3f}{2}   n={3} units, {4} annotators".format(
            self.statistic, self.value, interval, self.units, self.annotators
        )


def _units_with_at_least(matrix: Dict[str, Dict[str, str]], minimum: int) -> dict:
    """Units carrying at least `minimum` non-missing labels.

    Units labelled once cannot contribute to agreement and are excluded rather
    than counted as agreement, which is the more common and more flattering
    error.
    """
    kept = {}
    for unit, by_annotator in matrix.items():
        present = {a: v for a, v in by_annotator.items() if v is not MISSING}
        if len(present) >= minimum:
            kept[unit] = present
    return kept


def percent_agreement(matrix: Dict[str, Dict[str, str]]) -> AgreementResult:
    """Proportion of annotator pairs, over all units, that match exactly."""
    units = _units_with_at_least(matrix, 2)
    annotators = {a for by in matrix.values() for a in by}
    if not units:
        return AgreementResult(
            "percent agreement", None, 0, len(annotators),
            "no unit carries two or more labels",
        )
    agreeing = total = 0
    for present in units.values():
        values = list(present.values())
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                total += 1
                if values[i] == values[j]:
                    agreeing += 1
    return AgreementResult(
        "percent agreement", agreeing / float(total), len(units), len(annotators),
        "not chance corrected; read beside alpha",
    )


def cohen_kappa(matrix: Dict[str, Dict[str, str]]) -> AgreementResult:
    """Chance-corrected agreement between exactly two annotators."""
    annotators = sorted({a for by in matrix.values() for a in by})
    if len(annotators) != 2:
        return AgreementResult(
            "Cohen's kappa", None, 0, len(annotators),
            "defined for exactly two annotators, found {0}".format(len(annotators)),
        )
    first, second = annotators
    pairs = [
        (by[first], by[second])
        for by in matrix.values()
        if by.get(first) is not MISSING and by.get(second) is not MISSING
    ]
    if not pairs:
        return AgreementResult(
            "Cohen's kappa", None, 0, 2, "no unit labelled by both annotators",
        )
    if len(pairs) < MINIMUM_FOR["Cohen's kappa"]:
        return AgreementResult(
            "Cohen's kappa", None, len(pairs), 2,
            _shortfall("Cohen's kappa", len(pairs)),
        )
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / float(n)
    first_counts = Counter(a for a, _ in pairs)
    second_counts = Counter(b for _, b in pairs)
    expected = sum(
        (first_counts[label] / float(n)) * (second_counts[label] / float(n))
        for label in set(first_counts) | set(second_counts)
    )
    if expected >= 1.0:
        return AgreementResult(
            "Cohen's kappa", None, n, 2,
            "both annotators used a single label; kappa is undefined",
        )
    return AgreementResult(
        "Cohen's kappa", (observed - expected) / (1.0 - expected), n, 2,
    )


def fleiss_kappa(matrix: Dict[str, Dict[str, str]]) -> AgreementResult:
    """Chance-corrected agreement for any number of annotators.

    The textbook form assumes a fixed number of ratings per unit. Units with a
    different count are excluded here rather than silently padded, and the note
    says how many were dropped, because padding changes the statistic and
    hiding it is how a reported kappa stops meaning anything.
    """
    units = _units_with_at_least(matrix, 2)
    annotators = {a for by in matrix.values() for a in by}
    if not units:
        return AgreementResult(
            "Fleiss' kappa", None, 0, len(annotators),
            "no unit carries two or more labels",
        )
    counts = Counter(len(present) for present in units.values())
    ratings_per_unit = counts.most_common(1)[0][0]
    usable = {u: p for u, p in units.items() if len(p) == ratings_per_unit}
    dropped = len(units) - len(usable)
    if ratings_per_unit < 2 or not usable:
        return AgreementResult(
            "Fleiss' kappa", None, len(units), len(annotators),
            "needs at least two ratings on a common number of units",
        )
    if len(usable) < MINIMUM_FOR["Fleiss' kappa"]:
        return AgreementResult(
            "Fleiss' kappa", None, len(usable), len(annotators),
            _shortfall("Fleiss' kappa", len(usable)),
        )

    labels = sorted({v for present in usable.values() for v in present.values()})
    n = ratings_per_unit
    N = len(usable)
    label_totals = Counter()
    agreement_per_unit = []
    for present in usable.values():
        row = Counter(present.values())
        label_totals.update(row)
        agreement_per_unit.append(
            (sum(count * count for count in row.values()) - n) / float(n * (n - 1))
        )
    p_bar = sum(agreement_per_unit) / float(N)
    proportions = [label_totals[label] / float(N * n) for label in labels]
    p_expected = sum(p * p for p in proportions)
    if p_expected >= 1.0:
        return AgreementResult(
            "Fleiss' kappa", None, N, len(annotators),
            "one label used throughout; kappa is undefined",
        )
    note = "" if not dropped else "{0} {1} dropped for uneven rating counts".format(
        dropped, "unit" if dropped == 1 else "units"
    )
    return AgreementResult(
        "Fleiss' kappa", (p_bar - p_expected) / (1.0 - p_expected), N,
        len(annotators), note,
    )


def _coincidence(units: dict, labels: Sequence[str]) -> Dict[Tuple[str, str], float]:
    """Krippendorff's coincidence matrix.

    Each unit contributes every ordered pair of its labels, divided by one less
    than the number of labels on that unit. That weighting is what lets units
    with different numbers of annotators sit in the same matrix, and it is the
    reason alpha tolerates missing data where the kappas do not.
    """
    coincidence = {(c, k): 0.0 for c in labels for k in labels}
    for present in units.values():
        values = list(present.values())
        m = len(values)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                coincidence[(values[i], values[j])] += 1.0 / (m - 1)
    return coincidence


def _delta_nominal(first: str, second: str, marginals, order) -> float:
    return 0.0 if first == second else 1.0


def _delta_ordinal(first: str, second: str, marginals: dict, order: dict) -> float:
    """Krippendorff's ordinal difference, squared.

    The distance between two ranks is the mass of the categories lying between
    them, with the two endpoints counted half each. It is data dependent by
    construction: a gap that skips a heavily used category is a larger
    disagreement than one that skips an unused category.
    """
    if first == second:
        return 0.0
    low, high = sorted((order[first], order[second]))
    by_rank = {rank: label for label, rank in order.items()}
    total = 0.0
    for rank in range(low, high + 1):
        total += marginals.get(by_rank[rank], 0.0)
    total -= (marginals.get(by_rank[low], 0.0) + marginals.get(by_rank[high], 0.0)) / 2.0
    return total * total


def krippendorff_alpha(
    matrix: Dict[str, Dict[str, str]],
    labels: Optional[Sequence[str]] = None,
    level: str = "nominal",
) -> AgreementResult:
    """Alpha for nominal or ordinal data, tolerating missing values.

    labels must be given in order for the ordinal case; without an order there
    is nothing to be ordinal about, and passing an unordered set silently
    reduces to an arbitrary one.
    """
    if level not in ("nominal", "ordinal"):
        raise ValueError("level must be nominal or ordinal, got {0!r}".format(level))
    units = _units_with_at_least(matrix, 2)
    annotators = {a for by in matrix.values() for a in by}
    if not units:
        return AgreementResult(
            "Krippendorff's alpha", None, 0, len(annotators),
            "no unit carries two or more labels",
        )
    observed_labels = sorted({v for present in units.values() for v in present.values()})
    if labels is None:
        if level == "ordinal":
            raise ValueError("ordinal alpha needs labels in their intended order")
        labels = observed_labels
    unseen = set(observed_labels) - set(labels)
    if unseen:
        raise ValueError(
            "labels seen in the data but absent from the declared order: {0}"
            .format(", ".join(sorted(unseen)))
        )
    if len(units) < MINIMUM_FOR["Krippendorff's alpha"]:
        return AgreementResult(
            "Krippendorff's alpha", None, len(units), len(annotators),
            _shortfall("Krippendorff's alpha", len(units)),
        )

    coincidence = _coincidence(units, labels)
    marginals = {
        label: sum(coincidence[(label, other)] for other in labels) for label in labels
    }
    n = sum(marginals.values())
    if n <= 1:
        return AgreementResult(
            "Krippendorff's alpha", None, len(units), len(annotators),
            "not enough paired labels",
        )
    order = {label: index for index, label in enumerate(labels)}
    delta = _delta_ordinal if level == "ordinal" else _delta_nominal

    observed = sum(
        coincidence[(c, k)] * delta(c, k, marginals, order)
        for c in labels
        for k in labels
    )
    expected = sum(
        marginals[c] * marginals[k] * delta(c, k, marginals, order)
        for c in labels
        for k in labels
    ) / (n - 1.0)
    if expected == 0:
        # 0/0, not 1.0. Everybody used one label, so there is no expected
        # disagreement for the observed disagreement to be corrected against,
        # and the data cannot tell a careful coder from one pressing the same
        # key every time. Returning 1.0 here reported the second as the first.
        # cohen_kappa and fleiss_kappa already refuse this case, and the
        # reference krippendorff package raises on it.
        return AgreementResult(
            "Krippendorff's alpha", None, len(units), len(annotators),
            "one label used throughout; alpha is 0/0 and undefined",
        )
    return AgreementResult(
        "Krippendorff's alpha ({0})".format(level),
        1.0 - observed / expected,
        len(units),
        len(annotators),
    )


def bootstrap_interval(
    matrix: Dict[str, Dict[str, str]],
    statistic,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 20260824,
) -> Tuple[Optional[float], Optional[float]]:
    """A percentile interval, resampling units rather than individual labels.

    Units are the independent thing here. Resampling labels would break the
    within-unit structure that agreement is measured over and produce an
    interval that is far too narrow, which is the usual way this is got wrong.
    """
    keys = list(matrix)
    if len(keys) < 3:
        return None, None
    generator = random.Random(seed)
    values = []
    for _ in range(resamples):
        drawn = [keys[generator.randrange(len(keys))] for _ in keys]
        sample = {}
        for position, key in enumerate(drawn):
            sample["{0}#{1}".format(key, position)] = dict(matrix[key])
        result = statistic(sample)
        if result.value is not None:
            values.append(result.value)
    if len(values) < resamples // 10:
        return None, None
    values.sort()
    tail = (1.0 - confidence) / 2.0
    low = values[int(tail * (len(values) - 1))]
    high = values[int((1.0 - tail) * (len(values) - 1))]
    return low, high


def with_interval(
    matrix: Dict[str, Dict[str, str]],
    statistic,
    resamples: int = 1000,
) -> AgreementResult:
    """A statistic and its bootstrap interval, as one result."""
    point = statistic(matrix)
    if point.value is None:
        return point
    low, high = bootstrap_interval(matrix, statistic, resamples=resamples)
    return AgreementResult(
        point.statistic, point.value, point.units, point.annotators,
        point.note, low, high,
    )


def interpret(value: Optional[float]) -> str:
    """Landis and Koch's bands, named as the convention they are.

    Quoted because reviewers expect them and because a bare number invites
    everyone to supply their own threshold silently. They are a convention from
    1977 for medical kappa, not a law, and a band should never be reported
    without the interval beside it.
    """
    if value is None:
        return "not computable"
    if value < 0.0:
        return "worse than chance"
    if value < 0.20:
        return "slight (Landis and Koch)"
    if value < 0.40:
        return "fair (Landis and Koch)"
    if value < 0.60:
        return "moderate (Landis and Koch)"
    if value < 0.80:
        return "substantial (Landis and Koch)"
    return "almost perfect (Landis and Koch)"
