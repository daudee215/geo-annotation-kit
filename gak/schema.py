"""What may be annotated, and how far apart two labels are.

The annotation task this package was built for is assigning core concept data
types to the attributes of geodata layers, so that a workflow synthesiser has
typed sources to reason over. That task has a property most annotation tasks do
not: one of its axes is ordered.

Core concept is nominal. Field, Object, Network and Event are four different
things and confusing any pair is one error.

Quality is ordinal, and this is the whole reason the package exists in the form
it does. Nominal, Ordinal, Interval, Ratio is Stevens' hierarchy, and two
annotators who disagree between Interval and Ratio have disagreed less than two
who disagree between Interval and Nominal. Scoring that axis with a nominal
statistic throws the ordering away and reports both as one error, which
understates agreement on exactly the task where the ordering is the point.

Support is nominal. Point, region and lattice are alternatives rather than a
scale, and the ranking model in typed-workflow-layer treats granularity
separately for the same reason.

An Axis therefore carries its own difference function rather than the package
assuming one. Adding an axis means declaring what disagreement means on it.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple


def nominal_difference(labels: Sequence[str]) -> Callable[[str, str], float]:
    """Every distinct pair differs by one. The default for unordered axes."""

    def difference(first: str, second: str) -> float:
        return 0.0 if first == second else 1.0

    return difference


def ordinal_difference(labels: Sequence[str]) -> Callable[[str, str], float]:
    """Distance along a declared order, normalised to the range 0 to 1.

    Krippendorff's ordinal difference weights by the marginal frequencies of
    the intervening categories, which makes the metric depend on the data. That
    is correct for his coincidence formulation and it is computed in
    agreement.py where the marginals are known. This function is the simpler
    rank distance, used for reporting and for the confusion display, where a
    data-dependent metric would make two reports incomparable.
    """
    order = {label: index for index, label in enumerate(labels)}
    span = max(1, len(labels) - 1)

    def difference(first: str, second: str) -> float:
        if first not in order or second not in order:
            return 1.0
        return abs(order[first] - order[second]) / float(span)

    return difference


@dataclass(frozen=True)
class Axis:
    """One dimension an annotator labels, and what disagreement means on it."""

    name: str
    labels: Tuple[str, ...]
    kind: str = "nominal"
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("nominal", "ordinal"):
            raise ValueError(
                "axis {0!r}: kind must be nominal or ordinal, got {1!r}"
                .format(self.name, self.kind)
            )
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("axis {0!r}: duplicate labels".format(self.name))
        if not self.labels:
            raise ValueError("axis {0!r}: no labels".format(self.name))

    @property
    def is_ordinal(self) -> bool:
        return self.kind == "ordinal"

    def difference(self) -> Callable[[str, str], float]:
        if self.is_ordinal:
            return ordinal_difference(self.labels)
        return nominal_difference(self.labels)

    def validate(self, label: str) -> None:
        if label not in self.labels:
            raise ValueError(
                "axis {0!r}: {1!r} is not one of {2}"
                .format(self.name, label, ", ".join(self.labels))
            )


@dataclass(frozen=True)
class Schema:
    """The axes of one annotation task, in the order they are presented."""

    name: str
    axes: Tuple[Axis, ...]
    version: str = "1"
    guidance: str = ""

    def __post_init__(self) -> None:
        names = [axis.name for axis in self.axes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate axis names in schema {0!r}".format(self.name))

    def axis(self, name: str) -> Axis:
        for candidate in self.axes:
            if candidate.name == name:
                return candidate
        raise KeyError(
            "schema {0!r} has no axis {1!r}. Axes: {2}"
            .format(self.name, name, ", ".join(a.name for a in self.axes))
        )

    @property
    def axis_names(self) -> Tuple[str, ...]:
        return tuple(axis.name for axis in self.axes)

    def validate(self, labels: Dict[str, str], partial: bool = False) -> None:
        """Reject a label set that does not fit the schema.

        partial allows an annotator to leave an axis blank, which is a real
        state: an annotator who cannot tell whether a field is interval or
        ratio should be able to say so rather than guess, and agreement.py
        handles missing values rather than dropping the unit.
        """
        unknown = set(labels) - set(self.axis_names)
        if unknown:
            raise ValueError(
                "labels for axes not in this schema: {0}"
                .format(", ".join(sorted(unknown)))
            )
        if not partial:
            missing = set(self.axis_names) - set(labels)
            if missing:
                raise ValueError(
                    "missing labels for: {0}".format(", ".join(sorted(missing)))
                )
        for name, value in labels.items():
            self.axis(name).validate(value)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "guidance": self.guidance,
            "axes": [
                {
                    "name": axis.name,
                    "kind": axis.kind,
                    "labels": list(axis.labels),
                    "description": axis.description,
                }
                for axis in self.axes
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Schema":
        return cls(
            name=payload["name"],
            version=str(payload.get("version", "1")),
            guidance=payload.get("guidance", ""),
            axes=tuple(
                Axis(
                    name=entry["name"],
                    labels=tuple(entry["labels"]),
                    kind=entry.get("kind", "nominal"),
                    description=entry.get("description", ""),
                )
                for entry in payload["axes"]
            ),
        )


# The schema this package was built for. It is the CCD type system of
# typed-workflow-layer, expressed as an annotation task, so that a corpus
# annotated here produces typed sources that package can consume directly.
CCD_SCHEMA = Schema(
    name="core-concept-data-types",
    version="1",
    guidance=(
        "Label the attribute, not the layer. A layer of measurement stations "
        "is an Object layer, but the temperature attribute on it is a Field "
        "sampled at points. When the two disagree, the attribute wins, because "
        "the type is what a transformation will consume."
    ),
    axes=(
        Axis(
            name="concept",
            kind="nominal",
            labels=("Field", "Object", "Network", "Event"),
            description=(
                "Field: a value defined everywhere in a region. Object: a "
                "discrete thing with properties. Network: connected objects "
                "where connectivity carries meaning. Event: something with a "
                "time extent."
            ),
        ),
        Axis(
            name="quality",
            kind="ordinal",
            labels=("Nominal", "Ordinal", "Interval", "Ratio"),
            description=(
                "Stevens' scales, in order. Ratio has a true zero and licences "
                "multiplication. Interval does not: decibels and degrees "
                "Celsius are interval, and treating either as ratio licences "
                "arithmetic that means nothing."
            ),
        ),
        Axis(
            name="support",
            kind="nominal",
            labels=("Point", "Region", "Lattice"),
            description=(
                "The geometry the value is defined over, not the geometry it "
                "is stored as. A raster cell is Lattice. A district total is "
                "Region. A station reading is Point."
            ),
        ),
    ),
)
