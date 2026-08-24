"""geo-annotation-kit: semantic annotation of geodata, with the agreement measured.

Labelling geodata attributes with semantic types is the step that decides
whether everything downstream is worth anything, and it is the step that is
usually done by one person and never measured. This package treats the labels
as data: several annotators, agreement computed with a statistic appropriate to
the axis, disagreements surfaced by unit and by label pair, and a gold standard
built by explicit decisions that record who made them and why.

The quality axis is ordinal, so it is scored with Krippendorff's ordinal alpha
rather than a nominal kappa. Confusing Interval with Ratio is a smaller error
than confusing Interval with Nominal, and a nominal statistic scores both as
one error.

Written by M. Daud Tasleem in August 2026. The schema it ships with is the type system of
typed-workflow-layer, so a corpus annotated here produces the typed sources
that package consumes.
"""

from .schema import CCD_SCHEMA, Axis, Schema
from .store import Annotation, AnnotationSet
from .corpus import Corpus, Unit, from_csv, from_geojson, load
from . import adjudicate, agreement, disagreement, report

__version__ = "0.1.0"

__all__ = [
    "CCD_SCHEMA",
    "Annotation",
    "AnnotationSet",
    "Axis",
    "Corpus",
    "Schema",
    "Unit",
    "adjudicate",
    "agreement",
    "disagreement",
    "from_csv",
    "from_geojson",
    "load",
    "report",
]
