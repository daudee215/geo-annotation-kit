"""Annotations, and the file they live in.

One annotation is one annotator's labels for one unit, with the time it was
made and any note the annotator left. Storage is JSON Lines: append only, one
record per line, readable with any tool, and diffable in git, which matters
because an annotation round is a thing you want to be able to review as a diff.

Nothing here overwrites. A second opinion from the same annotator on the same
unit is a new record, and `AnnotationSet.latest` is what collapses the history
into a current view. Keeping the history is what makes it possible to ask
whether an annotator changed their mind after the guidance was revised, which
is a real question during a calibration round and unanswerable if you have been
overwriting.
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from .schema import Schema


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class Annotation:
    """One annotator's labels for one unit."""

    unit: str
    annotator: str
    labels: Dict[str, str]
    at: str = ""
    note: str = ""
    round_name: str = ""

    def as_dict(self) -> dict:
        return {
            "unit": self.unit,
            "annotator": self.annotator,
            "labels": dict(self.labels),
            "at": self.at or _now(),
            "note": self.note,
            "round": self.round_name,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Annotation":
        return cls(
            unit=payload["unit"],
            annotator=payload["annotator"],
            labels=dict(payload.get("labels", {})),
            at=payload.get("at", ""),
            note=payload.get("note", ""),
            round_name=payload.get("round", ""),
        )


class AnnotationSet:
    """Every annotation made, in the order it was made."""

    def __init__(self, schema: Schema, records: Optional[Sequence[Annotation]] = None):
        self.schema = schema
        self._records: List[Annotation] = list(records or ())

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[Annotation]:
        return iter(self._records)

    def add(
        self,
        unit: str,
        annotator: str,
        labels: Dict[str, str],
        note: str = "",
        round_name: str = "",
        partial: bool = True,
    ) -> Annotation:
        """Record one annotation.

        partial defaults to True because an annotator who cannot decide between
        Interval and Ratio should be able to leave the axis empty. Forcing a
        choice manufactures agreement or disagreement that was never there, and
        the alpha computation handles a missing value properly.
        """
        self.schema.validate(labels, partial=partial)
        record = Annotation(
            unit=unit,
            annotator=annotator,
            labels=dict(labels),
            at=_now(),
            note=note,
            round_name=round_name,
        )
        self._records.append(record)
        return record

    @property
    def annotators(self) -> tuple:
        return tuple(sorted({r.annotator for r in self._records}))

    @property
    def units(self) -> tuple:
        return tuple(sorted({r.unit for r in self._records}))

    def latest(self, round_name: Optional[str] = None) -> Dict[str, Dict[str, Annotation]]:
        """The current view: the last annotation per unit per annotator."""
        current: Dict[str, Dict[str, Annotation]] = {}
        for record in self._records:
            if round_name is not None and record.round_name != round_name:
                continue
            current.setdefault(record.unit, {})[record.annotator] = record
        return current

    def matrix(self, axis: str, round_name: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        """unit -> annotator -> label, for one axis.

        This is the shape every function in agreement.py takes. An annotator
        who left the axis blank is absent from the inner dict rather than
        present with None, so a missing value cannot be mistaken for a label.
        """
        self.schema.axis(axis)
        out: Dict[str, Dict[str, str]] = {}
        for unit, by_annotator in self.latest(round_name).items():
            row = {}
            for annotator, record in by_annotator.items():
                value = record.labels.get(axis)
                if value is not None:
                    row[annotator] = value
            if row:
                out[unit] = row
        return out

    def coverage(self, round_name: Optional[str] = None) -> dict:
        """How much of the corpus has how many opinions on it."""
        current = self.latest(round_name)
        counts: Dict[int, int] = {}
        for by_annotator in current.values():
            counts[len(by_annotator)] = counts.get(len(by_annotator), 0) + 1
        return {
            "units": len(current),
            "annotators": len(self.annotators),
            "by_annotator_count": dict(sorted(counts.items())),
            "double_annotated": sum(n for k, n in counts.items() if k >= 2),
        }

    def write(self, path: str) -> str:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"schema": self.schema.as_dict()}, ensure_ascii=False) + "\n"
            )
            for record in self._records:
                handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
        return path

    @classmethod
    def read(cls, path: str) -> "AnnotationSet":
        with open(path, encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        if not lines:
            raise ValueError("{0} is empty".format(path))
        header = json.loads(lines[0])
        if "schema" not in header:
            raise ValueError(
                "{0} has no schema header. The first line must carry the schema "
                "so a file can be read without knowing which task produced it."
                .format(path)
            )
        schema = Schema.from_dict(header["schema"])
        records = [Annotation.from_dict(json.loads(line)) for line in lines[1:]]
        return cls(schema, records)

    def append_to(self, path: str) -> str:
        """Append only the records not already in the file on disk.

        Used when several annotators work separately and their files are
        merged. Identity is the whole record, so re-running a merge is safe.
        """
        existing = []
        if os.path.exists(path):
            existing = list(AnnotationSet.read(path))
        known = {json.dumps(r.as_dict(), sort_keys=True) for r in existing}
        merged = list(existing)
        for record in self._records:
            key = json.dumps(record.as_dict(), sort_keys=True)
            if key not in known:
                merged.append(record)
                known.add(key)
        AnnotationSet(self.schema, merged).write(path)
        return path
