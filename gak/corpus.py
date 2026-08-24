"""The things to be annotated, read out of real geodata.

A unit here is one attribute of one layer, identified as "layer.field", because
that is the granularity a workflow synthesiser consumes: it needs to know that
the noise layer's level_db field is an interval-scaled field over regions, not
that the layer as a whole is "about noise".

Loading is layered on purpose.

  GeoJSON and CSV are read with the standard library, so the package installs
  and its tests run with nothing else present. That is not a convenience, it is
  what lets the agreement mathematics in agreement.py be checked by a reviewer
  who has not been asked to install a geospatial stack first.

  GeoPackage, Shapefile, FlatGeobuf and anything else GDAL reads go through
  geopandas, imported inside the function rather than at module scope. An
  installation without geopandas loses those formats and keeps everything else,
  and the error names the missing package instead of surfacing an ImportError
  from three frames down.

Each unit carries evidence: the dtype the file declares, a few example values,
the share of nulls, and the geometry type of the layer. Annotators need that.
Asking somebody to decide whether a field is interval or ratio from its name
alone is how a corpus ends up with a poor alpha and a guidance document nobody
can fix.
"""

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

GEOMETRY_KEYS = ("geometry", "geom", "the_geom", "shape")


@dataclass(frozen=True)
class Unit:
    """One attribute of one layer, with the evidence an annotator needs."""

    layer: str
    field_name: str
    dtype: str = ""
    examples: Tuple[str, ...] = ()
    null_share: float = 0.0
    distinct: int = 0
    total: int = 0
    geometry_type: str = ""
    source: str = ""

    @property
    def key(self) -> str:
        return "{0}.{1}".format(self.layer, self.field_name)

    def describe(self) -> str:
        lines = [
            "{0}".format(self.key),
            "  declared type   {0}".format(self.dtype or "unknown"),
            "  layer geometry  {0}".format(self.geometry_type or "none"),
            "  rows            {0}, {1} distinct, {2:.1%} null".format(
                self.total, self.distinct, self.null_share
            ),
        ]
        if self.examples:
            lines.append("  examples        {0}".format(", ".join(self.examples)))
        if self.source:
            lines.append("  source          {0}".format(self.source))
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "layer": self.layer,
            "field": self.field_name,
            "dtype": self.dtype,
            "examples": list(self.examples),
            "null_share": self.null_share,
            "distinct": self.distinct,
            "total": self.total,
            "geometry_type": self.geometry_type,
            "source": self.source,
        }


def _is_missing(value) -> bool:
    """True for every way a missing value arrives here.

    None and the empty string come from the standard library readers. NaN comes
    from pandas, and it needs its own test: `float("nan") not in (None, "")` is
    True, so a membership check counts every missing number as present. That bug
    was in this function until a GeoPackage with a null income column reported
    zero percent null, which the CSV and GeoJSON paths could never have shown
    because neither produces NaN.

    pandas.NaT is caught by the same identity, since NaT != NaT as well.
    """
    if value is None or value == "":
        return True
    return value != value


def _profile(values: Sequence, examples: int = 4) -> dict:
    present = [v for v in values if not _is_missing(v)]
    distinct = []
    for value in present:
        text = str(value)
        if text not in distinct:
            distinct.append(text)
        if len(distinct) > 512:
            break
    return {
        "total": len(values),
        "distinct": len(set(str(v) for v in present)),
        "null_share": round(1.0 - len(present) / float(len(values)), 4) if values else 0.0,
        "examples": tuple(distinct[:examples]),
    }


def _infer_dtype(values: Sequence) -> str:
    """A declared type for a format that does not carry one.

    Deliberately coarse. This is evidence for an annotator, not a decision: a
    column of integers can be a count, a code or a year, and those are three
    different core concept data types. Guessing harder here would put a wrong
    answer in front of the annotator and bias the labels, which is the failure
    this whole package is built to detect.
    """
    present = [str(v) for v in values if not _is_missing(v)]
    if not present:
        return "empty"
    integers = floats = 0
    for value in present:
        try:
            int(value)
            integers += 1
            continue
        except ValueError:
            pass
        try:
            float(value)
            floats += 1
        except ValueError:
            return "string"
    if integers == len(present):
        return "integer"
    if integers + floats == len(present):
        return "number"
    return "string"


class Corpus:
    """An ordered set of units, addressable by key."""

    def __init__(self, units: Optional[Sequence[Unit]] = None):
        self._units: List[Unit] = list(units or ())

    def __len__(self) -> int:
        return len(self._units)

    def __iter__(self):
        return iter(self._units)

    def add(self, unit: Unit) -> None:
        self._units.append(unit)

    def get(self, key: str) -> Unit:
        for unit in self._units:
            if unit.key == key:
                return unit
        raise KeyError("no unit {0!r} in this corpus".format(key))

    @property
    def keys(self) -> tuple:
        return tuple(unit.key for unit in self._units)

    @property
    def layers(self) -> tuple:
        return tuple(sorted({unit.layer for unit in self._units}))

    def sample(self, size: int, seed: int = 20260824) -> "Corpus":
        """A reproducible subset, stratified by layer.

        Stratified because a random sample of attributes across a mixed corpus
        will over-represent whichever layer has the most columns, and a
        calibration round on one layer tells you very little about the rest.
        """
        import random

        generator = random.Random(seed)
        by_layer: Dict[str, List[Unit]] = {}
        for unit in self._units:
            by_layer.setdefault(unit.layer, []).append(unit)
        per_layer = max(1, size // max(1, len(by_layer)))
        chosen: List[Unit] = []
        for layer in sorted(by_layer):
            pool = sorted(by_layer[layer], key=lambda u: u.key)
            generator.shuffle(pool)
            chosen.extend(pool[:per_layer])
        chosen.sort(key=lambda u: u.key)
        return Corpus(chosen[:size])

    def write(self, path: str) -> str:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for unit in self._units:
                handle.write(json.dumps(unit.as_dict(), ensure_ascii=False) + "\n")
        return path

    @classmethod
    def read(cls, path: str) -> "Corpus":
        units = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                units.append(
                    Unit(
                        layer=payload["layer"],
                        field_name=payload["field"],
                        dtype=payload.get("dtype", ""),
                        examples=tuple(payload.get("examples", ())),
                        null_share=payload.get("null_share", 0.0),
                        distinct=payload.get("distinct", 0),
                        total=payload.get("total", 0),
                        geometry_type=payload.get("geometry_type", ""),
                        source=payload.get("source", ""),
                    )
                )
        return cls(units)


def from_csv(path: str, layer: Optional[str] = None, limit: int = 5000) -> Corpus:
    """Every column of a CSV as a unit. Standard library only."""
    name = layer or os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or ())
        rows = []
        for index, row in enumerate(reader):
            if index >= limit:
                break
            rows.append(row)
    corpus = Corpus()
    for column in columns:
        if column.lower() in GEOMETRY_KEYS:
            continue
        values = [row.get(column) for row in rows]
        stats = _profile(values)
        corpus.add(
            Unit(
                layer=name,
                field_name=column,
                dtype=_infer_dtype(values),
                examples=stats["examples"],
                null_share=stats["null_share"],
                distinct=stats["distinct"],
                total=stats["total"],
                geometry_type="",
                source=path,
            )
        )
    return corpus


def from_geojson(path: str, layer: Optional[str] = None, limit: int = 5000) -> Corpus:
    """Every property of a GeoJSON FeatureCollection as a unit.

    Standard library only. The geometry type is taken from the first feature
    and reported as mixed when the file is not homogeneous, because a mixed
    layer is itself a data quality finding worth surfacing to the annotator.
    """
    name = layer or os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    features = payload.get("features", [])[:limit]
    if not features:
        return Corpus()
    geometry_types = {
        (feature.get("geometry") or {}).get("type")
        for feature in features
        if feature.get("geometry")
    }
    geometry_type = (
        geometry_types.pop() if len(geometry_types) == 1
        else "mixed: " + ", ".join(sorted(t for t in geometry_types if t))
    )
    columns: List[str] = []
    for feature in features:
        for key in (feature.get("properties") or {}):
            if key not in columns:
                columns.append(key)
    corpus = Corpus()
    for column in columns:
        values = [(f.get("properties") or {}).get(column) for f in features]
        stats = _profile(values)
        corpus.add(
            Unit(
                layer=name,
                field_name=column,
                dtype=_infer_dtype(values),
                examples=stats["examples"],
                null_share=stats["null_share"],
                distinct=stats["distinct"],
                total=stats["total"],
                geometry_type=geometry_type,
                source=path,
            )
        )
    return corpus


def from_geodataframe(frame, layer: str, source: str = "") -> Corpus:
    """A corpus from an in-memory GeoDataFrame.

    Kept separate from from_vector so that a caller who already has a frame,
    from PDOK's WFS for instance, does not have to write it to disk first.
    """
    geometry_type = ""
    try:
        types = {t for t in frame.geom_type.dropna().unique()}
        geometry_type = types.pop() if len(types) == 1 else "mixed: " + ", ".join(sorted(types))
    except Exception:
        geometry_type = ""
    corpus = Corpus()
    for column in frame.columns:
        if column.lower() in GEOMETRY_KEYS:
            continue
        series = frame[column]
        values = list(series)
        stats = _profile(values)
        corpus.add(
            Unit(
                layer=layer,
                field_name=str(column),
                dtype=str(series.dtype),
                examples=stats["examples"],
                null_share=stats["null_share"],
                distinct=stats["distinct"],
                total=stats["total"],
                geometry_type=geometry_type,
                source=source,
            )
        )
    return corpus


def from_vector(path: str, layer: Optional[str] = None) -> Corpus:
    """Any vector format GDAL reads. Requires geopandas.

    The import is here rather than at module scope so the rest of the package
    works without it. The message names the package, because an ImportError
    raised out of a loader is the least helpful way to learn that.
    """
    try:
        import geopandas
    except ImportError as error:
        raise ImportError(
            "from_vector needs geopandas, which is an optional extra of this "
            "package. Install it with: pip install 'geo-annotation-kit[geo]'. "
            "GeoJSON and CSV are readable without it via from_geojson and "
            "from_csv. Original error: {0}".format(error)
        )
    frame = geopandas.read_file(path, layer=layer) if layer else geopandas.read_file(path)
    name = layer or os.path.splitext(os.path.basename(path))[0]
    return from_geodataframe(frame, layer=name, source=path)


def load(path: str, layer: Optional[str] = None) -> Corpus:
    """Dispatch on extension, preferring the dependency-free readers."""
    extension = os.path.splitext(path)[1].lower()
    if extension in (".csv", ".tsv"):
        return from_csv(path, layer=layer)
    if extension in (".geojson", ".json"):
        return from_geojson(path, layer=layer)
    return from_vector(path, layer=layer)
