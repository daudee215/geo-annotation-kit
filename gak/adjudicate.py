"""Turning annotations into a gold standard, with the working shown.

A gold standard is not a majority vote saved to disk. It is a set of decisions,
and for it to be usable later every decision has to say how it was reached and
by whom, because the first question anyone asks of a benchmark is where the
labels came from.

Three resolution rules, and one refusal:

  unanimous   Every annotator agreed. Accepted without a human.
  majority    A strict majority agreed. Accepted, and the dissent is recorded
              rather than discarded, because a label carrying a 2 to 1 split is
              weaker evidence than one carrying 3 to 0 and a later error
              analysis will want to know which it was.
  adjudicated A human decided. The decision carries the adjudicator's name and
              their reason.

  unresolved  Nothing above applies, and the unit stays out of the gold
              standard rather than being filled by a tie-break. A coin toss
              recorded as ground truth is worse than a smaller benchmark, and
              a tie is usually the guidance failing rather than the unit being
              hard.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

from .schema import Schema

UNANIMOUS = "unanimous"
MAJORITY = "majority"
ADJUDICATED = "adjudicated"
UNRESOLVED = "unresolved"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class Decision:
    """One gold-standard label, and how it was arrived at."""

    unit: str
    axis: str
    label: Optional[str]
    basis: str
    votes: Dict[str, str]
    dissent: Dict[str, str] = field(default_factory=dict)
    adjudicator: str = ""
    reason: str = ""
    at: str = ""

    @property
    def resolved(self) -> bool:
        return self.label is not None

    @property
    def contested(self) -> bool:
        return bool(self.dissent)

    def as_dict(self) -> dict:
        return {
            "unit": self.unit,
            "axis": self.axis,
            "label": self.label,
            "basis": self.basis,
            "votes": dict(self.votes),
            "dissent": dict(self.dissent),
            "adjudicator": self.adjudicator,
            "reason": self.reason,
            "at": self.at or _now(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Decision":
        return cls(
            unit=payload["unit"],
            axis=payload["axis"],
            label=payload.get("label"),
            basis=payload["basis"],
            votes=dict(payload.get("votes", {})),
            dissent=dict(payload.get("dissent", {})),
            adjudicator=payload.get("adjudicator", ""),
            reason=payload.get("reason", ""),
            at=payload.get("at", ""),
        )


def resolve(
    matrix: Dict[str, Dict[str, str]],
    axis: str,
    require_unanimous: bool = False,
    minimum_annotators: int = 2,
) -> tuple:
    """Decide what can be decided automatically, and leave the rest.

    require_unanimous is for a benchmark meant to be beyond argument: it
    accepts only units every annotator agreed on, which produces a smaller and
    cleaner gold standard. The default admits a strict majority and records the
    dissent alongside.
    """
    decisions: List[Decision] = []
    for unit in sorted(matrix):
        votes = matrix[unit]
        if len(votes) < minimum_annotators:
            decisions.append(
                Decision(unit, axis, None, UNRESOLVED, dict(votes),
                         reason="only {0} annotator".format(len(votes)))
            )
            continue
        tally = Counter(votes.values())
        top_label, top_count = tally.most_common(1)[0]
        dissent = {a: v for a, v in votes.items() if v != top_label}

        if len(tally) == 1:
            decisions.append(Decision(unit, axis, top_label, UNANIMOUS, dict(votes), {}, at=_now()))
            continue
        if require_unanimous:
            decisions.append(
                Decision(unit, axis, None, UNRESOLVED, dict(votes), dissent,
                         reason="not unanimous and unanimity was required")
            )
            continue
        tied = [l for l, c in tally.items() if c == top_count]
        if len(tied) > 1:
            decisions.append(
                Decision(unit, axis, None, UNRESOLVED, dict(votes), dissent,
                         reason="tie between {0}".format(", ".join(sorted(tied))))
            )
            continue
        if top_count * 2 <= len(votes):
            decisions.append(
                Decision(unit, axis, None, UNRESOLVED, dict(votes), dissent,
                         reason="{0} of {1} is not a strict majority".format(
                             top_count, len(votes)))
            )
            continue
        decisions.append(
            Decision(unit, axis, top_label, MAJORITY, dict(votes), dissent, at=_now())
        )
    return tuple(decisions)


def adjudicate(
    decisions: Sequence[Decision],
    unit: str,
    label: str,
    adjudicator: str,
    reason: str,
    schema: Optional[Schema] = None,
) -> tuple:
    """Replace one decision with a human one.

    The reason is required and not merely encouraged. An adjudication without
    one is the same as a coin toss six months later, when nobody remembers why
    that unit went the way it did.
    """
    if not reason.strip():
        raise ValueError(
            "adjudicating {0!r} needs a reason. A gold standard with unexplained "
            "decisions cannot be reviewed.".format(unit)
        )
    if not adjudicator.strip():
        raise ValueError("adjudicating {0!r} needs a named adjudicator".format(unit))

    out = []
    found = False
    for decision in decisions:
        if decision.unit != unit:
            out.append(decision)
            continue
        found = True
        if schema is not None:
            schema.axis(decision.axis).validate(label)
        out.append(
            Decision(
                unit=decision.unit,
                axis=decision.axis,
                label=label,
                basis=ADJUDICATED,
                votes=dict(decision.votes),
                dissent={a: v for a, v in decision.votes.items() if v != label},
                adjudicator=adjudicator,
                reason=reason,
                at=_now(),
            )
        )
    if not found:
        raise KeyError("no decision for unit {0!r}".format(unit))
    return tuple(out)


def summarise(decisions: Sequence[Decision]) -> dict:
    by_basis = Counter(d.basis for d in decisions)
    resolved = [d for d in decisions if d.resolved]
    return {
        "units": len(decisions),
        "resolved": len(resolved),
        "unresolved": len(decisions) - len(resolved),
        "by_basis": dict(by_basis.most_common()),
        "contested_but_resolved": sum(1 for d in resolved if d.contested),
        "coverage": round(len(resolved) / float(len(decisions)), 4) if decisions else 0.0,
    }


def write_gold(decisions: Sequence[Decision], path: str, schema: Schema,
               include_unresolved: bool = False) -> str:
    """Write the gold standard as JSON Lines with a schema header.

    Unresolved units are excluded by default and can be included for review.
    They are never written with a guessed label.
    """
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    kept = [d for d in decisions if d.resolved or include_unresolved]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "schema": schema.as_dict(),
            "written": _now(),
            "summary": summarise(decisions),
        }, ensure_ascii=False) + "\n")
        for decision in kept:
            handle.write(json.dumps(decision.as_dict(), ensure_ascii=False) + "\n")
    return path


def read_gold(path: str) -> tuple:
    with open(path, encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    if not lines:
        raise ValueError("{0} is empty".format(path))
    header = json.loads(lines[0])
    schema = Schema.from_dict(header["schema"])
    decisions = tuple(Decision.from_dict(json.loads(line)) for line in lines[1:])
    return schema, decisions


def score_against_gold(
    matrix: Dict[str, Dict[str, str]],
    decisions: Sequence[Decision],
) -> dict:
    """How each annotator performs against the adjudicated labels.

    Read the accuracy figures knowing where the gold standard came from. Most
    of it is built from these same annotators' votes: on a unanimous unit the
    label is by construction the one everybody gave, so nobody can be wrong on
    it, and on a majority unit the two who formed the majority are correct by
    the same construction. An accuracy computed over those units is largely a
    measure of how often an annotator sat with the majority, which is not the
    same thing as how often they were right. Only the adjudicated units carry
    a judgement made independently of the votes, and there are usually very few
    of them.

    So the figure is split by the basis of the gold label rather than reported
    as one number. The adjudicated column is the one that can contradict an
    annotator; the unanimous column is arithmetic. A headline accuracy hiding
    that ratio would flatter everybody.

    Only units the gold standard resolved are scored, and units the annotator
    did not label are not counted against them. Reported per annotator because
    a single accuracy figure hides the case that matters: one annotator
    systematically wrong on one label pair, which is a training problem rather
    than a corpus problem.
    """
    gold = {d.unit: d.label for d in decisions if d.resolved}
    basis_of = {d.unit: d.basis for d in decisions if d.resolved}
    rows: Dict[str, dict] = {}
    for unit, votes in matrix.items():
        truth = gold.get(unit)
        if truth is None:
            continue
        basis = basis_of.get(unit, UNRESOLVED)
        for annotator, label in votes.items():
            row = rows.setdefault(
                annotator,
                {"annotator": annotator, "scored": 0, "correct": 0,
                 "errors": Counter(), "by_basis": {}},
            )
            row["scored"] += 1
            tally = row["by_basis"].setdefault(basis, {"scored": 0, "correct": 0})
            tally["scored"] += 1
            if label == truth:
                row["correct"] += 1
                tally["correct"] += 1
            else:
                row["errors"][(truth, label)] += 1
    out = []
    for row in rows.values():
        out.append(
            {
                "annotator": row["annotator"],
                "scored": row["scored"],
                "correct": row["correct"],
                "accuracy": round(row["correct"] / float(row["scored"]), 4)
                if row["scored"] else 0.0,
                "by_basis": {
                    basis: {
                        "scored": tally["scored"],
                        "correct": tally["correct"],
                        "accuracy": round(tally["correct"] / float(tally["scored"]), 4)
                        if tally["scored"] else 0.0,
                    }
                    for basis, tally in sorted(row["by_basis"].items())
                },
                "top_errors": [
                    {"gold": g, "gave": a, "count": c}
                    for (g, a), c in row["errors"].most_common(3)
                ],
            }
        )
    out.sort(key=lambda r: -r["accuracy"])
    return {
        "gold_units": len(gold),
        "gold_by_basis": dict(Counter(basis_of.values()).most_common()),
        "annotators": tuple(out),
        "caveat": (
            "The gold standard is built from these annotators' own votes. "
            "Unanimous and majority units cannot contradict the annotators who "
            "formed them, so accuracy over those is largely majority "
            "membership. Only the adjudicated units test anything independent."
        ),
    }
