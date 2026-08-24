# geo-annotation-kit

[![tests](https://github.com/daudee215/geo-annotation-kit/actions/workflows/tests.yml/badge.svg)](https://github.com/daudee215/geo-annotation-kit/actions/workflows/tests.yml)

Semantic annotation of geodata attributes, with the agreement actually measured.

Written by M. Daud Tasleem in August 2026. The schema it ships
with is the type system of
[typed-workflow-layer](https://github.com/daudee215/typed-workflow-layer), so a corpus
annotated here produces the typed sources that package consumes. The answers those
workflows produce are put in front of people and scored in
[geoqa-study-harness](https://github.com/daudee215/geoqa-study-harness).

Python 3.10. The core installs and runs with **no dependencies**. GeoPackage, Shapefile
and anything else GDAL reads need the optional `geo` extra, and those loaders are tested
against a real GeoPackage rather than merely written.

```
python3 demo.py
python3 -m unittest discover -s tests          # 84 tests, nothing to install

pip install '.[geo]'
python3 -m unittest tests.test_geo             # the GeoPackage loaders
```

## The problem

Labelling geodata attributes with semantic types decides whether everything downstream is
worth anything, and it is usually done by one person and never measured. When agreement is
measured, it is usually measured with the wrong statistic.

The task has an axis that is **ordered**. Stevens' scales run Nominal, Ordinal, Interval,
Ratio. Two annotators who split between Interval and Ratio have disagreed less than two
who split between Interval and Nominal, and a nominal statistic scores both as one error.

The demo makes the size of that mistake concrete. Same three annotators, same 21 units,
same quality axis:

| how it is scored | alpha |
| --- | --- |
| Krippendorff's alpha, nominal | 0.559 |
| Krippendorff's alpha, ordinal | **0.883** |
| raw percent agreement | 0.689 |

Scoring an ordered axis as unordered turns an almost-perfect corpus into a moderate one
and sends you back to re-annotate something that was fine.

## What it does

- Reads GeoJSON and CSV with the standard library, and anything GDAL reads through
  geopandas. Each unit is one attribute of one layer, carrying the evidence an annotator
  needs: declared type, example values, null share, distinct count, layer geometry.
- Records annotations append-only as JSON Lines with a schema header, so a round is
  reviewable as a git diff and an annotator changing their mind is history rather than an
  overwrite.
- Computes percent agreement, Cohen's kappa, Fleiss' kappa and Krippendorff's alpha at
  nominal or ordinal level, with bootstrap confidence intervals that resample **units**
  rather than labels.
- Surfaces disagreement by unit, by label pair and by annotator, because a single alpha
  says a corpus is not ready and nothing about what to fix.
- Builds a gold standard from explicit decisions that record who decided and why, and
  refuses to break ties.
- Writes a Markdown report ending in a verdict that is allowed to say the corpus is not
  ready.

## Correctness

Agreement coefficients are easy to write plausibly and wrongly. This implementation is
cross-checked against the [`krippendorff`](https://pypi.org/project/krippendorff/)
reference package on a three-observer example with missing data, and matches to six
decimal places at both nominal and ordinal level.

That test lives in `tests/test_agreement.py` and **skips** when the reference package is
absent, so the suite still runs with no dependencies. The skip message says what was not
checked rather than passing quietly. To run it:

```
pip install krippendorff numpy
python3 -m unittest tests.test_agreement
```

The remaining tests assert properties that hold without the reference: perfect agreement
gives 1.0, systematic opposition gives a negative alpha, ordinal beats nominal when the
errors are neighbours, and units nobody paired are excluded rather than counted as
agreement.

The geopandas loaders are held to the same standard. `tests/test_geo.py` reads a real
two-layer GeoPackage with a CRS, a datetime column and deliberate nulls, and a CI job
fails if those tests skip rather than run. Writing that fixture found a bug on the first
attempt, described below.

### The bug the fixture found

`_profile` decided a value was missing with `value not in (None, "")`. pandas represents a
missing number as `NaN`, and `float("nan") not in (None, "")` is `True`, so every null in
every geodata file was counted as present and a column with a quarter of its incomes
missing reported zero percent null. Neither the CSV nor the GeoJSON reader can produce
`NaN`, so no test in the dependency-free suite could have caught it.

The predicate is now `value != value` for the NaN case, which also catches `pandas.NaT`,
and there are tests asserting that `0`, `0.0` and `False` are values rather than missing,
because the obvious fix of a truthiness test would have discarded a population of zero.

## Design decisions

**Three rules and one refusal, when building a gold standard.** Unanimous and strict
majority resolve automatically; a human decision requires a named adjudicator and a
written reason, enforced rather than encouraged. A tie stays unresolved. A coin toss
recorded as ground truth is worse than a smaller benchmark, and a tie is usually the
guidance failing rather than the unit being hard.

**Dissent is kept on resolved units.** A label carrying a 2 to 1 split is weaker evidence
than one carrying 3 to 0, and an error analysis a year later will want to know which it
was.

**A blank axis is a real answer.** An annotator who cannot decide between Interval and
Ratio should be able to say so. Forcing a choice manufactures agreement or disagreement
that was never there, and alpha handles missing values properly where the kappas do not.

**Percent agreement is reported with a warning attached.** Geodata attribute labels are
heavily skewed. The demo's concept axis is 79 percent `Object`, so raw agreement is 0.93
while agreement expected by chance alone is 0.66. Both figures appear side by side with
the skew that separates them.

**Bootstrap resamples units, not labels.** Resampling labels breaks the within-unit
structure agreement is measured over and produces an interval far too narrow. This is the
usual way it is got wrong.

**Type inference stays deliberately coarse.** A year and a count are both integers. The
loader reports `integer` and stops. Guessing harder would put a wrong answer in front of
the annotator and bias the labels, which is the failure the package exists to detect.

**Dependencies are layered.** The agreement mathematics is standard library so a reviewer
can check the arithmetic that decides whether a corpus is fit to train on, without being
asked to install a geospatial stack first. `geopandas` is imported inside the loader that
needs it, and its absence produces a message naming the package rather than an ImportError
three frames down.

## Limits

Read this before the code.

- **The demo's annotations are hand written**, not collected from three real annotators.
  They reproduce disagreements this task actually produces, including the Interval/Ratio
  and Nominal/Ordinal splits, but no inter-annotator study has been run. Every number in
  the demo is a demonstration of the machinery, not a finding about a corpus.
- **No live PDOK, Kadaster or CBS ingestion.** `from_vector` reads whatever geopandas
  reads and `from_geodataframe` takes a frame from a WFS call, both tested against a real
  GeoPackage, but nothing here fetches over the network. Bundled fixtures are small and
  synthetic.
- **21 units is not a study.** The bootstrap interval on the demo's concept axis runs from
  0.483 to 1.000, which is the honest reading and the reason intervals are reported at all.
- **Alpha is computed for nominal and ordinal only.** Interval and ratio levels are defined
  by Krippendorff and not implemented, because no axis in this schema needs them.
- **No annotation interface.** Annotations arrive through the API or a JSON Lines file.
  A real round needs something an annotator can sit in front of, and that is not here.
- **Fleiss drops units with uneven rating counts** rather than padding them, and says how
  many it dropped. Alpha handles those units properly and is the figure to quote. On an
  ordered axis the report also marks Fleiss and Cohen as nominal statistics in the table
  itself, because an unlabelled 0.582 sitting under an ordinal 0.883 is the mistake this
  package exists to point out, printed in the one artefact a reviewer actually reads.
- **Landis and Koch bands are a 1977 convention for medical kappa**, not a law. They are
  printed because reviewers expect them, and never without an interval beside them. Where
  the interval spans more than one band the report says which bands it spans instead of
  naming the band the point estimate happens to fall in.
- **No coefficient reports on fewer than five paired units.** Below that a figure is
  decided by one or two disagreements: a single unit with two different labels gives alpha
  exactly 0.0000, which is right and empty. The refusal names the shortfall, the same way
  `geodata-server-bench` refuses a percentile its sample cannot support.
- **`score_against_gold` scores annotators against a gold standard built from their own
  votes.** On a unanimous unit nobody can be wrong by construction, so the headline
  accuracy is largely majority membership. The figure is split by the basis of the gold
  label so the adjudicated units, which are the only ones that can contradict an
  annotator, are visible on their own. In the demo there is exactly one of them.

## What I would build next, in order

1. Run a real round. Three annotators, 60 units drawn stratified across five Dutch
   national layers, guidance revised between rounds one and two, and both alphas reported.
   Everything else here is machinery waiting for that.
2. An annotation interface. A single-page form showing the unit's evidence and the
   guidance for the axis being labelled, writing to the same JSON Lines file.
3. Adjudication by discussion rather than by decree. Record the disagreement, the
   discussion and the outcome, so the guidance revision has an audit trail.
4. Extend `score_against_gold` into per-label precision and recall, so an annotator who is
   systematically wrong on one pair is separated from one who is noisy everywhere.
5. Emit typed sources directly for `typed-workflow-layer`, closing the loop from annotated
   corpus to synthesisable workflow.

## Files

| file | what it holds |
| --- | --- |
| `gak/schema.py` | axes, ordinal versus nominal, the CCD schema |
| `gak/corpus.py` | units from GeoJSON, CSV, or anything geopandas reads |
| `gak/store.py` | append-only annotations, JSON Lines with a schema header |
| `gak/agreement.py` | percent, Cohen, Fleiss, Krippendorff nominal and ordinal, bootstrap |
| `gak/disagreement.py` | contested units, confusion pairs, per-annotator distance, skew |
| `gak/adjudicate.py` | resolution rules, gold standard, scoring against it |
| `gak/report.py` | the Markdown report, ending in a verdict |
| `demo.py` | a calibration round end to end on three layers |
| `fixtures/` | GeoJSON, CSV, and a two-layer GeoPackage with a CRS and nulls |
| `tests/` | 84 unittest cases, the reference cross-check and the GeoPackage loaders |

## Licence

MIT. See `LICENCE`.
