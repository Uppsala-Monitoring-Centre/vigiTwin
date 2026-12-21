"""Load human annotations (gold labels) from a delimited file.

The annotation file identifies a pair by its two report ids rather than by
``pair_id``::

    report_id1  report_id2  duplicates_assessment
    R001        R002        duplicates

``pair_id`` is derived with
:func:`vigitwin.models.pair_identity.canonical_pair_id`, matching how the
feature-generation pipeline constructs it
(:mod:`vigitwin.feature_generation.pipeline`). Because that id is canonical,
the order the two report ids appear in on a row does not matter: a file that
lists a pair the other way round from the run produces the same id and joins
correctly.

The row's own ``report_id1`` and ``report_id2`` are deliberately left in **file
order** as provenance for the annotator's row, while the derived ``pair_id`` is
canonical. Nothing downstream reads those two columns — ``evaluate`` reads
``pair_id`` and ``duplicates_assessment`` only — so this is a record of what was
annotated, not a second identity.

The loaded dicts are what :func:`vigitwin.eval.comparison.evaluate` consumes:
it reads ``pair_id`` and ``duplicates_assessment`` and ignores everything else,
so any additional columns are preserved verbatim and remain available for
stratifying an analysis.

Two things are checked here rather than left to fail later:

* **One row per pair.** Reject repeated annotations here with file locations
  before evaluation. Canonical ids also catch reversed report order.
* **The label vocabulary.** ``evaluate`` calls ``normalise_label`` per row
  mid-run, so a typo surfaces only after the work has started. Validating on
  load fails before a caller spends anything.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, TextIO

from vigitwin.models.pair_identity import canonical_pair_id

from .labels import is_abstain, normalise_label

#: Columns the file must provide.
REQUIRED_COLUMNS = ("report_id1", "report_id2", "duplicates_assessment")

#: Delimiters accepted when sniffing. Tab first: the observed files are
#: tab-separated even where the extension says csv.
_DELIMITERS = "\t,;"


def derive_pair_id(report_id1: str, report_id2: str) -> str:
    """Return the canonical pair_id for two report ids.

    A thin alias for
    :func:`vigitwin.models.pair_identity.canonical_pair_id`, kept because it
    is the name the evaluation and study-eval packages already import. The id is
    **orientation-independent**: the two report ids are ordered canonically
    first, so ``derive_pair_id(a, b) == derive_pair_id(b, a)`` and an annotation
    file that lists a pair the other way round from the run still joins.

    Raises ``ValueError`` for a blank id, an id containing ``__``, or a report
    paired with itself.
    """
    return canonical_pair_id(report_id1, report_id2)


def _sniff_delimiter(stream: TextIO) -> str:
    # Read a complete logical header, even when a quoted column spans lines.
    # A short data row must not influence which delimiter we choose.
    for delimiter in _DELIMITERS:
        stream.seek(0)
        try:
            fields = next(csv.reader(stream, delimiter=delimiter, strict=True), [])
        except csv.Error:
            continue  # A closing quote may be followed by a different delimiter.
        if all(name in fields for name in REQUIRED_COLUMNS):
            return delimiter
    # Keep the best available column names in missing-header diagnostics.
    stream.seek(0)
    try:
        return csv.Sniffer().sniff(stream.read(4096), delimiters=_DELIMITERS).delimiter
    except csv.Error:
        return "\t"


def load_annotations(path: str | Path) -> list[dict[str, Any]]:
    """Load gold labels from a delimited file.

    Parameters
    ----------
    path : str or Path
        A delimited file with a header row providing at least
        ``report_id1``, ``report_id2`` and ``duplicates_assessment``.
        The delimiter is sniffed (tab, comma or semicolon).

    Returns
    -------
    list of dict
        One dict per row, ready for
        :func:`vigitwin.eval.comparison.evaluate`. Each carries the derived
        ``pair_id``, the original ``duplicates_assessment``, and every other
        column from the file unchanged.

    Raises
    ------
    ValueError
        If the file is malformed, columns repeat, a required value is missing,
        a pair_id repeats, or an assessment is outside the label vocabulary.
    """
    path = Path(path)
    with path.open(newline="") as stream:
        delimiter = _sniff_delimiter(stream)
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delimiter, strict=True)
        try:
            if not reader.fieldnames or not any(name.strip() for name in reader.fieldnames):
                raise ValueError(f"Annotation file is empty: {path}")
            return _read_annotations(reader, path)
        except csv.Error as exc:
            # DictReader.line_num only advances after a successful record.
            raise ValueError(f"{path}:{reader.reader.line_num}: malformed row: {exc}") from exc


def _read_annotations(reader: csv.DictReader[str], path: Path) -> list[dict[str, Any]]:
    fieldnames = reader.fieldnames or []
    if len(set(fieldnames)) != len(fieldnames):
        raise ValueError(f"{path}: duplicate column names in annotation header")
    missing = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
    if missing:
        raise ValueError(
            f"{path}: missing required column(s) {missing}. "
            f"Found: {fieldnames}"
        )

    annotations: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for row in reader:
        line_no = reader.line_num
        if None in row:
            raise ValueError(f"{path}:{line_no}: extra fields beyond annotation header")
        record = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}

        r1, r2 = record["report_id1"], record["report_id2"]
        if not r1 or not r2:
            raise ValueError(
                f"{path}:{line_no}: blank report id (report_id1={r1!r}, "
                f"report_id2={r2!r})"
            )

        assessment = record["duplicates_assessment"]
        if assessment is None:
            raise ValueError(f"{path}:{line_no}: missing duplicates_assessment")
        if not is_abstain(assessment):
            try:
                normalise_label(assessment)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_no}: {exc}. Expected one of duplicates, "
                    f"otherwise_related, unrelated, abstain."
                ) from exc

        pair_id = derive_pair_id(r1, r2)
        if pair_id in seen:
            raise ValueError(
                f"{path}:{line_no}: duplicate pair_id {pair_id!r} (first seen "
                f"on line {seen[pair_id]}). pair_id is "
                f"canonical, so the two rows may list the same two reports in "
                f"opposite orientations."
            )
        seen[pair_id] = line_no

        record["pair_id"] = pair_id
        annotations.append(record)

    return annotations
