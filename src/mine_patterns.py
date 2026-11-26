"""Sequential pattern mining (GSP), sequential rules, and next-offense prediction.

Dependencies: Python standard library, plus pandas (3.1.1 in this project's
venv), which only rules_to_frame uses. No mining library is installed.

Why our own GSP instead of a library: gsppy 5.3.0 (PyPI, last release
2026-02-22) reads sequences of itemsets, but its candidate generation only
builds patterns of single items, so it can never report a pattern such as
<{ROBBERY, THEFT}, {HOMICIDE}>, and it has no rule generation. The algorithm
below follows Srikant and Agrawal (1996), "Mining Sequential Patterns:
Generalizations and Performance Improvements", without time constraints.

Terms used in this file:
- sequence: one decision, a list of itemsets in sentence order, e.g.
  [{"ROBBERY", "THEFT"}, {"HOMICIDE"}].
- pattern: a sequence in canonical form, a tuple of itemsets where each
  itemset is a sorted tuple, e.g. (("ROBBERY", "THEFT"), ("HOMICIDE",)).
  Tuples are hashable and their order is fixed, which the GSP join needs.
- length of a pattern: the number of items in it, so <{A, B}, {C}> has
  length 3. GSP grows patterns one item at a time.
"""

import math
import random
from dataclasses import dataclass

import pandas as pd

Pattern = tuple[tuple[str, ...], ...]

# Tolerance for comparing fractions such as 0.3 / 0.5 with 0.6.
EPSILON = 1e-9


# --- patterns and containment -------------------------------------------------


def to_pattern(itemsets) -> Pattern:
    """Turn any list of itemsets (sets, lists, tuples) into a canonical pattern.

    Empty itemsets are skipped because they carry no offense.
    """
    pattern = []
    for itemset in itemsets:
        items = tuple(sorted(set(itemset)))
        if items:
            pattern.append(items)
    return tuple(pattern)


def format_pattern(pattern) -> str:
    """Readable form for reports, e.g. <{ROBBERY, THEFT}, {HOMICIDE}>."""
    parts = []
    for itemset in to_pattern(pattern):
        parts.append("{" + ", ".join(itemset) + "}")
    return "<" + ", ".join(parts) + ">"


def sequence_contains(sequence, pattern) -> bool:
    """True if the pattern occurs in the sequence, in order.

    Each itemset of the pattern must be a subset of one itemset of the
    sequence, and those sequence itemsets must come one after another (gaps
    allowed). Taking the earliest match for each pattern itemset is enough:
    an earlier match never leaves less room for the rest of the pattern.
    """
    position = 0
    for pattern_itemset in pattern:
        needed = set(pattern_itemset)
        while position < len(sequence) and not needed.issubset(sequence[position]):
            position += 1
        if position == len(sequence):
            return False
        # The next pattern itemset has to be found in a later sentence.
        position += 1
    return True


def support(pattern, sequences) -> float:
    """Fraction of sequences that contain the pattern (each counted once)."""
    sequences = _as_sequence_list(sequences)
    if not sequences:
        return 0.0
    return _count_containing(pattern, sequences) / len(sequences)


# --- GSP ----------------------------------------------------------------------


def gsp(sequences, min_support: float, max_length: int | None = None) -> dict[Pattern, float]:
    """Find every pattern contained in at least min_support of the sequences.

    min_support is a fraction of decisions (0.05 means 5%). max_length caps
    the number of items in a pattern; None means no cap. Returns
    {pattern: support}, shortest patterns first.

    Each pass grows the patterns by one item: build candidates from the
    patterns found in the previous pass, then keep the ones that are frequent.
    """
    _check_fraction(min_support, "min_support")
    if max_length is not None and max_length < 1:
        raise ValueError("max_length must be at least 1, or None for no limit")
    database = _as_sequence_list(sequences)
    if not database:
        return {}
    min_count = _min_count(min_support, len(database))

    counts = {}
    level = _frequent_items(database, min_count)
    length = 1
    while level:
        counts.update(level)
        if max_length is not None and length >= max_length:
            break
        candidates = generate_candidates(set(level))
        level = _keep_frequent(candidates, database, min_count)
        length += 1

    supports = {}
    for pattern in sorted(counts, key=_sort_key):
        supports[pattern] = counts[pattern] / len(database)
    return supports


def generate_candidates(frequent_previous: set) -> set:
    """Candidates one item longer than the given frequent patterns.

    All given patterns must have the same length. From single items we pair
    every item with every item (GSP's special first step). From longer
    patterns we join pairs and then prune.
    """
    if not frequent_previous:
        return set()
    length = _pattern_length(next(iter(frequent_previous)))
    if length == 1:
        return _level_two_candidates(frequent_previous)

    # Index the second partner by "pattern without its last item" so each
    # first partner only meets the patterns it can actually join with.
    partners = {}
    for second in frequent_previous:
        partners.setdefault(_drop_last_item(second), []).append(second)

    candidates = set()
    for first in frequent_previous:
        for second in partners.get(_drop_first_item(first), []):
            candidate = join_patterns(first, second)
            if _all_subsequences_frequent(candidate, frequent_previous):
                candidates.add(candidate)
    return candidates


