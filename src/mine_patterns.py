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


def join_patterns(first: Pattern, second: Pattern) -> Pattern | None:
    """GSP join for patterns of length 2 or more.

    The two patterns join when `first` without its first item equals `second`
    without its last item. The result is `first` plus the last item of
    `second`, placed the way it was placed in `second`. Returns None when the
    patterns do not join.
    """
    if _drop_first_item(first) != _drop_last_item(second):
        return None
    last_itemset = second[-1]
    last_item = last_itemset[-1]
    if len(last_itemset) == 1:
        # In `second` the last item was alone in a later sentence, so it
        # becomes a new itemset at the end.
        return first + ((last_item,),)
    # In `second` the last item shared its sentence with others, so it joins
    # the last itemset of `first`. Items are sorted, so it stays the largest.
    return first[:-1] + (first[-1] + (last_item,),)


# --- sequential rules -----------------------------------------------------------


@dataclass(frozen=True)
class SequentialRule:
    """X => Y: in decisions that contain X, Y tends to come in a later sentence.

    support    = share of decisions with X followed later by Y
    confidence = support(X then Y) / support(X), an estimate of P(Y later | X)
    lift       = confidence / support(Y); above 1 means X makes Y more likely
                 than it is across all decisions
    """

    antecedent: Pattern
    consequent: Pattern
    support: float
    confidence: float
    lift: float


def generate_rules(patterns: dict, min_confidence: float = 0.0) -> list[SequentialRule]:
    """Sequential rules from the output of gsp(), best first.

    Every frequent pattern with two or more itemsets is cut between two of its
    itemsets: the part before the cut is X, the part after is Y. This is the
    usual way to get rules from frequent sequences (Zaki's RuleGen, also in
    SPMF). Cutting only between itemsets keeps offenses from one sentence on
    the same side. X and Y are parts of a frequent pattern, so they are
    frequent too and their supports are already in `patterns`.
    """
    rules = []
    for pattern, pattern_support in patterns.items():
        for cut in range(1, len(pattern)):
            antecedent = pattern[:cut]
            consequent = pattern[cut:]
            confidence = pattern_support / patterns[antecedent]
            if confidence + EPSILON < min_confidence:
                continue
            lift = confidence / patterns[consequent]
            rules.append(SequentialRule(antecedent, consequent, pattern_support, confidence, lift))
    rules.sort(key=_rule_rank)
    return rules


def rules_to_frame(rules: list[SequentialRule]) -> pd.DataFrame:
    """Rules as a table with readable patterns, for the paper and the prototype."""
    rows = []
    for rule in rules:
        rows.append({
            "antecedent": format_pattern(rule.antecedent),
            "consequent": format_pattern(rule.consequent),
            "support": rule.support,
            "confidence": rule.confidence,
            "lift": rule.lift,
        })
    return pd.DataFrame(rows, columns=["antecedent", "consequent", "support", "confidence", "lift"])


# --- next-offense prediction ----------------------------------------------------


@dataclass(frozen=True)
class Prediction:
    """One suggested offense.

    source "rule": a mined rule fired; score is its confidence and rule is the
    rule itself, so the prototype can explain the suggestion.
    source "baseline": the slot was filled from the fallback list; score and
    rule are None.
    """

    offense: str
    source: str
    score: float | None = None
    rule: SequentialRule | None = None


def predict_next(
    observed_sequence,
    rules: list[SequentialRule],
    top_k: int = 3,
    exclude_observed: bool = True,
    fallback: list[str] | None = None,
) -> list[Prediction]:
    """Rank the offenses most likely to appear in later sentences.

    A rule X => Y fires when X is contained in the observed sequence. Every
    offense in Y is a candidate, scored by the best rule that names it
    (confidence, then lift, then support).

    exclude_observed drops offenses already seen in the observed sentences, so
    the prototype suggests something new. fallback is an optional ranked list
    of offenses (e.g. most_frequent_offenses(train)) used to fill the slots
    left when fewer than top_k rules fire.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    observed = _clean_sequence(observed_sequence)
    if exclude_observed:
        already_seen = _items_in(observed)
    else:
        already_seen = set()

    best_rule = _best_rule_per_offense(observed, rules, already_seen)
    ranked = sorted(best_rule, key=lambda offense: (_rule_rank(best_rule[offense]), offense))

    predictions = []
    for offense in ranked[:top_k]:
        rule = best_rule[offense]
        predictions.append(Prediction(offense, "rule", rule.confidence, rule))
    if fallback:
        _fill_from_fallback(predictions, fallback, already_seen, top_k)
    return predictions


def most_frequent_offenses(sequences) -> list[str]:
    """All offenses, most common first (share of decisions), ties by name.

    This is the baseline: it ignores what was observed and always suggests
    the offenses that are most common overall.
    """
    database = _as_sequence_list(sequences)
    counts = {}
    for sequence in database:
        for item in _items_in(sequence):
            counts[item] = counts.get(item, 0) + 1
    return sorted(counts, key=lambda item: (-counts[item], item))


# --- evaluation -----------------------------------------------------------------


def hit_at_k(predicted: list[str], hidden: set[str], k: int) -> float:
    """1.0 if any of the first k predictions is a hidden offense, else 0.0."""
    for offense in predicted[:k]:
        if offense in hidden:
            return 1.0
    return 0.0


def precision_at_k(predicted: list[str], hidden: set[str], k: int) -> float:
    """Share of the k slots filled with a hidden offense.

    We divide by k even when fewer than k offenses were predicted, so a
    method is not rewarded for staying silent.
    """
    correct = 0
    for offense in predicted[:k]:
        if offense in hidden:
            correct += 1
    return correct / k


def split_by_doc(sequences: dict, test_fraction: float = 0.2, seed: int = 42) -> tuple[dict, dict]:
    """Random train/test split of {doc_id: sequence}, by decision.

    A decision is wholly in train or wholly in test, so no sentence of a test
    decision is seen while mining. Doc ids are sorted before shuffling, so the
    same seed gives the same split whatever order the dict is in.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    doc_ids = sorted(sequences)
    if len(doc_ids) < 2:
        raise ValueError("need at least two decisions to split")
    random.Random(seed).shuffle(doc_ids)
    n_test = round(len(doc_ids) * test_fraction)
    n_test = min(max(n_test, 1), len(doc_ids) - 1)
    test_ids = set(doc_ids[:n_test])

    train = {}
    test = {}
    for doc_id, sequence in sequences.items():
        if doc_id in test_ids:
            test[doc_id] = sequence
        else:
            train[doc_id] = sequence
    return train, test


def evaluate_split(
    train: dict,
    test: dict,
    min_support: float,
    min_confidence: float = 0.0,
    top_k: int = 3,
    max_length: int | None = None,
    exclude_observed: bool = True,
) -> dict:
    """Mine rules on train, then predict the last sentence of each test decision.

    For every test decision with at least two itemsets, the last itemset is
    hidden and the earlier ones are the observed history. Three methods are
    scored with hit rate@k and precision@k:
    - "rules": mined rules only (no answer when no rule fires),
    - "rules_with_fallback": rules, with empty slots filled by the baseline,
    - "baseline": the most frequent offenses in train, ignoring the history.
    coverage is the share of evaluated decisions where at least one rule fired.
    Metrics are NaN when no test decision could be evaluated.
    """
    patterns = gsp(train, min_support, max_length)
    rules = generate_rules(patterns, min_confidence)
    ranking = most_frequent_offenses(train)

    scores = {"rules": [], "rules_with_fallback": [], "baseline": []}
    covered = 0
    skipped = 0
    for doc_id in sorted(test):
        sequence = _clean_sequence(test[doc_id])
        if len(sequence) < 2:
            # The whole decision is one sentence: there is no history to
            # predict from, so it cannot be scored.
            skipped += 1
            continue
        observed = sequence[:-1]
        hidden = set(sequence[-1])

        by_rules = predict_next(observed, rules, top_k, exclude_observed)
        by_rules_with_fallback = predict_next(observed, rules, top_k, exclude_observed, ranking)
        by_baseline = predict_next(observed, [], top_k, exclude_observed, ranking)
        if by_rules:
            covered += 1

        scores["rules"].append(_score(by_rules, hidden, top_k))
        scores["rules_with_fallback"].append(_score(by_rules_with_fallback, hidden, top_k))
        scores["baseline"].append(_score(by_baseline, hidden, top_k))

    evaluated = len(scores["baseline"])
    result = {
        "n_train": len(train),
        "n_test": len(test),
        "n_evaluated": evaluated,
        "n_skipped": skipped,
        "n_patterns": len(patterns),
        "n_rules": len(rules),
        "top_k": top_k,
        "coverage": _safe_share(covered, evaluated),
        "test_doc_ids": sorted(test),
    }
    for method, method_scores in scores.items():
        result[method] = _average_scores(method_scores)
    return result


def evaluate(
    sequences: dict,
    min_support: float,
    test_fraction: float = 0.2,
    seed: int = 42,
    min_confidence: float = 0.0,
    top_k: int = 3,
    max_length: int | None = None,
    exclude_observed: bool = True,
) -> dict:
    """split_by_doc, then evaluate_split. See evaluate_split for the result."""
    train, test = split_by_doc(sequences, test_fraction, seed)
    return evaluate_split(
        train,
        test,
        min_support,
        min_confidence=min_confidence,
        top_k=top_k,
        max_length=max_length,
        exclude_observed=exclude_observed,
    )


# --- helpers ------------------------------------------------------------------


def _clean_sequence(sequence) -> list[frozenset[str]]:
    """Itemsets as frozensets (fast subset checks), with empty ones removed."""
    itemsets = []
    for itemset in sequence:
        if itemset:
            itemsets.append(frozenset(itemset))
    return itemsets


def _items_in(sequence) -> set[str]:
    items = set()
    for itemset in sequence:
        items.update(itemset)
    return items


def _best_rule_per_offense(observed, rules, already_seen: set[str]) -> dict:
    """For each offense some fired rule predicts, the strongest such rule."""
    best_rule = {}
    for rule in rules:
        if not sequence_contains(observed, rule.antecedent):
            continue
        for offense in _items_in(rule.consequent):
            if offense in already_seen:
                continue
            current = best_rule.get(offense)
            if current is None or _rule_rank(rule) < _rule_rank(current):
                best_rule[offense] = rule
    return best_rule


def _fill_from_fallback(predictions: list, fallback: list[str], already_seen: set[str], top_k: int) -> None:
    taken = set()
    for prediction in predictions:
        taken.add(prediction.offense)
    for offense in fallback:
        if len(predictions) >= top_k:
            break
        if offense in taken or offense in already_seen:
            continue
        predictions.append(Prediction(offense, "baseline"))
        taken.add(offense)


def _score(predictions: list[Prediction], hidden: set[str], k: int) -> tuple[float, float]:
    offenses = []
    for prediction in predictions:
        offenses.append(prediction.offense)
    return hit_at_k(offenses, hidden, k), precision_at_k(offenses, hidden, k)


def _average_scores(scores: list[tuple[float, float]]) -> dict[str, float]:
    if not scores:
        return {"hit_rate": math.nan, "precision": math.nan}
    total_hits = 0.0
    total_precision = 0.0
    for hit, precision in scores:
        total_hits += hit
        total_precision += precision
    return {"hit_rate": total_hits / len(scores), "precision": total_precision / len(scores)}


def _safe_share(part: int, whole: int) -> float:
    if whole == 0:
        return math.nan
    return part / whole


def _rule_rank(rule: SequentialRule):
    # Highest confidence first, then lift, then support. The patterns break
    # the remaining ties so the order is the same on every run.
    return (-rule.confidence, -rule.lift, -rule.support, rule.antecedent, rule.consequent)


def _check_fraction(value: float, name: str) -> None:
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be a fraction in (0, 1], got {value}")


def _min_count(min_support: float, number_of_sequences: int) -> int:
    """Smallest number of sequences that reaches min_support.

    The small tolerance stops 0.3 * 10 = 3.0000000000000004 from asking for 4.
    """
    return max(1, math.ceil(min_support * number_of_sequences - EPSILON))


def _pattern_length(pattern: Pattern) -> int:
    total = 0
    for itemset in pattern:
        total += len(itemset)
    return total


def _sort_key(pattern: Pattern):
    return (_pattern_length(pattern), pattern)


def _frequent_items(database, min_count: int) -> dict[Pattern, int]:
    """Frequent 1-item patterns. A sequence counts once per item."""
    counts = {}
    for sequence in database:
        items_in_sequence = set()
        for itemset in sequence:
            items_in_sequence.update(itemset)
        for item in items_in_sequence:
            counts[item] = counts.get(item, 0) + 1
    frequent = {}
    for item, count in counts.items():
        if count >= min_count:
            frequent[((item,),)] = count
    return frequent


def _level_two_candidates(frequent_items: set) -> set:
    items = sorted(pattern[0][0] for pattern in frequent_items)
    candidates = set()
    for x in items:
        for y in items:
            # x in one sentence, y in a later one (x == y is allowed because
            # an offense can come back after a different one).
            candidates.add(((x,), (y,)))
            if x < y:
                # x and y in the same sentence.
                candidates.add(((x, y),))
    return candidates


def _drop_first_item(pattern: Pattern) -> Pattern:
    first_itemset = pattern[0]
    if len(first_itemset) == 1:
        return pattern[1:]
    return (first_itemset[1:],) + pattern[1:]


def _drop_last_item(pattern: Pattern) -> Pattern:
    last_itemset = pattern[-1]
    if len(last_itemset) == 1:
        return pattern[:-1]
    return pattern[:-1] + (last_itemset[:-1],)


def _one_item_removed(pattern: Pattern) -> list[Pattern]:
    """Every pattern obtained by deleting exactly one item."""
    smaller_patterns = []
    for i, itemset in enumerate(pattern):
        for j in range(len(itemset)):
            shorter_itemset = itemset[:j] + itemset[j + 1 :]
            if shorter_itemset:
                smaller = pattern[:i] + (shorter_itemset,) + pattern[i + 1 :]
            else:
                smaller = pattern[:i] + pattern[i + 1 :]
            smaller_patterns.append(smaller)
    return smaller_patterns


def _all_subsequences_frequent(candidate: Pattern, frequent_previous: set) -> bool:
    """Apriori pruning: a pattern with an infrequent part cannot be frequent.

    The GSP paper checks only "contiguous" subsequences because it supports a
    maximum gap between sentences. We use no gap limit, so every subsequence
    of a frequent pattern is frequent, and checking all one-item deletions is
    both safe and a stronger filter.
    """
    for smaller in _one_item_removed(candidate):
        if smaller not in frequent_previous:
            return False
    return True


def _keep_frequent(candidates: set, database, min_count: int) -> dict[Pattern, int]:
    level = {}
    for candidate in candidates:
        count = _count_containing(candidate, database)
        if count >= min_count:
            level[candidate] = count
    return level


def _as_sequence_list(sequences) -> list[list[frozenset[str]]]:
    """Accept a list of sequences or a {doc_id: sequence} dict.

    Iterating a dict gives its keys, so without this check a dict of
    sequences would silently be mined as a list of doc ids.
    """
    if isinstance(sequences, dict):
        sequences = sequences.values()
    database = []
    for sequence in sequences:
        database.append(_clean_sequence(sequence))
    return database


def _count_containing(pattern, database) -> int:
    count = 0
    for sequence in database:
        if sequence_contains(sequence, pattern):
            count += 1
    return count
