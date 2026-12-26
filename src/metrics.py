"""Small, dependency-free metrics used by CropShift tests and analysis.

Probabilities are scores for the positive class. Labels must be 0 or 1.
"""
from __future__ import annotations


def _validate(y_true, y_score=None):
    y = [int(v) for v in y_true]
    if not y:
        raise ValueError("y_true must not be empty")
    if any(v not in (0, 1) for v in y):
        raise ValueError("labels must be 0 or 1")
    if y_score is None:
        return y, None
    scores = [float(v) for v in y_score]
    if len(scores) != len(y):
        raise ValueError("y_true and y_score must have the same length")
    if any(v < 0.0 or v > 1.0 for v in scores):
        raise ValueError("scores must be between 0 and 1")
    return y, scores


def f1_score(y_true, y_score, threshold=0.5):
    """Binary F1 at a probability threshold."""
    y, scores = _validate(y_true, y_score)
    tp = sum(1 for a, s in zip(y, scores) if a == 1 and s >= threshold)
    fp = sum(1 for a, s in zip(y, scores) if a == 0 and s >= threshold)
    fn = sum(1 for a, s in zip(y, scores) if a == 1 and s < threshold)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def auc_score(y_true, y_score):
    """ROC AUC by the Mann-Whitney rank statistic, with tie handling."""
    y, scores = _validate(y_true, y_score)
    positives = [s for a, s in zip(y, scores) if a == 1]
    negatives = [s for a, s in zip(y, scores) if a == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            wins += 1.0 if pos > neg else 0.5 if pos == neg else 0.0
    return wins / (len(positives) * len(negatives))


def brier_score(y_true, y_score):
    """Mean squared probability error; lower is better."""
    y, scores = _validate(y_true, y_score)
    return sum((s - a) ** 2 for a, s in zip(y, scores)) / len(y)


def calibration_error(y_true, y_score, bins=10):
    """Expected calibration error over equal-width probability bins."""
    y, scores = _validate(y_true, y_score)
    if bins <= 0:
        raise ValueError("bins must be positive")
    total = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(a, s) for a, s in zip(y, scores)
                   if low <= s < high or (index == bins - 1 and s == 1.0)]
        if members:
            accuracy = sum(a for a, _ in members) / len(members)
            confidence = sum(s for _, s in members) / len(members)
            total += len(members) / len(y) * abs(accuracy - confidence)
    return total


def selective_accuracy(y_true, y_score, coverage=0.8, threshold=0.5):
    """Accuracy on the most confident `coverage` fraction of examples."""
    y, scores = _validate(y_true, y_score)
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    ranked = sorted(zip(y, scores), key=lambda pair: abs(pair[1] - 0.5), reverse=True)
    keep = max(1, int(round(len(ranked) * coverage)))
    selected = ranked[:keep]
    correct = sum(1 for a, s in selected if (s >= threshold) == (a == 1))
    return correct / keep


def check_label_leakage(train_ids, eval_ids):
    """Return sorted overlapping IDs; an empty list means no ID leakage."""
    return sorted(set(train_ids) & set(eval_ids))
