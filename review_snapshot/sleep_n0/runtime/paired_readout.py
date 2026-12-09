"""Deterministic paired validation summaries for the approved task-local set.

Rows contain only opaque validation IDs, labels, predictions and the existing
EOS-inclusive ten-class mean-logprob scores. This module never opens data.
"""
import math


def _validate(rows, name):
    if not isinstance(rows, list) or not rows:
        raise ValueError("PAIRED_EMPTY:" + name)
    ids = []
    order = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("PAIRED_ROW_TYPE:" + name)
        ident = row.get("id")
        label = row.get("label")
        pred = row.get("predicted")
        classes = row.get("candidate_order")
        scores = row.get("class_scores")
        totals = row.get("class_totals")
        if not isinstance(ident, str) or not ident or not isinstance(label, str) or not isinstance(pred, str):
            raise ValueError("PAIRED_ROW_ID_LABEL_PREDICTION:" + name)
        if not isinstance(classes, list) or len(classes) != 10 or len(set(classes)) != 10:
            raise ValueError("PAIRED_CLASS_ORDER:" + name)
        if label not in classes or pred not in classes:
            raise ValueError("PAIRED_UNKNOWN_CLASS:" + name)
        if not isinstance(scores, list) or not isinstance(totals, list) or len(scores) != 10 or len(totals) != 10:
            raise ValueError("PAIRED_SCORE_WIDTH:" + name)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in scores + totals):
            raise ValueError("PAIRED_NONFINITE_SCORE:" + name)
        ranked = sorted(zip(classes, scores, totals), key=lambda v: (-v[1], -v[2], v[0]))
        if pred != ranked[0][0]:
            raise ValueError("PAIRED_PRIMARY_RANK_DISAGREEMENT:" + name)
        if order is None:
            order = classes
        elif classes != order:
            raise ValueError("PAIRED_INTERNAL_CLASS_ORDER:" + name)
        ids.append(ident)
    if len(ids) != len(set(ids)):
        raise ValueError("PAIRED_DUPLICATE_ID:" + name)
    return ids, order


def _log_probs(scores):
    top = max(scores)
    z = top + math.log(math.fsum(math.exp(v - top) for v in scores))
    return [v - z for v in scores]


def _binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return math.fsum(math.comb(n, i) * p**i * (1.0-p)**(n-i) for i in range(k+1))


def _cp97_5(successes, n, tail=0.0125):
    """Two-sided exact 97.5% Clopper-Pearson interval via binomial inversion."""
    if not 0 <= successes <= n or n <= 0:
        raise ValueError("PAIRED_BINOMIAL_COUNTS")
    if successes == 0:
        lower = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(72):
            mid = (lo + hi) / 2.0
            sf = 1.0 - _binom_cdf(successes - 1, n, mid)
            if sf < tail:
                lo = mid
            else:
                hi = mid
        lower = (lo + hi) / 2.0
    if successes == n:
        upper = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(72):
            mid = (lo + hi) / 2.0
            if _binom_cdf(successes, n, mid) > tail:
                lo = mid
            else:
                hi = mid
        upper = (lo + hi) / 2.0
    return lower, upper


def _exact_mcnemar(b, c):
    discordant = b + c
    if discordant == 0:
        return 1.0
    tail = math.fsum(math.comb(discordant, i) for i in range(min(b, c) + 1)) / (2 ** discordant)
    return min(1.0, 2.0 * tail)


def compare(left_rows, right_rows, left_name, right_name):
    left_ids, classes = _validate(left_rows, left_name)
    right_ids, right_classes = _validate(right_rows, right_name)
    if left_ids != right_ids:
        raise ValueError("PAIRED_ITEM_ORDER_OR_ID_MISMATCH")
    if classes != right_classes:
        raise ValueError("PAIRED_CANDIDATE_ORDER_MISMATCH")
    n = len(left_rows)
    if n != len(right_rows):
        raise ValueError("PAIRED_COUNT_MISMATCH")
    a = b = c = d = flips = 0
    class_counts = {label: [0, 0, 0] for label in classes}
    kl_values = []
    ce_deltas = []
    for lrow, rrow in zip(left_rows, right_rows):
        if lrow["label"] != rrow["label"]:
            raise ValueError("PAIRED_LABEL_MISMATCH")
        lc = lrow["predicted"] == lrow["label"]
        rc = rrow["predicted"] == rrow["label"]
        if lc and rc: a += 1
        elif lc: b += 1
        elif rc: c += 1
        else: d += 1
        flips += lrow["predicted"] != rrow["predicted"]
        cell = class_counts[lrow["label"]]
        cell[0] += 1
        cell[1] += int(lc)
        cell[2] += int(rc)
        lp = _log_probs(lrow["class_scores"])
        rp = _log_probs(rrow["class_scores"])
        probs = [math.exp(v) for v in lp]
        kl_values.append(math.fsum(p * (lv - rv) for p, lv, rv in zip(probs, lp, rp)))
        yi = classes.index(lrow["label"])
        ce_deltas.append(-lp[yi] + rp[yi])
    if a + b + c + d != n:
        raise AssertionError("PAIRED_TABLE_SUM")
    b_lo, b_hi = _cp97_5(b, n)
    c_lo, c_hi = _cp97_5(c, n)
    per_class = {}
    for label, (count, lcorrect, rcorrect) in class_counts.items():
        per_class[label] = {
            "n": count,
            "left_accuracy": lcorrect / count if count else None,
            "right_accuracy": rcorrect / count if count else None,
            "accuracy_delta_pp_left_minus_right": 100.0 * (lcorrect - rcorrect) / count if count else None,
        }
    return {
        "left": left_name,
        "right": right_name,
        "n": n,
        "a_both_correct": a,
        "b_left_only_correct": b,
        "c_right_only_correct": c,
        "d_both_wrong": d,
        "correctness_discordance_count": b + c,
        "correctness_discordance_fraction": (b + c) / n,
        "prediction_label_flip_count": flips,
        "prediction_label_flip_fraction": flips / n,
        "prediction_flip_count": flips,
        "prediction_flip_rate": flips / n,
        "left_accuracy": (a + b) / n,
        "right_accuracy": (a + c) / n,
        "paired_accuracy_delta_pp_left_minus_right": 100.0 * (b - c) / n,
        "paired_accuracy_delta_ci95_pp_bonferroni_exact_cp97_5": [100.0 * (b_lo - c_hi), 100.0 * (b_hi - c_lo)],
        "per_class": per_class,
        "mean_left_to_right_kl_nats": math.fsum(kl_values) / n,
        "paired_class_cross_entropy_delta_nats_left_minus_right": math.fsum(ce_deltas) / n,
        "mcnemar_exact_two_sided_p_descriptive": _exact_mcnemar(b, c),
        "inference_gate": False,
    }


def aggregate_rows(rows):
    ids, classes = _validate(rows, "aggregate")
    correct = sum(r["predicted"] == r["label"] for r in rows)
    per_class = {}
    for label in classes:
        selected = [r for r in rows if r["label"] == label]
        if not selected:
            raise ValueError("PAIRED_MISSING_CLASS_ITEMS")
        per_class[label] = {
            "n": len(selected),
            "correct": sum(r["predicted"] == label for r in selected),
            "accuracy": sum(r["predicted"] == label for r in selected) / len(selected),
        }
    return {"n": len(ids), "correct": correct, "accuracy": correct / len(ids), "class_order": classes, "per_class": per_class}
