"""EOS-inclusive constrained scoring and original M1 diagnostics; no TEST handle."""
from decimal import Decimal

from .shared_score_contract import CandidateSequence, rank_candidates


SHARED_CONTEXT_LIMIT = 32768
ICL_SEPARATOR_IDS = (198,)


def require_context_budget(prefix_length, longest_candidate):
    if prefix_length + longest_candidate > SHARED_CONTEXT_LIMIT:
        raise ValueError("ICL_CONTEXT_OVERFLOW")


class SharedCandidateScorer:
    """Bind model scoring separately from the task-ID-free candidate request."""

    def __init__(self, candidate_logprobs, *, eos, pad):
        self.candidate_logprobs = candidate_logprobs
        self.eos = eos
        self.pad = pad

    def score(self, *, prefix_ids, candidates):
        prefix = tuple(prefix_ids)
        candidates = tuple((label, tuple(span)) for label, span in candidates)
        order = [label for label, _ in candidates]
        if not prefix or not order:
            raise ValueError("SCORER_EMPTY_INPUT")
        if any(not isinstance(label, str) or not label for label in order) or len(set(order)) != len(order):
            raise ValueError("SCORER_CANDIDATE_IDS")
        max_span = max(len(span) for _, span in candidates)
        require_context_budget(len(prefix), max_span)
        if any(type(token) is not int or token < 0 or token in (self.eos, self.pad) for token in prefix):
            raise ValueError("SCORER_PREFIX_TOKEN")
        for _, span in candidates:
            if (len(span) < 2 or span[-1] != self.eos or
                    any(type(token) is not int or token < 0 for token in span) or
                    any(token in (self.eos, self.pad) for token in span[:-1])):
                raise ValueError("CLASS_NAME_EOS_SPAN")

        rows = {}
        prefix_length = len(prefix)
        for label, span in candidates:
            active_end = prefix_length + len(span)
            padding = max_span - len(span)
            tokens = prefix + span + (self.pad,) * padding
            attention = (True,) * active_end + (False,) * padding
            score_mask = (False,) * prefix_length + (True,) * len(span) + (False,) * padding
            logit_rows = slice(prefix_length - 1, active_end - 1)
            values = tuple(self.candidate_logprobs(tokens, attention, logit_rows, span))
            if len(values) != len(span):
                raise ValueError("SCORER_LOGPROB_COUNT")
            rows[label] = CandidateSequence(
                tokens, (0.0,) * prefix_length + values + (0.0,) * padding,
                attention, score_mask, self.eos, self.pad,
            )

        scores = rank_candidates(rows)
        by_label = {row.class_id: row for row in scores}
        ranked = [{"class_id": row.class_id, "includes_EOS": True,
                   "logprobs": list(rows[row.class_id].class_span_logprobs)} for row in scores]
        return ranked, {
            "candidate_order": order,
            "class_scores": [by_label[label].mean_logprob for label in order],
            "class_totals": [by_label[label].sum_logprob for label in order],
            "predicted": scores[0].class_id,
        }

def m1(teacher,s0,peaks,classes):
    if classes!=10 or set(peaks)!={50,100,150,200}:raise ValueError('M1_TASK_CLASS_OR_PEAK_COVERAGE')
    t=Decimal(str(teacher));s=Decimal(str(s0));p=max(Decimal(str(v)) for v in peaks.values())
    if any(x<0 or x>1 for x in (t,s,p)):raise ValueError('ACCURACY_RANGE')
    return {'M1a':t>=Decimal('.5')*p,'M1b':t-s>=Decimal('.03'),'M1c':t>=Decimal('.30'),'observable':t-s>=Decimal('.03'),'restricted_current_task_only':True,'formal_metric':False}

def m1_action(gates,stage_a=None):
    """Preserve every M1 boolean; only the approved Stage-A M1b stop is diagnostic."""
    if not isinstance(gates,dict) or set(('M1a','M1b','M1c'))-set(gates):
        raise ValueError('M1_GATE_SHAPE')
    mode='original_hard_stop'
    if stage_a is not None:
        if not isinstance(stage_a,dict) or stage_a.get('m1b_policy') not in ('stage_a_diagnostic_continue','original_hard_stop'):
            raise ValueError('M1B_POLICY_BINDING')
        mode=stage_a['m1b_policy']
    if not gates['M1a']:
        return {'continue':False,'decision':'HARD_STOP_M1A','policy':mode,'m1b_diagnostic':False}
    if not gates['M1c']:
        return {'continue':False,'decision':'HARD_STOP_M1C','policy':mode,'m1b_diagnostic':False}
    if not gates['M1b']:
        if mode=='stage_a_diagnostic_continue':
            return {'continue':True,'decision':'M1B_DIAGNOSTIC_CONTINUE','policy':mode,'m1b_diagnostic':True}
        return {'continue':False,'decision':'HARD_STOP_M1B','policy':mode,'m1b_diagnostic':False}
    return {'continue':True,'decision':'M1_GATES_ACCEPTED','policy':mode,'m1b_diagnostic':False}
