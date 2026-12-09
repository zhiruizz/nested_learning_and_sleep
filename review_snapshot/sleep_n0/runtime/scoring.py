"""EOS-inclusive constrained scoring and original M1 diagnostics; no TEST handle."""
import math
from decimal import Decimal

def rank_classes(rows):
    if not rows:raise ValueError('NO_CANDIDATES')
    for r in rows:
        if not r.get('includes_EOS') or not r['logprobs'] or any(not math.isfinite(x) for x in r['logprobs']):raise ValueError('SCORING_SPAN')
    return sorted(rows,key=lambda r:(-sum(r['logprobs'])/len(r['logprobs']),-sum(r['logprobs']),r['class_id']))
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
