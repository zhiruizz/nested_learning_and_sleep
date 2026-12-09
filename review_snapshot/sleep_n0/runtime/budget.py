"""Original budget arithmetic, separated from proof of real GPU measurement."""
import math
SLEEP=('generation_prefill','generation_decode','selection_backward','teacher_logits','KS','scoring','fold','archive_checkpoint_restore','mechanism_hooks')
JOB_ONLY=('load/nativefixture','diagnostics','ICL')

def number(x,name):
 if type(x) not in (int,float) or not math.isfinite(x) or x<0:raise ValueError('UNKNOWN_NONFINITE_WORK:'+name)
 return x

def assess(rows,elapsed,remaining_components,j3_components,measurement,fixture=False):
 number(elapsed,'elapsed')
 if elapsed>21600:raise ValueError('J2_ALLOCATION_EXHAUSTED')
 if measurement!='CUDA_SYNCHRONIZED' and not (fixture and measurement=='INJECTED_CPU_NOT_GPU'):raise ValueError('UNMEASURED_GPU_WORK')
 ids=set();totals={a:{'awake':0.,'sleep':0.} for a in ('Hope','Sleep','FakeSleep')};job_total=0.
 for r in rows:
  required=('call_id','arm','category','seconds','samples','tokens','steps','teacher_version','student_version','event','layer','level','trainable_parameters','slots','source_pin','input_pin')
  if any(k not in r for k in required):raise ValueError('MISSING_WORK_METADATA')
  if r['call_id'] in ids:raise ValueError('DUPLICATE_WORK_CALL')
  ids.add(r['call_id']);v=number(r['seconds'],'seconds');job_total+=v
  for k in ('samples','tokens','steps','trainable_parameters','slots'):
   if type(r[k])!=int or r[k]<0:raise ValueError('WORK_COUNT_TYPE:'+k)
  if r['category']=='awake':totals[r['arm']]['awake']+=v
  elif r['category'] in SLEEP:
   if r['arm'] in totals:totals[r['arm']]['sleep']+=v
  elif r['category'] not in JOB_ONLY:raise ValueError('UNKNOWN_WORK_CATEGORY')
 for arm in ('Sleep','FakeSleep'):
  if totals[arm]['awake']<=0:raise ValueError('MISSING_POSITIVE_AWAKE_DENOMINATOR')
  categories={r['category'] for r in rows if r['arm']==arm}
  if not set(SLEEP)<=categories:raise ValueError('MISSING_SLEEP_COMPONENT')
  if totals[arm]['sleep']>totals[arm]['awake']:raise ValueError('ORIGINAL_SLEEP_EXTRA_GPU_GT_AWAKE')
 def components(xs,label):
  if not isinstance(xs,dict) or not xs:raise ValueError('MISSING_WORK_COMPONENTS:'+label)
  if set(xs)!=set(SLEEP)|set(JOB_ONLY)|{'awake'}:raise ValueError('INCOMPLETE_PROJECTION_COMPONENTS:'+label)
  return sum(number(v,label+':'+k) for k,v in xs.items())
 remain=components(remaining_components,'remainingJ2');j3=components(j3_components,'J3')*15*8*1.5
 if remain>21600-elapsed:raise ValueError('PROJECTED_REMAINING_J2_EXCEEDS_ALLOCATION')
 if j3>172800:raise ValueError('ORIGINAL_J3_48H_PROJECTION')
 return {'totals':totals,'all_activity_seconds':job_total,'remaining_J2_seconds':21600-elapsed,'projected_remaining_J2_seconds':remain,'projected_J3_seconds':j3,'measurement':measurement,'actual_GPU_budget_qualified':not fixture,'allow_submit':False}

def measured_rows(native_rows):
 """Convert source-owned CUDA ledger records; unknown/failure never counts as zero."""
 out=[]
 for row in native_rows:
  if row.get('CUDA_status')!='MEASURED' or row.get('status')!='COMPLETED' or row.get('timing_error'):raise ValueError('UNMEASURED_GPU_WORK')
  seconds=number(row.get('CUDA_synchronized_seconds'),'CUDA_synchronized_seconds')
  if row.get('charged',True):out.append(row|{'seconds':seconds})
 return out

def bill_ks(result,completed_row):
 row=measured_rows([completed_row])[0]
 if row['category']!='KS':raise ValueError('WRONG_KS_MEASUREMENT_CATEGORY')
 return result|{'GPU_seconds':row['seconds'],'measurement_call_id':row['call_id']}
