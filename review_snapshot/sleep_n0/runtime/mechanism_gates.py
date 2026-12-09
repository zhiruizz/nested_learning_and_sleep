"""Original M2/M3/M4 numerical rules, independent of trainer success flags."""
import statistics,math

def m2(records,version,old_raw_reads):
 if old_raw_reads!=0:raise ValueError('M2_OLD_RAW_SLEEP_READ')
 if any(r.get('source')!='generated' or r.get('route')!='current_student' or r.get('student_version')!=version for r in records):raise ValueError('M2_STALE_OR_NONSTUDENT')
 return {'current_samples':len(records),'old_raw_reads':0}
def m3(warm,cold_one,cold_two):
 if cold_one!=cold_two:raise ValueError('M3_COLD_PERSISTENT_REPLAY_MISMATCH')
 a=warm['accuracy'];b=cold_one['accuracy']
 if not (math.isfinite(a) and math.isfinite(b)) or not warm['predictions']:raise ValueError('M3_UNKNOWN_DENOMINATOR')
 if a<=b:raise ValueError('M3_HOPE_FAST_NOT_EXCLUSIVE_UNOBSERVABLE')
 return {'warm':a,'persistent_only':b,'drop':a-b,'scope':'validation_diagnostic_not_formal_TEST'}
def m4(preview_differences):
 if len(preview_differences)!=3 or any(not math.isfinite(x) for x in preview_differences):raise ValueError('M4_THREE_PREVIEWS_REQUIRED')
 s=statistics.stdev(preview_differences)
 if s<=.8:n=3
 elif s<=1.6:n=5
 elif s<=2.4:n=8
 else:raise ValueError('M4_PREVIEW_NOISE_EXCEEDS2_4PP')
 return {'preview_differences_pp':preview_differences,'sample_stdev_pp':s,'proposed_formal_order_count':n,'allow_submit':False}
