"""Executable same-allocation stages with required science-bound operation callbacks.
CPU injection tests call order/cleanup only. No source callback manufactures modelPASS.
"""
import os,pathlib,time,json
from functools import partial
from types import MappingProxyType
from .interfaces import UnconfiguredScience
from .identity import host_identity,device_identity
from .ledger import Ledger,pair_gap
from .scoring import m1,m1_action
from .io_boundary import write_new
from .task_boundary import plan as task_plan

REQUIRED=('load','attach_native','native_witness','checkpoint_cold_replay','wake_task','snapshot_roles','measure_M1','measure_T_reset','generate_prefill','generate_decode','selection_backward','teacher_logits','KS','score','fold','archive','hooks','diagnostics','ICL','continuation','cleanup','resource_guard','resource_probe','capture_common','restore_common','capture_arm','activity_metadata','remaining_work_projection','terminal_commit','baseline_flush','handoff_ready','bind_runtime','pre_fold_receiver_readout','event_readout','persist_arm_endpoint','paired_readout')

def validate_identity(env,host):return host_identity(env,host)
def bound_science(config):
    if config.get('production_prerequisites_state')!='SUPERVISOR_SIGNED':raise UnconfiguredScience('CLOSED_PRODUCTION_PREREQUISITES')
    for key in ('route_scope','mixed_estimator','event_list','production_gate','basis_content'):
        if config.get(key) in (None,'UNCONFIGURED'):raise UnconfiguredScience('MISSING_SCIENCE_BINDING:'+key)

def n0(context,ops):
    model=context.call('load/nativefixture','load')
    context.model=model
    context.call('load/nativefixture','attach_native',model)
    native=context.call('mechanism_hooks','native_witness',model)
    if not native.get('passed'):raise RuntimeError('N0_NATIVE_MECHANISM_FAILED')
    replay=context.call('archive_checkpoint_restore','checkpoint_cold_replay',model)
    if not replay.get('next_wake_bitwise'):raise RuntimeError('N0_COLD_REPLAY_FAILED')
    return {'phase':'N0','scope':context.scope,'native':native,'replay':replay}

def _m1_audit_scalar(value):
    # JSON float repr is round-trip; Decimal is preserved as an exact tagged string.
    from decimal import Decimal
    if isinstance(value,Decimal):return {'type':'Decimal','value':str(value)}
    return value

def persist_original_m1_readout(context,metrics,gates,roles):
    """Durably bind already-computed original T/S0 before the separate T_reset call."""
    import hashlib
    role_rows=metrics.get('role_readouts',{})
    if not role_rows:return None
    row=context.ledger.rows[-1]
    if row['ownership']!='measure_M1' or row['status']!='COMPLETED':raise ValueError('M1_AUDIT_ACTIVITY_REQUIRED')
    event={'preview_seed':row.get('preview_seed'),'task_index':row.get('task_index'),'arm':context.arm,'sender':roles['sender'],'event':roles['event']}
    token=hashlib.sha256(json.dumps(event,sort_keys=True,allow_nan=False).encode()).hexdigest()
    target=pathlib.Path(context.output)/('m1_original_readout_'+token+'.json')
    payload={'schema':'NLS_J2_REV1_ORIGINAL_M1_READOUT_PRE_TRESET_V1','scope':'same_task_local_validation_no_test','pins':dict(context.pins),'identity':event,'gates':dict(gates),'roles':role_rows,'T_reset':'NOT_YET_MEASURED'}
    write_new(target,payload)
    ref={'relative_path':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'byte_binding':'actual_emitted_file_bytes'}
    refs=getattr(context,'original_m1_readout_refs',{});refs[token]=ref;context.original_m1_readout_refs=refs
    return ref

def record_m1(context,metrics,gates,roles,output=None):
    """Serialize an already-completed result; never score, hash a model, or rerun m1."""
    action=None if gates is None else m1_action(gates,context.config.get('j2_rev1_stage_a'))
    original_action=None if gates is None else m1_action(gates)
    failed=action is not None and not action['continue']
    target=None
    try:
        import hashlib
        row=next((r for r in reversed(context.ledger.rows) if r.get('ownership')=='measure_M1' and r.get('arm')==context.arm and r.get('event')==context.event),None)
        if row is None or row['status']!='COMPLETED':raise ValueError('M1_AUDIT_ACTIVITY_REQUIRED')
        event={'preview_seed':row.get('preview_seed'),'task_index':row.get('task_index'),'arm':context.arm,'sender':roles['sender'],'event':roles['event']}
        if row['arm']!=context.arm or row['event']!=context.event or context.event!=roles['sender']:raise ValueError('M1_AUDIT_EVENT_IDENTITY')
        token=hashlib.sha256(json.dumps(event,sort_keys=True,allow_nan=False).encode()).hexdigest()
        outdir=pathlib.Path(context.output if output is None else output)
        target=outdir/('m1_audit_'+token+'.json')
        evaluated=gates is not None
        from .paired_readout import aggregate_rows
        role_rows=metrics.get('role_readouts',{})
        role_aggregates={name:aggregate_rows(values) for name,values in role_rows.items()} if role_rows else {}
        role_ref=None
        if role_rows:
            role_target=outdir/('paired_role_event_'+token+'.json')
            role_payload={'schema':'NLS_J2_REV1_ROLE_EVENT_READOUT_V1','scope':'same_task_local_validation_no_test','pins':dict(context.pins),'identity':event,'candidate_order':role_rows['T'][0]['candidate_order'],'roles':role_rows,'m1_gates':dict(gates) if evaluated else None,'m1_action':action,'original_m1_action':original_action}
            write_new(role_target,role_payload)
            role_ref={'relative_path':role_target.name,'sha256':hashlib.sha256(role_target.read_bytes()).hexdigest(),'byte_binding':'actual_emitted_file_bytes'}
            metrics['role_artifact_reference']=role_ref
        raw={'teacher':_m1_audit_scalar(metrics.get('teacher')) if evaluated else None,'s0':_m1_audit_scalar(metrics.get('s0')) if evaluated else None,'T_reset':_m1_audit_scalar(metrics.get('T_reset')) if evaluated else None,'peaks':{str(k):_m1_audit_scalar(v) for k,v in metrics['peaks'].items()} if evaluated else {str(k):None for k in (50,100,150,200)},'role_readout_aggregates':role_aggregates}
        record={'schema':'NLS_J2_REV1_STAGE_A_M1_DIAGNOSTIC_V1','pins':dict(context.pins),'allocation':{'job_id':context.identity.get('job_id') if context.device!='cpu' else None,'scope':'CPU_PRIMITIVE_FIXTURE_NO_ALLOCATION' if context.device=='cpu' else 'SAME_CHECKED_ALLOCATION'},'identity':event,'activity_call_id':row['call_id'],'scope':{'role':'val','candidates':'restricted_current10','classes':10,'candidate_span':'class_name_plus_exactly_one_EOS','ranking':'mean_logprob_then_total_then_class_id','teacher_role':'T_frozen_preD','teacher_control_role':'T_reset_only_sender_F_zero_preD','student_role':'S0'},'raw':raw,'gates':dict(gates) if evaluated else None,'m1_action':action,'original_m1_action':original_action,'evaluated':evaluated,'decision':action['decision'] if action else 'SKIPPED_UNOBSERVABLE_NOT_PASS','reason':metrics.get('reason') or (action['decision'] if action else 'LEGAL_ZERO_UNOBSERVABLE_NOT_PASS'),'legal_zero':metrics.get('legal_zero',False),'role_artifact_reference':role_ref,'original_pre_treset_reference':getattr(context,'original_m1_readout_refs',{}).get(token),'allow_submit':False,'scientific_gates':'HOLD'}
        write_new(target,record)
    except Exception as e:
        errors=getattr(context,'m1_audit_errors',[])
        errors.append({'type':type(e).__name__,'cause':str(e),'errno':getattr(e,'errno',None),'artifact':None if target is None else target.name,'primary_scientific_rejection_preserved':failed})
        context.m1_audit_errors=errors
        if not failed:raise RuntimeError('M1_AUDIT_WRITE_FAILED') from e

def record_r3_m1(context,metrics,gates,action,roles):
    """Persist raw four-role R3 M1 readouts without Stage-A diagnostic override."""
    row=next((r for r in reversed(context.ledger.rows)
              if r.get('ownership')=='measure_M1' and r.get('arm')==context.arm and r.get('status')=='COMPLETED'),None)
    if row is None or context.arm not in ('Sleep','FakeSleep') or context.event!=0:
        raise ValueError('R3_M1_ACTIVITY_BINDING')
    from .paired_readout import aggregate_rows
    import hashlib
    identity={'run_id':context.pins['run_id'],'source_pin':context.pins['source_pin'],
              'task_index':row.get('task_index'),'preview_seed':row.get('preview_seed'),
              'arm':context.arm,'joint_event':roles['event']}
    token=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    roles_rows=metrics.get('role_readouts',{})
    aggregates={name:aggregate_rows(values) for name,values in roles_rows.items()}
    state_hashes={name:context.ops['restore_common'].__nls_owner__.backend.state_hash(model.state_dict())
                  for name,model in roles.items() if name in ('T_preD','T','T_reset','S0')}
    record={'schema':'NLS_R3_JF_V1_M1_FOUR_ROLE_READOUT','identity':identity,
            'activity_call_id':row['call_id'],'role_scope':{'T_preD':'pre-D independent diagnostic','T':'same-D joint teacher','T_reset':'same-D all-F-zero','S0':'T_reset with only level-3 zero R enabled'},
            'role_state_sha256':state_hashes,'raw_accuracy':{k:metrics.get(k) for k in ('T_preD_accuracy','teacher','T_reset_accuracy','s0')},
            'raw_peaks':metrics.get('peaks'),'per_item_aggregates':aggregates,
            'gates':gates,'action':action,'original_M1_action':action,
            'scoring_source':metrics.get('scoring_source'),'fixture_gate_values_not_science':metrics.get('scoring_source')=='CPU_SYNTHETIC_CONTROL_ONLY',
            'allow_submit':False,'scientific_gates':'HOLD'}
    path=context.output/('m1_r3_joint_'+context.arm+'.json');write_new(path,record)
    return {'relative_path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'byte_binding':'actual_emitted_file_bytes'}

def n1_r3(context,ops):
    """Captured R3 one-joint-event path; shares production callbacks and wrapper."""
    from .scoring import m1,m1_action
    from .paired_readout import aggregate_rows
    owner=getattr(ops['restore_common'],'__nls_owner__',None)
    if owner is None or not getattr(owner,'r3_mode',False):raise ValueError('R3_CAPTURED_OPERATIONS_REQUIRED')
    results=[];common=context.call('archive_checkpoint_restore','capture_common',context.model)
    pair_proofs=[];arm_snapshots=[];role_event_rows=[];endpoint_rows={}
    for arm in ('Hope','Sleep','FakeSleep'):
        context.arm=arm
        proof=context.call('archive_checkpoint_restore','restore_common',context.model,common,arm)
        if not proof.get('initial_sha') or not proof.get('ordered_stream_sha'):raise ValueError('MISSING_ARM_INITIAL_STREAM_PROOF')
        pair_proofs.append(proof)
        wake=context.call('awake','wake_task',context.model,arm)
        event_results=[]
        if arm=='Hope':
            context.call('fold','baseline_flush',context.model,arm)
            ks={'tokens':0,'steps':0,'GPU_seconds':None,'status':'HOPE_P_ONLY_FLUSH_NO_SLEEP_EVENT'}
        else:
            context.event=0
            roles=context.call('mechanism_hooks','snapshot_roles',context.model,arm,0)
            metrics=context.call('scoring','measure_M1',roles)
            if metrics.get('legal_zero') and metrics.get('reason')=='F_ZERO_UNOBSERVABLE':
                action={'continue':None,'decision':'UNOBSERVABLE_NOT_PASS','policy':'original_hard_stop'}
                ref=record_r3_m1(context,metrics,None,action,roles)
                roles['unobservable']=True
                ks={'tokens':0,'steps':0,'GPU_seconds':None,'status':'SKIPPED_LEGAL_ZERO_NOT_PASS'}
                role_event={'arm':arm,'sender':3,'status':'SKIPPED_LEGAL_ZERO_NOT_PASS','M1_action':action,'original_m1_action':action,'readout_archive':ref}
                context.call('fold','fold',roles)
            else:
                gates=m1(metrics['teacher'],metrics['s0'],metrics['peaks'],10)
                action=m1_action(gates)
                original_action=m1_action(gates)
                ref=record_r3_m1(context,metrics,gates,action,roles)
                if not action['continue']:raise RuntimeError('N1_M1_UNOBSERVABLE_OR_FAILED')
                prefixes=context.call('generation_prefill','generate_prefill',roles)
                generated=context.call('generation_decode','generate_decode',roles,prefixes)
                selected=context.call('selection_backward','selection_backward',roles,generated)
                logits=context.call('teacher_logits','teacher_logits',roles,selected)
                ks=context.call('KS','KS',roles,selected,logits)
                receiver=context.call('paired_readout','pre_fold_receiver_readout',roles)
                role_event={'arm':arm,'sender':3,'status':'SCORED','roles':{'T':metrics['role_readouts']['T'],'T_reset':metrics['role_readouts']['T_reset'],'S0':metrics['role_readouts']['S0'],'trained_receiver_pre_fold':receiver['per_item_scores']},'M1_action':action,'original_m1_action':original_action,'readout_archive':ref}
                role_event['readout_archive']=context.call('paired_readout','event_readout',role_event)
                fold=context.call('fold','fold',roles)
                route=owner.route.finish()
                write_new(context.output/('r3_joint_route_'+arm+'.json'),route)
                if fold.get('joint_commit') is not True:raise ValueError('R3_JOINT_COMMIT_RECEIPT')
            compact={k:v for k,v in metrics.items() if k!='role_readouts'}
            if 'role_readouts' in metrics:compact['role_readout_aggregates']={k:aggregate_rows(v) for k,v in metrics['role_readouts'].items()}
            event_results.append({'event_id':'joint','sender':3,'M1':compact,'M1_action':action,'original_m1_action':action,'KS':ks})
            role_event_rows.append(role_event)
        context.event=None
        scored=context.call('scoring','score',context.model,arm)
        context.call('archive_checkpoint_restore','archive',context.model,arm)
        hooks=context.call('mechanism_hooks','hooks',context.model,arm)
        diag=context.call('diagnostics','diagnostics',context.model,arm)
        snapshot=context.call('archive_checkpoint_restore','capture_arm',context.model,arm)
        from .pairing import require_owned_arm
        require_owned_arm(snapshot,arm_snapshots);arm_snapshots.append(snapshot)
        endpoint_rows[arm]=scored['per_item_scores']
        endpoint_archive=context.call('paired_readout','persist_arm_endpoint',arm,scored['per_item_scores'],endpoint_rows)
        score_summary={k:v for k,v in scored.items() if k not in ('per_item_scores','predictions')}
        score_summary['paired_item_aggregate']=aggregate_rows(scored['per_item_scores']);score_summary['paired_item_archive']=endpoint_archive
        results.append({'arm':arm,'events':event_results,'awake':wake,'KS':ks,'score':score_summary,'hooks':hooks,'diagnostics':diag})
    if len({p['initial_sha'] for p in pair_proofs})!=1 or len({p['ordered_stream_sha'] for p in pair_proofs})!=1:raise ValueError('ARM_INITIAL_STREAM_MISMATCH')
    sleep,fake=results[1]['KS'],results[2]['KS']
    for field in ('tokens','steps'):
        if not sleep[field] or not fake[field] or pair_gap(sleep[field],fake[field])>.05:raise RuntimeError('R3_ORIGINAL_PAIR_BUDGET_FAILED:'+field)
    paired=context.call('paired_readout','paired_readout',{'endpoints':endpoint_rows,'events':role_event_rows})
    context.call('ICL','ICL',context.model)
    return {'phase':'N1_R3_JF_V1','scope':'CPU_SYNTHETIC_FIXTURE_NOT_PRODUCTION' if context.device=='cpu' else 'same_checked_allocation_R3_candidate','arms':results,'paired_readout':paired,'GPU_seconds':None if context.device=='cpu' else sum(r['CUDA_synchronized_seconds'] for r in context.ledger.rows if r['CUDA_synchronized_seconds'] is not None),'M2_access_audit':owner.m2_event_receipts,'joint_event_per_sleep_arm':True,'hope_p_only_flush':True,'allow_submit':False,'scientific_gates':'HOLD'}

def n1(context,ops):
    if getattr(getattr(ops.get('restore_common'),'__nls_owner__',None),'r3_mode',False):return n1_r3(context,ops)
    results=[];common=context.call('archive_checkpoint_restore','capture_common',context.model);pair_proofs=[];arm_snapshots=[];role_event_rows=[];endpoint_rows={}
    # Frozen subset is 1 preview order x 1 task x 3 training arms. Never add ICL as arm.
    for arm in ('Hope','Sleep','FakeSleep'):
        context.arm=arm
        proof=context.call('archive_checkpoint_restore','restore_common',context.model,common,arm)
        if not proof.get('initial_sha') or not proof.get('ordered_stream_sha'):raise ValueError('MISSING_ARM_INITIAL_STREAM_PROOF')
        pair_proofs.append(proof)
        wake=context.call('awake','wake_task',context.model,arm)
        event_results=[]
        if arm!='Hope':
            # Sealed ascending boundary. Route/reward policies remain explicit callbacks.
            for sender in task_plan(0)['ascending_events']:
                context.event=sender
                roles=context.call('mechanism_hooks','snapshot_roles',context.model,arm,sender)
                metrics=context.call('scoring','measure_M1',roles)
                if metrics.get('legal_zero') and metrics.get('reason')=='F_ZERO_UNOBSERVABLE':
                    record_m1(context,metrics,None,roles)
                    ks={'tokens':0,'steps':0,'GPU_seconds':0. if context.device!='cpu' else None,'status':'SKIPPED_LEGAL_ZERO_NOT_SCIENCE_PASS'}
                    role_event={'arm':arm,'sender':sender,'status':'SKIPPED_LEGAL_ZERO_NOT_PASS'}
                else:
                    if metrics.get('legal_zero') and metrics.get('reason')!='NATURAL_D_ZERO':raise ValueError('UNAPPROVED_ZERO_REASON')
                    # D==0 is legal and still uses ordinary M1/consolidation.
                    gates=m1(metrics['teacher'],metrics['s0'],metrics['peaks'],10)
                    action=m1_action(gates,context.config.get('j2_rev1_stage_a'))
                    original_action=m1_action(gates)
                    if action['continue']:
                        readout_meta=context.ops['activity_metadata']('persist_original_m1_readout',(metrics,gates,roles))
                        context.measured('paired_readout','persist_original_m1_readout',partial(persist_original_m1_readout,context,metrics,gates,roles),metadata=readout_meta)
                        reset=context.call('paired_readout','measure_T_reset',roles)
                        metrics['T_reset']=reset['accuracy']
                        metrics['T_reset_scope']=reset['scope']
                        metrics['role_readouts']['T_reset']=reset['per_item_scores']
                    record_m1(context,metrics,gates,roles)
                    if not action['continue']:raise RuntimeError('N1_M1_UNOBSERVABLE_OR_FAILED')
                    prefixes=context.call('generation_prefill','generate_prefill',roles)
                    generated=context.call('generation_decode','generate_decode',roles,prefixes)
                    selected=context.call('selection_backward','selection_backward',roles,generated)
                    logits=context.call('teacher_logits','teacher_logits',roles,selected)
                    ks=context.call('KS','KS',roles,selected,logits)
                    receiver=context.call('paired_readout','pre_fold_receiver_readout',roles)
                    role_event={'arm':arm,'sender':sender,'status':'SCORED','roles':{'T':metrics['role_readouts']['T'],'T_reset':metrics['role_readouts']['T_reset'],'S0':metrics['role_readouts']['S0'],'trained_receiver_pre_fold':receiver['per_item_scores']},'M1_action':action,'original_m1_action':original_action,'readout_archive':metrics.get('role_artifact_reference')}
                    role_event['readout_archive']=context.call('paired_readout','event_readout',role_event)
                context.call('fold','fold',roles)
                compact_metrics={k:v for k,v in metrics.items() if k not in ('role_readouts',)}
                if 'role_readouts' in metrics:
                    from .paired_readout import aggregate_rows
                    compact_metrics['role_readout_aggregates']={k:aggregate_rows(v) for k,v in metrics['role_readouts'].items()}
                event_results.append({'sender':sender,'M1':compact_metrics,'M1_action':role_event.get('M1_action'),'original_m1_action':role_event.get('original_m1_action'),'KS':ks})
                role_event_rows.append(role_event)
            context.event=3
            context.call('fold','terminal_commit',context.model,arm)
            ks={'tokens':sum(e['KS']['tokens'] for e in event_results),'steps':sum(e['KS']['steps'] for e in event_results),'GPU_seconds':None if context.device=='cpu' else sum(e['KS']['GPU_seconds'] for e in event_results)}
        else:
            context.call('fold','baseline_flush',context.model,arm)
            ks={'tokens':0,'steps':0,'GPU_seconds':None}
        context.event=None
        scored=context.call('scoring','score',context.model,arm)
        context.call('archive_checkpoint_restore','archive',context.model,arm)
        hooks=context.call('mechanism_hooks','hooks',context.model,arm)
        diag=context.call('diagnostics','diagnostics',context.model,arm)
        snapshot=context.call('archive_checkpoint_restore','capture_arm',context.model,arm)
        from .pairing import require_owned_arm
        require_owned_arm(snapshot,arm_snapshots);arm_snapshots.append(snapshot)
        from .paired_readout import aggregate_rows
        endpoint_rows[arm]=scored['per_item_scores']
        endpoint_archive=context.call('paired_readout','persist_arm_endpoint',arm,scored['per_item_scores'],endpoint_rows)
        score_summary={k:v for k,v in scored.items() if k not in ('per_item_scores','predictions')}
        score_summary['paired_item_aggregate']=aggregate_rows(scored['per_item_scores'])
        score_summary['paired_item_archive']=endpoint_archive
        results.append({'arm':arm,'events':event_results,'awake':wake,'KS':ks,'score':score_summary,'hooks':hooks,'diagnostics':diag})
    if len({p['initial_sha'] for p in pair_proofs})!=1 or len({p['ordered_stream_sha'] for p in pair_proofs})!=1:raise ValueError('ARM_INITIAL_STREAM_MISMATCH')
    sleep,fake=results[1]['KS'],results[2]['KS']
    for field in ('tokens','steps'):
        if pair_gap(sleep[field],fake[field])>.05:raise RuntimeError('ORIGINAL_PAIR_BUDGET_FAILED:'+field)
    if context.device!='cpu':
        # Actual, synchronized per-category seconds required; no null or J1 substitute.
        for result in results:
            if result['arm']!='Hope' and result['KS']['GPU_seconds'] is None:raise RuntimeError('MISSING_MEASURED_GPU_BUDGET')
            if result['arm']!='Hope' and result['KS']['GPU_seconds']>result['awake']['GPU_seconds']:raise RuntimeError('EXTRA_GPU_TO_AWAKE_GT1')
    paired=context.call('paired_readout','paired_readout',{'endpoints':endpoint_rows,'events':role_event_rows})
    context.call('ICL','ICL',context.model)
    return {'phase':'N1','scope':context.scope,'arms':results,'paired_readout':paired,'GPU_seconds':None if context.device=='cpu' else sum(r['CUDA_synchronized_seconds'] for r in context.ledger.rows if r['CUDA_synchronized_seconds'] is not None)}

def execute_diagnostic_slice(config,ops,pins,identity,output,device='cpu',fixture=False,max_ks_updates=2,d1_capture=None):
    """Run the single authorized N0/Sleep-sender-0 partial diagnostic; never Stage A."""
    if device=='cpu' and not fixture:raise ValueError('CPU_IS_ONLY_AN_INJECTED_FIXTURE')
    if not 1<=max_ks_updates<=2:raise ValueError('DIAGNOSTIC_KS_LIMIT')
    if set(ops)-set(REQUIRED)-({'fixture_policy_rows'} if fixture else set()):raise UnconfiguredScience('UNKNOWN_BOUND_OPERATIONS')
    if set(REQUIRED)-set(ops):raise UnconfiguredScience('MISSING_BOUND_OPERATIONS:'+','.join(sorted(set(REQUIRED)-set(ops))))
    if not fixture:bound_science(config)
    output=pathlib.Path(output);output.mkdir(parents=True,exist_ok=False)
    c=Context(ops,pins,identity,config,output,device)
    c.scope='CPU_INJECTED_DIAGNOSTIC_FIXTURE_ONLY' if fixture else 'SAME_CHECKED_ALLOCATION_PARTIAL_DIAGNOSTIC'
    restore_d1_profiler=None
    if d1_capture is not None:
        bind_callback=ops.get('bind_runtime')
        bind_owner=getattr(bind_callback,'__nls_owner__',getattr(bind_callback,'__self__',None))
        if bind_owner is None:raise ValueError('D1_CAPTURE_CALLBACK_OWNER')
        from .d1a_capture import install_context_measured_profiler
        c.d1_profile_runner=d1_capture['runner']
        owner=bind_owner
        owner.profile_phase_runner=d1_capture['runner']
        restore_d1_profiler=install_context_measured_profiler(Context,
            process_binding=d1_capture['process_binding'],device_binding=d1_capture['device_binding'],
            output_dir=pathlib.Path(d1_capture['output_dir']),phase_runner=d1_capture['runner'],
            cpu_fixture=fixture)
    phase='N0';first=None;cleanup_ok=False;progress={'phase':'N0','status':'NOT_REACHED'};code=2
    try:
        ops['bind_runtime'](c)
        n0_result=n0(c,ops);progress={'phase':'N0','status':'PASSED_ENGINEERING_WITNESSES','result':n0_result}
        phase='N1_DIAGNOSTIC';common=c.call('archive_checkpoint_restore','capture_common',c.model);c.arm='Sleep'
        proof=c.call('archive_checkpoint_restore','restore_common',c.model,common,'Sleep')
        if not proof.get('initial_sha') or not proof.get('ordered_stream_sha'):raise ValueError('MISSING_ARM_INITIAL_STREAM_PROOF')
        wake=c.call('awake','wake_task',c.model,'Sleep');c.event=0
        roles=c.call('mechanism_hooks','snapshot_roles',c.model,'Sleep',0)
        metrics=c.call('scoring','measure_M1',roles)
        if metrics.get('legal_zero') and metrics.get('reason')=='F_ZERO_UNOBSERVABLE':
            record_m1(c,metrics,None,roles)
            progress={'phase':'N1_DIAGNOSTIC','status':'LEGAL_ZERO_SKIPPED_NOT_PASS','arm':'Sleep','task_index':0,'preview_seed':91241,'sender':0,'wake':wake,'M1':{'reason':'F_ZERO_UNOBSERVABLE','evaluated':False},'KS':{'steps':0,'status':'NOT_RUN'}}
            code=0
        else:
            if metrics.get('legal_zero') and metrics.get('reason')!='NATURAL_D_ZERO':raise ValueError('UNAPPROVED_ZERO_REASON')
            gates=m1(metrics['teacher'],metrics['s0'],metrics['peaks'],10)
            action=m1_action(gates,config.get('j2_rev1_stage_a'));original_action=m1_action(gates)
            if action['continue']:
                readout_meta=ops['activity_metadata']('persist_original_m1_readout',(metrics,gates,roles))
                c.measured('paired_readout','persist_original_m1_readout',partial(persist_original_m1_readout,c,metrics,gates,roles),metadata=readout_meta)
                reset=c.call('paired_readout','measure_T_reset',roles);metrics['T_reset']=reset['accuracy'];metrics['T_reset_scope']=reset['scope'];metrics['role_readouts']['T_reset']=reset['per_item_scores']
            record_m1(c,metrics,gates,roles)
            progress={'phase':'N1_DIAGNOSTIC','status':'M1_RECORDED','arm':'Sleep','task_index':0,'preview_seed':91241,'sender':0,'wake':wake,'M1':{'gates':gates,'action':action,'original_action':original_action,'T_reset_scope':metrics.get('T_reset_scope')},'KS':{'steps':0,'status':'NOT_RUN'}}
            if not action['continue']:raise RuntimeError('N1_M1_UNOBSERVABLE_OR_FAILED')
            prefixes=c.call('generation_prefill','generate_prefill',roles)
            generated=c.call('generation_decode','generate_decode',roles,prefixes)
            selected=c.call('selection_backward','selection_backward',roles,generated)
            logits=c.call('teacher_logits','teacher_logits',roles,selected)
            ops_owner=getattr(ops['KS'],'__nls_owner__',getattr(ops['KS'],'__self__',None))
            if ops_owner is not None and getattr(ops_owner,'diagnostic_mode',False) is not True:raise ValueError('DIAGNOSTIC_CALLBACK_MODE_NOT_BOUND')
            if ops_owner is not None and getattr(ops_owner,'diagnostic_update_limit',None)!=max_ks_updates:raise ValueError('DIAGNOSTIC_KS_LIMIT_CALLBACK_MISMATCH')
            ks=c.call('KS','KS',roles,selected,logits)
            if ks.get('steps')!=max_ks_updates or ks.get('planned_steps',0)<max_ks_updates or ks.get('partial_diagnostic') is not True:raise ValueError('DIAGNOSTIC_KS_PARTIAL_BOUNDARY')
            receiver=c.call('paired_readout','pre_fold_receiver_readout',roles)
            role_event={'arm':'Sleep','sender':0,'status':'SCORED','roles':{'T':metrics['role_readouts']['T'],'T_reset':metrics['role_readouts']['T_reset'],'S0':metrics['role_readouts']['S0'],'trained_receiver_pre_fold':receiver['per_item_scores']},'M1_action':action,'original_m1_action':original_action,'readout_archive':metrics.get('role_artifact_reference')}
            role_event['readout_archive']=c.call('paired_readout','event_readout',role_event)
            if not getattr(ops_owner,'active_cold_done',False):raise ValueError('DIAGNOSTIC_ACTIVE_R_COLD_REPLAY_NOT_REACHED')
            if hasattr(ops_owner.backend,'assert_frozen_base'):ops_owner.backend.assert_frozen_base()
            progress={'phase':'N1_DIAGNOSTIC','status':'PARTIAL_SLICE_COMPLETED','arm':'Sleep','task_index':0,'preview_seed':91241,'sender':0,'wake':wake,'M1':{'gates':gates,'action':action,'original_action':original_action,'T_reset_scope':metrics.get('T_reset_scope')},'generation':{'teacher_draws':len(generated),'selected':len(selected)},'KS':ks,'active_R_cold_replay':True,'paired_event_readout':role_event['readout_archive'],'S0_definition':'student snapshot from transaction.prepare after prospective D; sender F path off; next receiver enabled; before KS','T_definition':'pre-D teacher','T_reset_definition':'separate pre-D teacher clone with sender F zeroed only'}
            code=0
    except BaseException as exc:
        from .job_lifecycle import safe_exception_fields
        first=safe_exception_fields(exc,fallback='DIAGNOSTIC_SLICE_FAILED')
        first['phase']='N0' if phase=='N0' else 'N1'
        code=2
    finally:
        try:ops['cleanup'](c.model,first);cleanup_ok=True
        except BaseException as exc:
            from .job_lifecycle import safe_exception_fields
            cleanup=safe_exception_fields(exc,fallback='DIAGNOSTIC_CLEANUP_FAILED')
            if first is None:first={'type':cleanup['type'],'cause':cleanup['cause'],'phase':'cleanup'}
            else:first=first|{'cleanup_errors':[{'stage':'cleanup','type':cleanup['type'],'cause':cleanup['cause']} ]}
            code=2
        completion=('PARTIAL_SLICE_COMPLETED' if progress.get('status')=='PARTIAL_SLICE_COMPLETED' and code==0 else
                    'LEGAL_ZERO_SKIPPED_NOT_PASS' if progress.get('status')=='LEGAL_ZERO_SKIPPED_NOT_PASS' and code==0 else
                    'FAILED_PARTIAL_SLICE')
        result={'schema':'NLS_JOB100_PARTIAL_DIAGNOSTIC_TERMINAL_V1','scope':'CPU_SYNTHETIC_FIXTURE_NOT_GPU' if fixture else 'ONE_FRESH_CHECKED_ALLOCATION','pins':dict(c.pins),'identity':{'job_id':identity.get('job_id') if not fixture else None,'host':identity.get('host') if not fixture else 'CPU_FIXTURE','device':identity.get('device') if not fixture else 'cpu'},'completed_stages':[{'phase':'N0','completed':progress.get('phase')!='N0' or progress.get('status') not in ('NOT_REACHED',)},progress],'diagnostic_boundary':{'arm':'Sleep','task_index':0,'preview_seed':91241,'sender':0,'max_KS_updates':max_ks_updates,'stage_A_driver_invoked':False,'j2_remainder_invoked':False,'job100_resume':False,'formal_test_access':False,'J3_released':False},'ledger':c.ledger.rows,'cleanup_ok':cleanup_ok,'actual_exit':code,'first_cause':first,'diagnostic_completion':completion,'full_cycle_completed':False,'full_cycle_eligibility':'NOT_ESTABLISHED','effect_interpretation':'ENGINEERING_DIAGNOSTIC_ONLY','scientific_gates':'HOLD','allow_submit':False,'no_successor_on_failure':code!=0}
        write_new(output/'diagnostic_slice.json',result)
        write_new(output/'terminal.json',result)
        if restore_d1_profiler is not None:restore_d1_profiler()
    return result,code

class Context:
    def __init__(self,ops,pins,identity,config,output,device):
        required=('run_id','source_pin','spec_pin','input_pin','owner_pin')
        if any(type(pins.get(k)) is not str or not pins[k] for k in required):raise ValueError('MISSING_CONTEXT_PIN')
        expected=config.get('expected_pins',pins)
        if any(pins[k]!=expected.get(k) for k in required):raise ValueError('CONTEXT_PIN_MISMATCH')
        self.pins=MappingProxyType({k:pins[k] for k in required})
        self.ops=ops;self.identity=identity;self.config=config;self.output=pathlib.Path(output);self.device=device
        self.cleanup_completed=False
        self.scope='CPU_INJECTED_ORCHESTRATION_ONLY' if device=='cpu' else 'REAL_MODEL_PENDING_INDEPENDENT_VERIFICATION'
        self.ledger=Ledger(dict(self.pins),identity.get('allocation_started'));self.arm=None;self.event=None;self.model=None;self.calls=[];self.counter=0
    def measured(self,category,name,fn,args=(),metadata=None,container=False):
        self.counter+=1;self.calls.append(name)
        info=self.ops['activity_metadata'](name,args) if metadata is None else metadata
        if any(k in info and info[k]!=v for k,v in self.pins.items()):raise ValueError('ACTIVITY_PIN_MISMATCH')
        info=info|dict(self.pins)|{'arm':self.arm,'event':self.event,'call_id':str(self.counter)+':'+name,'ownership':name,'charged':not container}
        start=len(self.ledger.rows)
        with self.ledger.activity(category,info,self.device):
            result=fn(*args)
            finished=self.ops['activity_metadata'](name,args) if metadata is None else metadata
            if any(k in finished and finished[k]!=v for k,v in self.pins.items()):raise ValueError('ACTIVITY_PIN_MISMATCH')
            info.update({k:v for k,v in finished.items() if k not in ('arm','event','call_id','ownership','charged')})
            info['arm']=self.arm;info['event']=self.event
            if self.event is None or self.event==3:info['teacher_version']=None
        row=self.ledger.rows[-1]
        if self.device!='cpu':
            from .budget import measured_rows
            measured_rows([row]) # unknown or failed timing never becomes0
        if container and not any(r.get('charged',True) for r in self.ledger.rows[start:-1]):raise ValueError('UNCOVERED_CONTAINER_WORK:'+name)
        self.ops['resource_guard'](self.ledger.total_elapsed(),self.identity)
        return result
    def profile_phase(self,phase,fn):
        runner=getattr(self,'d1_profile_runner',None)
        return runner(phase,fn) if runner is not None else fn()
    def call(self,category,name,*args):
        start=len(self.ledger.rows)
        result=self.measured(category,name,self.ops[name],args,container=name in ('KS','continuation') or name=='wake_task' and getattr(self.ops['wake_task'],'__awake_leaf_container__',False))
        if name in ('KS','wake_task') and self.device!='cpu':
            from .budget import measured_rows
            rows=[r for r in measured_rows(self.ledger.rows[start:]) if r['category']==('KS' if name=='KS' else 'awake')]
            if not rows:raise ValueError('MISSING_MEASURED_'+name.upper()+'_WORK')
            result=result|{'GPU_seconds':sum(r['seconds'] for r in rows)}
        return result

def _original_m1_gate_summary(n1_result):
    if not isinstance(n1_result,dict):
        return {'policy':'original_hard_stop','status':'NOT_EVALUATED','evaluated_events':0,'hard_stop_events':0,'unobservable_events':0}
    actions=[]
    for arm in n1_result.get('arms',[]):
        for event in arm.get('events',[]):
            if 'original_m1_action' in event:
                actions.append(event['original_m1_action'])
    hard=sum(1 for a in actions if isinstance(a,dict) and a.get('continue') is False)
    unknown=sum(1 for a in actions if not isinstance(a,dict) or a.get('continue') is None)
    status='FAIL' if hard else ('NOT_PASS_UNOBSERVABLE' if unknown else 'PASS')
    return {'policy':'original_hard_stop','status':status,'evaluated_events':len(actions),'hard_stop_events':hard,'unobservable_events':unknown,'decisions':[a.get('decision') if isinstance(a,dict) else 'NOT_EVALUATED' for a in actions]}

def _stage_a_budget_r2(context,ops,stages,fixture):
    from .budget import SLEEP,JOB_ONLY,assess,measured_rows
    import hashlib
    original_categories=set(SLEEP)|set(JOB_ONLY)|{'awake'}
    exploratory_categories={'paired_readout'}
    charged=[r for r in context.ledger.rows if r.get('charged',True)]
    unknown=sorted({r.get('category') for r in charged}-original_categories-exploratory_categories)
    if unknown:raise ValueError('UNKNOWN_STAGE_A_WORK_CATEGORY:'+','.join(str(x) for x in unknown))
    if fixture:
        if 'fixture_policy_rows' not in ops:raise ValueError('MISSING_CPU_FIXTURE_BUDGET_POLICY')
        timed=ops['fixture_policy_rows']([r|{'seconds':r['host_seconds']} for r in charged])
        measurement='INJECTED_CPU_NOT_GPU'
    else:
        # Validate timing for original and exploratory CUDA leaves; unknown never means zero.
        timed=measured_rows(charged)
        measurement='CUDA_SYNCHRONIZED'
    original=[r for r in timed if r['category'] in original_categories]
    exploratory=[r for r in timed if r['category'] in exploratory_categories]
    projections=ops['remaining_work_projection'](stages)
    elapsed=context.ledger.total_elapsed()
    cat_counts=lambda rows:{k:sum(1 for r in rows if r['category']==k) for k in sorted({r['category'] for r in rows})}
    digest=lambda rows:hashlib.sha256('\n'.join(sorted(r['call_id'] for r in rows)).encode()).hexdigest()
    host_total=lambda rows:sum(float(r.get('host_seconds') or 0.) for r in rows)
    seconds_total=lambda rows:sum(float(r['seconds']) for r in rows)
    extra_cuda=None if fixture else seconds_total(exploratory)
    input_record={'charged_row_count':len(original),'category_counts':cat_counts(original),'call_ids_sha256':digest(original),'assessor_seconds':seconds_total(original),'host_seconds':host_total(original),'measurement':measurement}
    exploratory_record={'category':'paired_readout','charged_row_count':len(exploratory),'category_counts':cat_counts(exploratory),'call_ids_sha256':digest(exploratory),'host_seconds':host_total(exploratory),'cuda_synchronized_seconds':extra_cuda,'fixture_policy_seconds':seconds_total(exploratory) if fixture else None,'included_in_allocation_elapsed':True,'separate_from_original_budget_predicate':True}
    total_record={'charged_row_count':len(timed),'host_seconds':host_total(timed),'assessor_seconds_all_leaves':seconds_total(timed),'cuda_synchronized_seconds_all_leaves':None if fixture else seconds_total(timed),'allocation_elapsed_seconds':elapsed,'measurement':measurement}
    try:
        result=assess(original,elapsed,projections['remaining_J2_components'],projections['J3_components'],measurement,fixture)
        gate={'status':'PASS','result':result}
        error=None
    except Exception as e:
        gate={'status':'FAIL','first_cause':{'type':type(e).__name__,'cause':str(e)}}
        error=e
    record={'phase':'stage_a_budget','scope':'ORIGINAL_PREDICATE_ON_ORIGINAL_ROWS_PLUS_SEPARATE_EXPLORATORY_COST','original_budget_gate':gate,'original_budget_input':input_record,'exploratory_overhead':exploratory_record,'all_charged_leaves':total_record,'projection':projections,'allow_submit':False,'scientific_gates':'HOLD'}
    return record,error

def _stage_a_budget_r3(context,ops,stages,fixture):
    """R3's separate full-U gate; the frozen R2 ratio assessor stays untouched."""
    from .budget import JOB_ONLY,SLEEP,measured_rows
    from .r3_budget import ARMS,assess_r3
    import hashlib,json
    charged=[r for r in context.ledger.rows if r.get('charged',True)]
    if fixture:
        if 'fixture_policy_rows' not in ops:raise ValueError('MISSING_CPU_FIXTURE_BUDGET_POLICY')
        timed=ops['fixture_policy_rows']([r|{'seconds':r['host_seconds']} for r in charged])
        measurement='INJECTED_CPU_NOT_GPU'
    else:
        timed=measured_rows(charged)
        measurement='CUDA_SYNCHRONIZED'
    categories=set(SLEEP)|set(JOB_ONLY)|{'awake','paired_readout'}
    unknown=sorted({r.get('category') for r in timed}-categories)
    if unknown:raise ValueError('UNKNOWN_R3_STAGE_A_WORK_CATEGORY:'+','.join(str(x) for x in unknown))
    projections=ops['remaining_work_projection'](stages)
    owner=getattr(ops.get('score'),'__nls_owner__',None)
    raw_envelopes={} if owner is None else getattr(owner,'score_envelope_records',{})
    envelope=None
    if not fixture and isinstance(raw_envelopes,dict):
        identity=context.identity
        allocation_key=hashlib.sha256(json.dumps(
            [identity.get('job_id'),identity.get('gpu_uuid'),identity.get('allocation_started')],
            separators=(',',':'),allow_nan=False).encode()).hexdigest()
        scorer_sha=hashlib.sha256(owner.data['runtime/native_backend.py']).hexdigest()
        arms={}
        for arm in ARMS:
            source=raw_envelopes.get(arm)
            if isinstance(source,dict):
                arms[arm]={}
                for count,record in source.items():
                    arms[arm][count]=record|{
                        'source_pin':context.pins['source_pin'],
                        'input_pin':context.pins['input_pin'],
                        'allocation_key':allocation_key,
                        'scorer_source_sha256':scorer_sha,
                    }
        envelope={'schema':'NLS_R3_SCORING_ENVELOPE_V1','scope':'BOUND_TRAIN_VAL_ONLY',
                  'same_scorer':True,'same_allocation':True,'formal_TEST_access':False,
                  'source_pin':context.pins['source_pin'],'input_pin':context.pins['input_pin'],
                  'allocation_key':allocation_key,'scorer_source_sha256':scorer_sha,'arms':arms}
    samples=[] if owner is None else getattr(owner,'r3_resource_samples',[])
    peak_summary=None if owner is None else getattr(owner,'r3_peak_summary',lambda:None)()
    from .r3_peak import budget_resource_fields,activity_interval_union
    resources=budget_resource_fields(peak_summary)
    resources['gpu_memory_boundary_samples_bytes']=[x.get('gpu_memory_current_bytes') for x in samples
                                                     if isinstance(x,dict)]
    resources['peak_sample_count']=None if not isinstance(peak_summary,dict) else peak_summary.get('sample_count')
    resources['peak_max_gap_seconds']=None if not isinstance(peak_summary,dict) else peak_summary.get('maximum_observed_gap_seconds')
    resources['peak_probe_wall_seconds']=None if not isinstance(peak_summary,dict) else peak_summary.get('probe_wall_seconds_total')
    resources['peak_probe_thread_cpu_seconds']=None if not isinstance(peak_summary,dict) else peak_summary.get('probe_thread_cpu_seconds_total')
    activity_union=activity_interval_union(context.ledger.rows,
        getattr(context,'r3_source_bound_zero_cuda_callbacks',{}))
    resources['charged_host_interval_count']=activity_union['charged_host_interval_count']
    resources['charged_host_interval_union_seconds']=activity_union['charged_host_interval_union_seconds']
    resources['charged_host_activity_intervals']=activity_union['charged_host_activity_intervals']
    resources['charged_cuda_interval_count']=activity_union['charged_cuda_interval_count']
    resources['charged_cuda_profiler_intervals']=activity_union['charged_cuda_profiler_intervals']
    resources['source_proven_zero_cuda_active_call_ids']=activity_union['source_proven_zero_cuda_active_call_ids']
    resources['actual_cuda_profiler_interval_union']=activity_union['actual_cuda_profiler_interval_union']
    resources['charged_cuda_interval_union_seconds_estimated']=activity_union['charged_cuda_interval_union_seconds_estimated']
    elapsed=context.ledger.total_elapsed()
    result=assess_r3(timed,elapsed,projections,envelope,resources,measurement,fixture)
    categories_count=lambda rows:{k:sum(1 for r in rows if r.get('category')==k)
                                  for k in sorted({r.get('category') for r in rows})}
    record={'phase':'stage_a_budget','scope':'R3_FULL_ALLOCATION_U_WITH_REPORT_ONLY_SLEEP_AWAKE_RATIOS',
            'r3_cost_gate':result,'charged_rows':len(timed),'category_counts':categories_count(timed),
            'projection':projections,'scoring_envelope':envelope,'resource_observations':resources,
            'resource_boundary_samples':samples,
            'sampled_peak_evidence':peak_summary,'activity_interval_union':activity_union,
            'actual_cuda_profiler_interval_union':activity_union['actual_cuda_profiler_interval_union'],
            'allocation_wall_seconds_includes_cleanup':elapsed,'allow_submit':False,
            'scientific_gates':'HOLD'}
    from .io_boundary import write_new
    write_new(context.output/'r3_budget_gate.json',record)
    if not fixture and result['status']=='HOLD':
        return record,ValueError('R3_BUDGET_HOLD:'+','.join(result['reasons']))
    return record,None

def _stage_a_budget(context,ops,stages,fixture):
    owner=getattr(ops.get('score'),'__nls_owner__',None)
    if getattr(owner,'r3_mode',False):
        return _stage_a_budget_r3(context,ops,stages,fixture)
    return _stage_a_budget_r2(context,ops,stages,fixture)

def _r3_finalize_before_budget(context,ops,owner,after_cleanup=None):
    """R3 charges cleanup to U and samples resources after cleanup in this allocation."""
    ops['cleanup'](context.model,None)
    context.cleanup_completed=True
    owner.cleanup_complete=True
    sampler=getattr(owner,'r3_peak_sampler',None)
    if sampler is not None:sampler.mark_cleanup_complete()
    if after_cleanup is not None:after_cleanup()
    checked=ops['resource_guard'](context.ledger.total_elapsed(),context.identity)
    if sampler is not None:owner.finalize_r3_peak_sampling(post_cleanup=True)
    return checked

def execute(config,ops,pins,identity,output,device='cpu',fixture=False):
    if device=='cpu' and not fixture:raise ValueError('CPU_IS_ONLY_AN_INJECTED_FIXTURE')
    if set(ops)-set(REQUIRED)-({'fixture_policy_rows'} if fixture else set()):raise UnconfiguredScience('UNKNOWN_BOUND_OPERATIONS')
    if set(REQUIRED)-set(ops):raise UnconfiguredScience('MISSING_BOUND_OPERATIONS:'+','.join(sorted(set(REQUIRED)-set(ops))))
    if not fixture:bound_science(config)
    output=pathlib.Path(output);output.mkdir(parents=True,exist_ok=False)
    c=Context(ops,pins,identity,config,output,device);phase='N0';code=2;first=None;stages=[];cleanup_ok=False;cleanup_attempted=False;n1_result=None;budget_record=None
    owner=getattr(ops.get('score'),'__nls_owner__',None);restore_r3_profiler=None
    if getattr(owner,'r3_mode',False) and not fixture:
        from .r3_profiler_producer import (checked_profile_bindings,make_profile_leaf,
            install_r3_context_measured)
        attempt_id=owner.r3_binding.get('attempt_id') if isinstance(owner.r3_binding,dict) else None
        process_binding,device_binding,clock_id=checked_profile_bindings(identity,attempt_id=attempt_id)
        profile_leaf=make_profile_leaf(output)
        restore_r3_profiler=install_r3_context_measured(Context,
            process_binding_provider=lambda context,p=process_binding:p,
            device_binding_provider=lambda context,d=device_binding:d,
            output_dir_provider=lambda context,p=profile_leaf:p,
            clock_id_provider=lambda context,cid=clock_id:cid)
    def audit_r3_roster(phase_name):
        if getattr(owner,'r3_mode',False) and not fixture:
            session=getattr(owner,'r3_affinity_session',None)
            if session is None:raise ValueError('R3_SAMPLER_AFFINITY_SESSION_REQUIRED:'+phase_name)
            session.require_runtime_roster(phase_name)
    try:
        ops['bind_runtime'](c)
        stages.append(n0(c,ops));audit_r3_roster('after_n0');phase='N1';n1_result=n1(c,ops);stages.append(n1_result)
        audit_r3_roster('after_n1')
        phase='stage_a_handoff'
        handoff=c.call('mechanism_hooks','handoff_ready',c.model,stages)
        if not handoff.get('ready'):raise RuntimeError('HANDOFF_NOT_READY')
        owner=getattr(ops.get('score'),'__nls_owner__',None)
        if getattr(owner,'r3_mode',False):
            phase='r3_cleanup_before_final_budget'
            cleanup_attempted=True
            def cleanup_succeeded():
                nonlocal cleanup_ok,phase
                cleanup_ok=True;phase='r3_post_cleanup_resource_sample'
            _r3_finalize_before_budget(c,ops,owner,cleanup_succeeded)
        phase='original_budget_gate'
        budget_record,budget_error=_stage_a_budget(c,ops,stages,fixture)
        stages.append(budget_record)
        if budget_error is not None:
            first={'phase':'original_budget_gate','type':type(budget_error).__name__,'cause':str(budget_error)}
            code=2
        else:
            code=0
    except BaseException as e:first={'phase':phase,'type':type(e).__name__,'cause':str(e)}
    finally:
        cleanup_ok=cleanup_ok or c.cleanup_completed
        if not cleanup_attempted:
            cleanup_attempted=True
            try:
                ops['cleanup'](c.model,first);cleanup_ok=True
            except BaseException as e:
                if first is None:first={'phase':'cleanup','type':type(e).__name__,'cause':str(e)}
                code=2
        owner=getattr(ops.get('score'),'__nls_owner__',None)
        sampler=getattr(owner,'r3_peak_sampler',None)
        if getattr(owner,'r3_mode',False) and sampler is not None and not sampler.finalized:
            try:
                if cleanup_ok:
                    owner.cleanup_complete=True
                    if not sampler.cleanup_marked:sampler.mark_cleanup_complete()
                    owner.finalize_r3_peak_sampling(post_cleanup=True)
                else:
                    owner.finalize_r3_peak_sampling(post_cleanup=False)
            except BaseException as e:
                if first is None:first={'phase':'r3_peak_finalization','type':type(e).__name__,'cause':str(e)}
                code=2
        if restore_r3_profiler is not None:
            try:restore_r3_profiler()
            except BaseException as e:
                if first is None:first={'phase':'r3_profiler_restore','type':type(e).__name__,'cause':str(e)}
                code=2
        m1_gate=_original_m1_gate_summary(n1_result)
        gate=(budget_record or {}).get('original_budget_gate',{'status':'NOT_REACHED'})
        stages.append({'phase':'stage_a_terminal','scope':'EXPLORATORY_STAGE_A_ONLY','diagnostic_completion':'COMPLETED' if n1_result is not None else 'INCOMPLETE','effect_interpretation':'DESCRIPTIVE_ONLY_NO_CONFIRMATORY_RELEASE','original_M1_gate':m1_gate,'original_budget_gate':gate,'j2_remainder_invoked':False,'J3_released':False,'allow_submit':False,'scientific_gates':'HOLD','first_cause':first})
        gpu_total=None
        if device!='cpu':
            try:
                from .budget import measured_rows
                gpu_total=sum(r['seconds'] for r in measured_rows(c.ledger.rows))
            except Exception as e:
                if first is None:first={'phase':'final_timing','type':type(e).__name__,'cause':str(e)}
                code=2
        result={'m1_audit_errors':getattr(c,'m1_audit_errors',[]),'cleanup_ok':cleanup_ok,'authoritative_final':True,'pins':dict(c.pins),'scope':c.scope,'completed_stages':stages,'actual_exit':code,'first_cause':first,'calls':c.calls,'ledger':c.ledger.rows,'GPU_seconds':gpu_total,'job_id':None if fixture else identity['job_id'],'actual_GPU_N0_N1_M1':'NOT_RUN' if fixture else 'REQUIRES_FILE_VERIFIER','allow_submit':False,'scientific_gates':'HOLD','J3_released':False,'j2_remainder_invoked':False}
        write_new(output/'terminal.json',result)
    return result,code

def run(config,pins,env=None,host=None,registry=None,output=None):
    env=dict(os.environ) if env is None else env;host=os.uname().nodename if host is None else host
    # Cheap host/owner check before science, model import or device initialization.
    identity=validate_identity(env,host);bound_science(config)
    if registry is None or output is None:raise UnconfiguredScience('NO_SEALED_PRODUCTION_CALLBACK_REGISTRY')
    ops=registry.operations()
    if set(REQUIRED)-set(ops):raise UnconfiguredScience('MISSING_BOUND_OPERATIONS')
    owner=getattr(ops['resource_probe'],'__nls_owner__',getattr(ops['resource_probe'],'__self__',None))
    if getattr(owner,'r3_mode',False):
        owner.r3_expected_host=dict(identity)
        # The sampler owner must be prepared before device_identity's first
        # torch.cuda query creates CUDA runtime helper threads.
        owner.prepare_r3_sampler_affinity_before_device_init(identity['job_id'])
    try:
        identity=device_identity(identity,ops['resource_probe'])
        identity['allocation_started']=registry.allocation_started
        return execute(config,ops,pins,identity,output,device='cuda:0',fixture=False)
    except BaseException as primary:
        if getattr(owner,'r3_mode',False) and getattr(owner,'r3_peak_sampler',None) is not None:
            try:owner.finalize_r3_peak_sampling(post_cleanup=False)
            except BaseException:pass
        if getattr(owner,'r3_mode',False):
            try:owner.record_r3_sampler_affinity_startup_failure(primary)
            except BaseException:pass
        raise

def run_diagnostic(config,pins,env=None,host=None,registry=None,output=None,max_ks_updates=2,device='cuda:0',fixture=False,d1_attempt_id=None):
    env=dict(os.environ) if env is None else env;host=os.uname().nodename if host is None else host
    if fixture:
        identity={'scope':'CPU_ONLY_SYNTHETIC_DIAGNOSTIC_FIXTURE','job_id':'CPU_TEST_JOB_100'}
    else:
        identity=validate_identity(env,host)
    bound_science(config)
    if registry is None or output is None:raise UnconfiguredScience('NO_SEALED_DIAGNOSTIC_CALLBACK_REGISTRY')
    ops=registry.operations()
    if set(REQUIRED)-set(ops):raise UnconfiguredScience('MISSING_BOUND_OPERATIONS')
    if getattr(registry,'diagnostic_mode',False) is not True or getattr(registry,'diagnostic_update_limit',None)!=max_ks_updates:raise ValueError('DIAGNOSTIC_REGISTRY_BINDING')
    d1_capture=None
    if not fixture:
        identity=device_identity(identity,ops['resource_probe'])
        if d1_attempt_id is not None:
            from .d1_runtime import checked_process_device,profile_runner
            process_binding,device_binding=checked_process_device(identity,d1_attempt_id)
            d1_capture={'process_binding':process_binding,'device_binding':device_binding,
                        'output_dir':pathlib.Path(output),'runner':profile_runner(process_binding,device_binding,pathlib.Path(output))}
    identity['allocation_started']=registry.allocation_started
    return execute_diagnostic_slice(config,ops,pins,identity,output,device=device,fixture=fixture,max_ks_updates=max_ks_updates,d1_capture=d1_capture)

def staged_same_job(stages,eligibility):
    if not eligibility.get('sealed_review_approved') or eligibility.get('unresolved_decision_ids'):raise UnconfiguredScience('SEALED_PACKAGE_AND_SCIENCE_NOT_ELIGIBLE')
    return execute(**stages)
