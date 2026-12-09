"""Concrete common orchestration callbacks. Backend supplies raw token model/task IO,
not policy arithmetic. Synthetic provider and real protected provider are distinct.
"""
import json,torch,copy,pathlib,time,hashlib,os
from .owner_policy import load_owner,RouteBook
from .language_policy import LanguagePolicy
from .interfaces import TaskStepBudget
from .io_boundary import write_new
from .callback_contracts import assemble
from nls.native.transaction import snapshot
from nls.native.device_checkpoint import capture,restore
from nls.native.cms import assert_registry
from .active_cold import objective,next_receiver,checkpoint,launch_and_compare
class Operations:
 def __init__(self,data,pins,output,backend,case='positive'):
  self.data=data;self.pins=pins;self.output=pathlib.Path(output);self.backend=backend;self.case=case;self.owner=load_owner(data['config/owner_freeze.json']);self.stage_a=json.loads(data['config/j2a_spec.json']).get('j2_rev1_stage_a');self.calls=[];self.arm=None;self.event=None;self.current_steps=0;self.routes={};self.route=None;self.draw_records=[];self.step_records=[];self.work={};self.roles={};self.runtime=None;self.binding_table={};self.expected_callbacks=json.loads(data['config/operations.json'])['shared'];self.allocation_started=time.time();self.child_command=None;self.active_cold_done=False;self.arm_states={};self.endpoint_pair_comparisons={};self.event_pair_comparisons={};self.diagnostic_mode=False;self.diagnostic_update_limit=None;self.diagnostic_authority=None;self.diagnostic_attempt=None;self.fixture_allocation=None;self.cold_parent_args=None;self.child_parent_override=None;self.job_wall_limit_seconds=21600;self.d1_mode=False;self.d1_attempt=None;self.profile_phase_runner=None;from .projection import TaskProjection;self.projection=TaskProjection()
  self.r3_mode='config/r3_j2a_binding.json' in data;self.r3_binding=None;self.r3_route=None;self.m2_audit=None;self.m2_event_receipts=[];self.r3_event_id=None
  self.score_envelope_records={};self.pre_fold_score_rows={};self.fold_witness_records={};self.r3_resource_samples=[];self.cleanup_complete=False
  self.r3_expected_host=None;self.r3_peak_sampler=None;self.r3_peak_trace=None;self.r3_peak_evidence_written=False;self.r3_peak_diagnostic_written=False
  self.r3_affinity_api=None;self.r3_affinity_session=None;self.r3_affinity_startup_inventory=None
  self.r3_affinity_startup_evidence_written=False;self.r3_affinity_startup_failure_written=False
  self.r3_affinity_evidence_written=False;self.r3_affinity_start_error=None
  self.r3_current_profile_call_id=None;self.r3_pending_cold_child_profile=None
  if self.r3_mode:
   from .r3_peak import ProbeTraceRecorder
   self.r3_peak_trace=ProbeTraceRecorder(clock=time.monotonic)
   from .r3_joint import M2ReadAudit,ROUTE,validate_binding
   from .native_backend import NativeBackend
   from .data_boundary import SafeAssets
   from .task_source import TaskSource
   from .owner_policy import load_r3_owner
   self.r3_binding=json.loads(data['config/r3_j2a_binding.json'])
   if case=='r3_wrong_binding':self.r3_binding=dict(self.r3_binding)|{'owner_freeze_sha256':'0'*64}
   self.r3_route=validate_binding(self.r3_binding,data['config/owner_freeze.json'],data['config/recipe_authority.json'])
   if self.r3_route!=ROUTE:raise ValueError('R3_ROUTE_RUNTIME_BINDING')
   self.owner=load_r3_owner(data['config/owner_freeze.json'],self.r3_binding,data['config/recipe_authority.json'])
   self.m2_audit=M2ReadAudit(self.pins['run_id'],'not_started')
   self.m2_audit.bind_observers({'SafeAssets.read':SafeAssets.read,'NativeBackend.accuracy':NativeBackend.accuracy,'TaskSource.cached_source':TaskSource.cached_source})
   self.backend.m2_audit=self.m2_audit;self.backend.task_source=TaskSource(self.m2_audit)
 def profile_phase(self,phase,fn):
  runner=self.profile_phase_runner
  return runner(phase,fn) if runner is not None else fn()
 def operations(self):
  from .j2a import REQUIRED
  if self.case=='changed_callback':self.load=lambda:None
  if self.case=='missing_callback':self.load=None
  ops,self.binding_table=assemble(self,REQUIRED,self.pins['source_pin'])
  for name,fn in list(ops.items()):
   if name in ('cleanup','resource_guard','resource_probe','bind_runtime','activity_metadata'):continue
   def call(*args,_name=name,_fn=fn):
    self.calls.append(_name)
    if self.case=='fail:'+_name:raise RuntimeError('INJECTED_PHASE_FAILURE:'+_name)
    return _fn(*args)
   call.__nls_owner__=self;call.__nls_name__=name
   call.__nls_leaf__=fn
   if name=='wake_task':call.__awake_leaf_container__=True
   ops[name]=call
  if self.backend.fixture:ops['fixture_policy_rows']=self.fixture_policy_rows
  if self.case=='unknown_callback':ops['unknown']=lambda:None
  return ops
 def load(self):
  self.backend.require_allocation()
  affinity_session=self.r3_affinity_session if self.r3_mode and not self.backend.fixture else None
  if self.r3_mode and not self.backend.fixture and affinity_session is None:
   raise ValueError('R3_SAMPLER_AFFINITY_SESSION_REQUIRED_AT_LOAD')
  if affinity_session is not None:affinity_session.require_runtime_roster('before_task_load')
  m=self.backend.load()
  if affinity_session is not None:affinity_session.require_runtime_roster('after_task_load')
  self._select_stage_a_task();self.sampler=LanguagePolicy(self.owner,self.backend.eos,self.backend.pad,self.backend.recipe,self.backend.logits,getattr(self.backend,'span_policy',None));return m
 def _select_stage_a_task(self):
  if self.stage_a is None:return
  if self.stage_a.get('task_count')!=1 or self.stage_a.get('task_index')!=0 or self.stage_a.get('preview_seed')!=91241:raise ValueError('STAGE_A_PLAN_BINDING')
  if not self.r3_mode and self.stage_a.get('m1b_policy')!='stage_a_diagnostic_continue':raise ValueError('STAGE_A_PLAN_BINDING')
  selected=[t for t in self.backend.tasks if t.get('index')==self.stage_a['task_index'] and t.get('preview_seed')==self.stage_a['preview_seed']]
  if len(selected)!=1:raise ValueError('STAGE_A_TASK_IDENTITY')
  self.backend.tasks=selected;self.backend.current_task=selected[0];self.backend.task_index=selected[0]['index']
 def attach_native(self,m):return self.backend.attach()
 def bind_runtime(self,c):
  if not self.backend.fixture:
   if c.identity.get('allocation_started')!=self.allocation_started:raise ValueError('CHECKED_RUNTIME_ALLOCATION_START')
   self.backend.bind_allocation(c.identity)
   binding=self.backend.checked_runtime_binding()
   write_new(c.output/'runtime_allocation_binding.json',binding|{
    'evidence_order':'WRITTEN_AFTER_SAME_JOB_DYNAMIC_VALIDATION_BEFORE_N0',
    'N0_started':False,'protected_assets_materialized':False,
    'allow_submit':False,'scientific_gates':'HOLD'})
  self.runtime=c
 def native_witness(self,m):
  from nls.native.probes import targeted
  from nls.native.device_checkpoint import restore
  try:x=targeted(m,self.backend.probe,self.backend.tx);r=self.backend.persist('native_targeted.pt',x)
  finally:restore(m,self.backend.common,self.backend.common_context,self.backend.provider);self.backend.tx.import_book(self.backend.common_native['book'])
  return {'passed':True,'raw':r,'scope':'TARGETED_NATIVE_CONTROL_NOT_M1'}
 def checkpoint_cold_replay(self,m):
  from .active_cold import run_wake
  return run_wake(self)
 def capture_common(self,m):
  # Establish the immutable archive base from the already-restored N0 common state.
  # Subsequent arm snapshots are compact deltas against these exact bytes.
  if self.backend._archive_baseline_ref is None:self.backend.persist('initial_Hope.pt',self.backend.snapshot())
  return {'initial_sha':self.backend.common_sha,'role_scope':self.backend.role_scope,'archive_base_sha256':self.backend._archive_baseline_ref['file_sha256']}
 def restore_common(self,m,common,arm):
  self.arm=arm;self.event=None;self.current_steps=0;self.task_budget=TaskStepBudget(arm);self.backend.reset_common(arm)
  if self.r3_mode:
   from .r3_joint import JointRouteBook
   self.route=JointRouteBook(self.r3_route,self.backend.task_index)
  else:self.route=RouteBook(self.owner,arm)
  self.routes[arm]=self.route;self.draw_records=[];self.step_records=[];self.roles.clear();self.active_cold_done=False
  write_new(self.output/('streams_'+arm+'.json'),self.sampler.seed_receipt());order=[b['id'] for b in self.backend.current_task['ordered_batches']];return {'initial_sha':self.backend.common_sha,'ordered_stream_sha':hashlib.sha256(json.dumps(order).encode()).hexdigest()}
 def wake_task(self,m,arm):
  self.backend.measure=self.runtime.measured;self.backend.metadata=self.meta;result=self.backend.awake(arm);self.work['wake_task']={'steps':result['steps'],'tokens':result['tokens'],'samples':len(result['rows'])};return result|{'GPU_seconds':None if self.backend.fixture else 'outer_measured'}
 def snapshot_roles(self,m,arm,sender):
  if self.r3_mode:
   if arm not in ('Sleep','FakeSleep') or sender!=0 or self.backend.tx.active is not None:raise ValueError('R3_JOINT_EVENT_ARM_OR_REENTRY')
   tx_event='r3:'+arm+':task'+str(self.backend.task_index)+':joint'
   preD,T,T_reset,S0=self.backend.tx.prepare_joint(tx_event,list(range(28)),list(self.backend.recipe['awake']['P_lr']))
   roles={'T_preD':preD,'T':T,'T_reset':T_reset,'S0':S0,'fake':T_reset,'student':S0,'teacher':T_reset if arm=='FakeSleep' else T,'sender':3,'event':tx_event}
   if not torch.equal(self.backend.probe(T_reset).detach(),self.backend.probe(S0).detach()):raise ValueError('R3_S0_TRESET_NOT_BITWISE')
   for left,right in ((preD,T),(T,T_reset),(T,S0),(T_reset,S0)):
    lp={v.untyped_storage().data_ptr() for v in left.state_dict().values() if v.numel()};rp={v.untyped_storage().data_ptr() for v in right.state_dict().values() if v.numel()}
    if lp&rp:raise ValueError('R3_ROLE_SNAPSHOT_ALIAS')
   self.event=0;self.r3_event_id=tx_event;self.roles=roles
   role_hashes={name:self.backend.state_hash(value.state_dict()) for name,value in roles.items() if name in ('T_preD','T','T_reset','S0')}
   write_new(self.output/('r3_roles_'+arm+'.json'),{'schema':'NLS_R3_JF_V1_ROLE_HASHES','event_id':tx_event,'role_hashes':role_hashes,'S0_equals_T_reset_probe_bitwise':True,'allocation_scope':'CPU_FIXTURE' if self.backend.fixture else 'same_checked_allocation','science_status':'HOLD'})
   return roles
  if self.case=='F0_one' and sender==1 or self.case=='legal_zero' or self.case=='nonempty_F0' and self.backend.task_index==1 and sender==1:
   with torch.no_grad():
    for l in range(28):m.model.layers[l].mlp.nodes[sender].F.zero_()
  if self.case in ('D0_pass','D0_fail') or self.case=='nonempty_D0':
   with torch.no_grad():
    for l in range(28):m.model.layers[l].mlp.nodes[sender].G.zero_()
  teacher,student=self.backend.tx.prepare(arm+':task'+str(self.backend.task_index)+':'+str(sender),sender,list(range(28)),self.backend.recipe['awake']['P_lr'][sender]);fake=snapshot(teacher);s0=snapshot(student)
  with torch.no_grad():
   for l in range(28):fake.model.layers[l].mlp.nodes[sender].F.zero_()
  if any(torch.count_nonzero(fake.model.layers[l].mlp.nodes[sender].F) for l in range(28)):raise ValueError('T_RESET_SENDER_F_NOT_ZERO')
  allowed={f'model.layers.{l}.mlp.nodes.{sender}.F' for l in range(28)}
  if any(not torch.equal(t,fake.state_dict()[n]) for n,t in teacher.state_dict().items() if n not in allowed):raise ValueError('FAKE_CHANGED_NON_SENDER_F')
  for a,b in ((teacher,s0),(teacher,fake),(s0,fake)):
   if {v.untyped_storage().data_ptr() for v in a.state_dict().values()}&{v.untyped_storage().data_ptr() for v in b.state_dict().values()}:raise ValueError('ROLES_ALIAS')
  self.event=sender;roles={'T':teacher,'S0':s0,'fake':fake,'student':student,'teacher':fake if arm=='FakeSleep' else teacher,'sender':sender,'event':arm+':task'+str(self.backend.task_index)+':'+str(sender)};self.roles=roles
  self.backend.persist(f'roles_{arm}_{sender}.pt',{k:{n:t.detach().cpu().clone() for n,t in roles[k].state_dict().items()} for k in ('T','S0','fake')});return roles
 def measure_M1(self,roles):
  if self.r3_mode:
   if all(not torch.count_nonzero(roles['T'].model.layers[l].mlp.nodes[i].F) for l in range(28) for i in range(4)):
    return {'legal_zero':True,'reason':'F_ZERO_UNOBSERVABLE','scope':'APPROVED_UNOBSERVABLE_NOT_PASS'}
   readouts={name:self.backend.accuracy(roles[name],self.backend.current_task,True) for name in ('T_preD','T','T_reset','S0')}
   if readouts['T_reset']['per_item_scores']!=readouts['S0']['per_item_scores']:raise ValueError('R3_S0_TRESET_READOUT_MISMATCH')
   if self.backend.fixture:
    metrics=self.backend.metric_control(roles)
    if self.case=='r3_m1_reject':metrics={'teacher':.1,'s0':.7,'peaks':{50:.8,100:.8,150:.8,200:.8},'scope':'SYNTHETIC_M1_REJECTION_CONTROL_NOT_SCIENCE'}
   else:metrics={'teacher':readouts['T']['accuracy'],'s0':readouts['S0']['accuracy'],'peaks':self.backend.last_wake['peaks'],'scope':'same_task_validation_no_TEST'}
   metrics|={'T_preD_accuracy':readouts['T_preD']['accuracy'],'T_reset_accuracy':readouts['T_reset']['accuracy'],'role_readouts':{k:v['per_item_scores'] for k,v in readouts.items()},'scoring_source':'CPU_SYNTHETIC_CONTROL_ONLY' if self.backend.fixture else 'captured_validation_reader'}
   task=self.backend.current_task;items=len(task['validation']);class_tokens=sum(len(span) for _,span in task['current_candidates'])
   self.work['measure_M1']={'samples':items*4,'tokens':items*class_tokens*4,'steps':0,'role_count':4,'candidate_count':10}
   return metrics
  if all(torch.count_nonzero(roles['T'].model.layers[l].mlp.nodes[roles['sender']].F)==0 for l in range(28)):return {'legal_zero':True,'reason':'F_ZERO_UNOBSERVABLE','scope':'APPROVED_UNOBSERVABLE_NOT_PASS'}
  readouts={'T':self.backend.accuracy(roles['T'],self.backend.current_task,True),'S0':self.backend.accuracy(roles['S0'],self.backend.current_task,True)}
  if self.backend.fixture:metrics=self.backend.metric_control(roles)
  else:metrics={'teacher':readouts['T']['accuracy'],'s0':readouts['S0']['accuracy'],'peaks':self.backend.last_wake['peaks']}
  metrics|={'role_readouts':{k:v['per_item_scores'] for k,v in readouts.items()}}
  task=self.backend.current_task;items=len(task['validation']);class_tokens=sum(len(span) for _,span in task['current_candidates'])
  self.work['measure_M1']={'samples':items*2,'tokens':items*class_tokens*2,'steps':0,'role_count':2,'candidate_count':10}
  if self.case in ('D0_pass','D0_fail') or self.case=='nonempty_D0':metrics|={'legal_zero':True,'reason':'NATURAL_D_ZERO'}
  return metrics
 def measure_T_reset(self,roles):
  result=self.backend.accuracy(roles['fake'],self.backend.current_task,True)
  task=self.backend.current_task;items=len(result['per_item_scores']);class_tokens=sum(len(span) for _,span in task['current_candidates'])
  self.work['measure_T_reset']={'samples':items,'tokens':items*class_tokens,'steps':0,'role_count':1,'candidate_count':10}
  return {'accuracy':result['accuracy'],'per_item_scores':result['per_item_scores'],'scope':'isolated_preD_T_clone_only_sender_F_zero'}
 def generate_prefill(self,roles):
  pin=self.backend.state_hash(roles['T'].state_dict())
  if self.r3_mode:
   self.m2_audit.event_id=roles['event'];self.m2_audit.begin()
   if self.case=='r3_zero_m2':self.m2_audit.finish()
   p=self.route.begin(0,pin)
  else:p=self.route.begin(self.event,pin)
  return {'prefix_ids':self.backend.prefix(),'plan':p,'teacher_pin':pin}
 def draw(self,m,prefix,key,draw_id,route,pin):
  self.route.draw(route,draw_id,self.current_steps);r=self.sampler.sample(m,prefix,key,draw_id,self.current_steps,route,pin);r.update(run_id=self.pins['run_id'],source_pin=self.pins['source_pin'],event=self.event)
  if self.r3_mode:
   if self.case!='r3_zero_m2':
    role='teacher_synthetic' if route=='teacher_offline' else 'current_student_new'
    self.backend.task_source.cached_source({'source':'generated','route':route,'run_id':self.pins['run_id'],'event_id':self.r3_event_id,'version':int(r['student_version']),'sample_id':str(r['id'])},role,'generation')
  self.draw_records.append(r)
  if not r['EOS_observed'] and self.sampler.span_policy is None:raise RuntimeError('CAP_WITHOUT_EOS_NO_RETRY')
  return r
 def generate_decode(self,roles,prefixes):
  rs=[self.draw(roles['T'],prefixes['prefix_ids'],(self.event,'teacher',j),f'{self.event}:teacher:{j}','teacher_offline',prefixes['teacher_pin']) for j in range(prefixes['plan']['teacher_candidates'])];self.work['generate_decode']={'samples':len(rs),'tokens':sum(len(r['completion']) for r in rs)};return rs
 def selection_backward(self,roles,generated):
  names=self.backend.selection_names(roles['T'],self.event);norms=[];first=None;before=self.backend.state_hash(roles['T'].state_dict())
  for ordinal,r in enumerate(generated):
   v,g=self.sampler.selection_norm(roles['T'],r,names);norms.append((v,ordinal,r));first=g if first is None else first
  if before!=self.backend.state_hash(roles['T'].state_dict()):raise ValueError('SFT_MUTATED_TEACHER')
  p=self.route.plan if self.r3_mode else self.route.plan[self.event];ranked=sorted(norms,key=lambda x:(-x[0],x[1]));top=[r for _,_,r in ranked[:p['top']]];rest=[r for _,_,r in ranked[p['top']:]];gen=torch.Generator(device='cpu').manual_seed(self.sampler.seeds[(self.event,'selection',0)]);ix=torch.randperm(len(rest),generator=gen)[:p['random']].tolist();selected=top+[rest[i] for i in ix]
  if self.r3_mode:self.route.selected([r['id'] for r in selected],[r['id'] for r in top],[rest[i]['id'] for i in ix])
  else:self.route.selected([r['id'] for r in selected])
  self.backend.persist(f'selection_{self.arm}_{self.event}.pt',{'norms':{r['id']:v for v,_,r in norms},'named_group':names,'first_actual_teacher_gradients':first,'top_ids':[r['id'] for r in top],'random_ids':[rest[i]['id'] for i in ix],'selected_ids':[r['id'] for r in selected],'teacher_unchanged':True,'tie':'numeric_draw_ordinal'})
  return selected
 def teacher_logits(self,roles,selected):
  with torch.no_grad():return {r['id']:self.sampler.causal_logits(roles['teacher'],r).detach().clone() for r in selected}
 def KS(self,roles,selected,offline_logits):
  p=self.route.plan if self.r3_mode else self.route.plan[self.event];steps=min(p['updates'],self.diagnostic_update_limit) if self.diagnostic_mode else p['updates'];self.task_budget.reserve(roles['event'],steps);params=self.backend.tx.trainable_receiver();frozen={n:t.detach().clone() for n,t in roles['student'].state_dict().items() if not n.endswith('.R')};valid=0
  for u in range(steps):
   teacher_batch=self.sampler.offline_batch(selected,u)
   teacher_ids=[r['id'] for r in teacher_batch]
   replay_ids=[self.route.active['selected_ids'][0]]*4 if self.r3_mode and self.case=='r3_repeat_teacher' and u==0 else teacher_ids
   if self.r3_mode:
    self.route.validate_teacher_replay(replay_ids)
    for r in teacher_batch:
     self.backend.task_source.cached_source({'source':'generated','route':'teacher_offline','run_id':self.pins['run_id'],'event_id':self.r3_event_id,'version':int(r['student_version']),'sample_id':str(r['id'])},'teacher_synthetic','replay')
   contexts=[self.sampler.student_context(r) for r in teacher_batch]
   students=self.runtime.measured('generation_decode','fresh_current_student',lambda:[self.draw(roles['student'],ctx[0],(self.event,'student',u*4+j),f'{self.event}:student:{u}:{j}','current_student',self.route.active['teacher_pin']) for j,ctx in enumerate(contexts)],metadata=self.meta('fresh_current_student',4))
   if self.r3_mode:self.route.update(replay_ids)
   def targets():
    with torch.no_grad():return [self.sampler.causal_logits(roles['teacher'],r).detach().clone() for r in students]
   from .mechanism_gates import m2
   m2(students,self.current_steps,0)
   online=self.runtime.measured('teacher_logits','fresh_teacher_targets',targets,metadata=self.meta('fresh_teacher_targets',4))
   pack={'teacher_batch':teacher_batch,'students':students,'offline_logits':[offline_logits[r['id']].detach().cpu().clone() for r in teacher_batch],'online_logits':[t.detach().cpu().clone() for t in online],'references':[c[1] for c in contexts]};token_count=sum(len(r['completion']) for r in teacher_batch+students)
   cold=self.arm=='Sleep' and self.event==0 and u==1 and not self.active_cold_done
   if cold:ctx=self.runtime.measured('archive_checkpoint_restore','active_R_save',lambda:checkpoint(self,roles['student'],pack,roles['event']),metadata=self.meta('active_R_save'))
   def update():
    if cold:
     raw=next_receiver(roles['student'],self.sampler,pack,ctx,self.backend.provider,profile_phase=self.profile_phase);loss=raw['loss'];parts=raw['parts'];rewards=raw['rewards'];scores=raw['scores'];grads=raw['gradients']
    else:
     loss,parts,forward,rewards,scores=self.profile_phase('KS_update_forward_objective',lambda:objective(roles['student'],self.sampler,pack))
     if self.case=='score_mismatch':raise ValueError('ACTUAL_BEHAVIOR_SCORE_LOGITS_MISMATCH')
     def backward_receiver_update():
      loss.backward();g={n:p.grad.detach().cpu().clone() for n,p in roles['student'].named_parameters() if p.requires_grad};from .interfaces import receiver_sgd
      receiver_sgd(params);return g
     grads=self.profile_phase('backward_receiver_update',backward_receiver_update)
    if not self.r3_mode:self.route.update()
    self.step_records.append({'event':self.event,'update_in_event':u,'version_sampled':self.current_steps,'version_scored':self.current_steps,'teacher_ids':teacher_ids,'student_ids':[r['id'] for r in students],'rewards':rewards,'scores':torch.stack(scores).detach().cpu().clone() if isinstance(scores,list) else scores,'advantages':parts['advantage'].detach().cpu().clone(),'direct_loss':parts['direct'].detach().cpu().clone(),'reward_loss':parts['reward_surrogate'].detach().cpu().clone(),'loss':loss.detach().cpu().clone(),'coefficient':.5,'KL_score':False,'references':[c[1] for c in contexts],'behavior_score_byte_equal':True,'tokens':token_count})
    return {'gradients':grads,'raw':raw if cold else None}
   result=self.runtime.measured('KS','KS_update',update,metadata=self.meta('KS_update',8,token_count,1));valid+=token_count;self.current_steps+=1
   if cold:self.runtime.measured('mechanism_hooks','active_R_cold_compare',lambda:launch_and_compare(self,result['raw']),metadata=self.meta('active_R_cold_compare'));self.active_cold_done=True
   if self.case=='budget_during_KS' and u==1:raise RuntimeError('ORIGINAL_J2_ALLOCATION_EXHAUSTED')
  if any(not torch.equal(t,roles['student'].state_dict()[n]) for n,t in frozen.items()):raise ValueError('KS_NON_R_CHANGED')
  from .compact_archive import compact_draw_records
  event_records=[r for r in self.draw_records if r['draw_key'][0]==self.event]
  compacted=compact_draw_records(event_records)
  self.backend.persist(f'owner_KS_{self.arm}_{self.event}.pt',{'preupdate_receiver_gradients':result['gradients'],'steps':copy.deepcopy(self.step_records[-steps:]),'records':compacted})
  index=0
  for i,r in enumerate(self.draw_records):
   if r['draw_key'][0]==self.event:self.draw_records[i]=compacted[index];index+=1
  if not self.diagnostic_mode or steps==p['updates']:self.route.end()
  if self.r3_mode:
   self.m2_event_receipts.append(self.m2_audit.finish({('teacher_synthetic','generation'):64,('current_student_new','generation'):400,('teacher_synthetic','replay'):400}))
  self.work['KS']={'samples':8*steps,'tokens':valid,'steps':steps,'planned_steps':p['updates'],'partial_diagnostic':self.diagnostic_mode and steps<p['updates']};return {'tokens':valid,'steps':steps,'planned_steps':p['updates'],'partial_diagnostic':self.diagnostic_mode and steps<p['updates'],'GPU_seconds':None if self.backend.fixture else 'outer_measured'}
 def fold(self,roles):
  if self.r3_mode:
   if roles.get('unobservable'):
    self.backend.tx.ready(roles['event']);self.backend.tx.commit_joint(roles['event'])
    return {'joint_commit':True,'status':'SKIPPED_UNOBSERVABLE_NOT_PASS','steps':0}
   if self.m2_audit.active:raise ValueError('M2_AUDIT_MUST_FINISH_BEFORE_FOLD')
   if len(self.route.events)!=1:raise ValueError('R3_JOINT_ROUTE_NOT_COMPLETE_BEFORE_FOLD')
   from .fold_witness import fp32_transaction_fold_witness
   fp32=fp32_transaction_fold_witness(self.backend,roles['event'])
   self.fold_witness_records[self.arm]=fp32
   write_new(self.output/f'r3_fold_fp32_{self.arm}.json',fp32)
   before=self.backend.probe(roles['student']).detach().clone();self.backend.tx.ready(roles['event']);self.backend.tx.commit_joint(roles['event']);after=self.backend.probe(self.backend.model).detach().clone()
   from .fold_witness import live_fold_gate
   live_check=live_fold_gate(before,after)
   self.backend.persist(f'r3_fold_{self.arm}.pt',{'before':before.cpu(),'after':after.cpu(),'event':roles['event'],'all_slots_committed_once':True})
   write_new(self.output/f'r3_fold_live_runtime_{self.arm}.json',{'arm':self.arm,'live_runtime_check':live_check,
       'FP32_copy_witness_is_independent_hard_gate':True,'BF16_task_score_order_gate_runs_after_fold':True,
       'allow_submit':False,'scientific_gates':'HOLD'})
   return {'joint_commit':True,'live_runtime_check':live_check,'fp32_copy_witness':fp32,
           'task_budget':self.task_budget.finish()}
  if len(self.route.events)==self.event:self.route.skip(self.event,self.backend.state_hash(roles['T'].state_dict()))
  before=self.backend.probe(roles['student']).detach().clone();self.backend.tx.ready(roles['event']);self.backend.tx.commit(roles['event']);after=self.backend.probe(self.backend.model).detach().clone()
  if not torch.allclose(before,after,atol=2e-6,rtol=2e-5):raise ValueError('ORIGINAL_FULL_FORWARD_FOLD')
  self.backend.persist(f'fold_{self.arm}_{self.event}.pt',{'before':before.cpu(),'after':after.cpu()});return {'atol':2e-6,'rtol':2e-5}
 def terminal_commit(self,m,arm):
  route=self.route.finish();tx=self.backend.tx;event=arm+':task'+str(self.backend.task_index)+':terminal';tx.prepare(event,3,list(range(28)),self.backend.recipe['awake']['P_lr'][3],terminal=True);tx.ready(event);tx.commit(event);write_new(self.output/('owner_route_'+arm+'.json'),route);self.backend.persist('terminal_'+arm+'.pt',{'snapshot':self.backend.snapshot(),'book':tx.export()})
  if any(e.get('status')=='F_ZERO_UNOBSERVABLE_SKIPPED' for e in route['events']):raise RuntimeError('F_ZERO_TASK_UNOBSERVABLE_NO_SCIENCE_PASS')
  return self.task_budget.finish()
 def baseline_flush(self,m,arm):
  for n in assert_registry(m):n.compute_pending(self.backend.recipe['awake']['P_lr'][n.level]);n.commit_persistent()
  return {'pending_committed':112,'prune':False,'scope':'Hope_own_P_only'}
 def capture_arm(self,m,arm):
  snap=self.backend.snapshot();self.arm_states[arm]=snap;return snap
 def archive(self,m,arm):return self.backend.finish_arm(arm)
 def score(self,m,arm):
  task=self.backend.current_task
  if self.r3_mode and not self.backend.fixture:
   candidates=task.get('all_candidates')
   if not isinstance(candidates,list) or len(candidates)!=150 or candidates[:10]!=task.get('seen_candidates'):
    raise ValueError('R3_SCORER_ALL_CLASS_BINDING')
   query_count=len(task['validation']);envelope={}
   result=None
   for count in (10,80,150):
    subset=candidates[:count]
    class_token_work=sum(len(span) for _,span in subset)*query_count
    model_token_work=sum((len(row['prefix_ids'])*count+sum(len(span) for _,span in subset)) for row in task['validation'])
    name=f'r3_score_envelope_{count}'
    metadata=self.meta(name,samples=query_count*count,tokens=model_token_work,steps=0)|{
     'candidate_count':count,'query_count':query_count,'candidate_token_work':class_token_work,
     'candidate_order_sha256':hashlib.sha256(json.dumps([cid for cid,_ in subset],separators=(',',':')).encode()).hexdigest(),
     'scope':'BOUND_TRAIN_VAL_ONLY','formal_TEST_access':False}
    measured=self.runtime.measured('scoring',name,lambda s=subset:self.backend.accuracy_for_candidates(m,task,s),metadata=metadata)
    row=self.runtime.ledger.rows[-1]
    envelope[str(count)]={'candidate_count':count,'query_count':query_count,
     'candidate_token_work':class_token_work,'model_token_work':model_token_work,
     'host_seconds':row['host_seconds'],'cuda_seconds':row['CUDA_synchronized_seconds'],
     'measurement':'CUDA_SYNCHRONIZED' if row['CUDA_status']=='MEASURED' else 'UNKNOWN',
     'completed':row['status']=='COMPLETED' and row['timing_error'] is None}
    if count==10:result=measured
   self.score_envelope_records[arm]=envelope
   if arm in self.pre_fold_score_rows:
    from .fold_witness import score_order_stability
    stability=score_order_stability(self.pre_fold_score_rows[arm],result['per_item_scores'])
    stability|={'arm':arm,'same_task':True,'same_bf16_runtime_scoring':True,'scope':'BOUND_TRAIN_VAL_ONLY'}
    write_new(self.output/f'r3_fold_bf16_score_stability_{arm}.json',stability)
    if not stability['robust_order_preserved']:
     raise ValueError('R3_FOLD_BF16_ROBUST_ORDER_FLIP')
   summary={'schema':'NLS_R3_SCORING_ENVELOPE_ARM_V1','arm':arm,'records':envelope,
    'scope':'BOUND_TRAIN_VAL_ONLY','same_scorer':True,'same_allocation':True,
    'formal_TEST_access':False,'scientific_gates':'HOLD'}
   write_new(self.output/f'r3_score_envelope_{arm}.json',summary)
  else:
   result=self.backend.accuracy(m,task)
  items=len(result['per_item_scores']);class_tokens=sum(len(span) for _,span in task['current_candidates']);self.work['score']={'samples':items,'tokens':items*class_tokens,'steps':0,'role_count':1,'candidate_count':10};return result
 def pre_fold_receiver_readout(self,roles):
  result=self.backend.accuracy(roles['student'],self.backend.current_task,True)
  task=self.backend.current_task;items=len(result['per_item_scores']);class_tokens=sum(len(span) for _,span in task['current_candidates']);self.work['pre_fold_receiver_readout']={'samples':items,'tokens':items*class_tokens,'steps':0,'role_count':1,'candidate_count':10}
  if self.r3_mode:self.pre_fold_score_rows[self.arm]=copy.deepcopy(result['per_item_scores'])
  return {'accuracy':result['accuracy'],'per_item_scores':result['per_item_scores'],'scope':'CURRENT_TRAINED_RECEIVER_PRE_FOLD_TASK_LOCAL_VAL'}
 def paired_readout(self,payload):
  from .paired_readout import compare,aggregate_rows
  endpoints=payload['endpoints'];events=payload['events'];expected=10 if self.backend.fixture else int(self.stage_a['validation_n'])
  for name,rows in endpoints.items():
   if len(rows)!=expected:raise ValueError('PAIRED_ENDPOINT_VALIDATION_COUNT:'+name)
  endpoint_comparisons=dict(self.endpoint_pair_comparisons)
  if set(endpoint_comparisons)!={'Sleep_minus_Hope','Sleep_minus_FakeSleep','FakeSleep_minus_Hope'}:raise ValueError('PAIRED_ENDPOINT_INCREMENTAL_COMPARISON_MISSING')
  role_comparisons=[]
  for event in events:
   if event['status']!='SCORED':
    role_comparisons.append({'arm':event['arm'],'sender':event['sender'],'status':event['status']});continue
   identity=(event['arm'],event['sender'])
   if identity not in self.event_pair_comparisons:raise ValueError('PAIRED_EVENT_INCREMENTAL_COMPARISON_MISSING')
   for contrast in ('T_minus_T_reset','T_minus_S0','T_minus_KS','KS_minus_S0','S0_minus_T_reset'):
    interpretation='teacher_first_KL_T_to_comparator' if contrast.startswith('T_minus_') else 'descriptive_left_to_right_contrast'
    role_comparisons.append({'arm':event['arm'],'sender':event['sender'],'contrast':contrast,'status':'SCORED','comparison':self.event_pair_comparisons[identity][contrast],'interpretation':interpretation})
  self.work['paired_readout']={'samples':sum(v['n'] for v in endpoint_comparisons.values())+sum(v['comparison']['n'] for v in role_comparisons if v.get('status')=='SCORED'),'tokens':0,'steps':0,'comparison_count':len(endpoint_comparisons)+sum(v.get('status')=='SCORED' for v in role_comparisons)}
  summary={'schema':'NLS_J2_REV1_STAGE_A_PAIRED_READOUT_V1','scope':'SAME_TASK_LOCAL_VALIDATION_NO_TEST','validation_n':expected,'candidate_count':10,'endpoints':{k:aggregate_rows(v) for k,v in endpoints.items()},'endpoint_comparisons':endpoint_comparisons,'role_comparisons':role_comparisons,'ci_method':'two exact 97.5% Clopper-Pearson marginal intervals for b/n and c/n; Bonferroni subtraction; descriptive','class_probability_method':'log_softmax over ordered EOS-inclusive candidate mean-logprob scores','primary_prediction':'existing logits-to-class order with mean-logprob, total-logprob, class-id tie-breaks','mcnemar':'optional descriptive exact two-sided binomial; no release gate','allow_submit':False,'scientific_gates':'HOLD'}
  items={'schema':'NLS_J2_REV1_STAGE_A_PAIRED_ITEMS_V1','scope':'opaque_task_local_validation_ids_labels_predictions_and_ordered_class_scores_only','candidate_order':next(iter(endpoints.values()))[0]['candidate_order'],'arm_endpoints':endpoints,'role_events':events,'no_test_access':True}
  items_path=self.output/'paired_readout_items.json';write_new(items_path,items);items_sha=hashlib.sha256(items_path.read_bytes()).hexdigest()
  summary['items_artifact']='paired_readout_items.json';summary['items_sha256']=items_sha;summary['items_sha256_semantics']='SHA256_OF_ACTUAL_EMITTED_FILE_BYTES'
  write_new(self.output/'paired_readout_summary.json',summary)
  return summary
 def event_readout(self,event):
  from .paired_readout import compare
  if event.get('status')!='SCORED':raise ValueError('PAIRED_EVENT_STATUS')
  roles=event.get('roles',{})
  comparisons={
   'T_minus_T_reset':compare(roles['T'],roles['T_reset'],'T','T_reset'),
   'T_minus_S0':compare(roles['T'],roles['S0'],'T','S0'),
   'T_minus_KS':compare(roles['T'],roles['trained_receiver_pre_fold'],'T','KS'),
   'KS_minus_S0':compare(roles['trained_receiver_pre_fold'],roles['S0'],'KS','S0'),
   'S0_minus_T_reset':compare(roles['S0'],roles['T_reset'],'S0','T_reset'),
  }
  identity={'arm':event['arm'],'sender':event['sender'],'run_id':self.pins['run_id'],'source_pin':self.pins['source_pin']}
  token=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
  path=self.output/('paired_event_complete_'+token+'.json')
  payload={'schema':'NLS_J2_REV1_PAIRED_EVENT_COMPLETE_V1','scope':'same_task_local_validation_no_test','identity':identity,'comparisons':comparisons,'trained_receiver_pre_fold_per_item_scores':roles['trained_receiver_pre_fold'],'role_readout_archive':event.get('readout_archive'),'kl_direction':'mean_left_to_right_KL_nats; T is left for T contrasts','accuracy_discordance':'(b+c)/n; separate from predicted-label flips','release_gate':False}
  write_new(path,payload);self.event_pair_comparisons[(event['arm'],event['sender'])]=comparisons;self.work['event_readout']={'samples':sum(v['n'] for v in comparisons.values()),'tokens':0,'steps':0,'comparison_count':len(comparisons)}
  return {'relative_path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'comparison_count':len(comparisons)}
 def persist_arm_endpoint(self,arm,rows,endpoints):
  from .paired_readout import compare
  if arm not in ('Hope','Sleep','FakeSleep'):raise ValueError('PAIRED_ARM_NAME')
  if not rows:raise ValueError('PAIRED_ARM_EMPTY')
  pairs=[]
  if arm=='Sleep' and 'Hope' in endpoints:pairs=[('Sleep','Hope')]
  elif arm=='FakeSleep':
   if 'Hope' in endpoints:pairs.append(('FakeSleep','Hope'))
   if 'Sleep' in endpoints:pairs.append(('Sleep','FakeSleep'))
  comparisons={left+'_minus_'+right:compare(endpoints[left],endpoints[right],left,right) for left,right in pairs}
  path=self.output/('paired_arm_'+arm+'.json')
  payload={'schema':'NLS_J2_REV1_PAIRED_ARM_ENDPOINT_V1','scope':'same_task_local_validation_no_test','arm':arm,'rows':rows,'comparisons':comparisons,'completed_arms':sorted(endpoints),'release_gate':False}
  write_new(path,payload);self.endpoint_pair_comparisons.update(comparisons);self.work['persist_arm_endpoint']={'samples':len(rows)*max(1,len(comparisons)),'tokens':0,'steps':0,'comparison_count':len(comparisons)}
  return {'relative_path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'comparison_count':len(comparisons)}
 def ICL(self,m):
  # Bare frozen baseline restored independently; never scored on adapted live model.
  from nls.native.transaction import snapshot
  base=snapshot(m)
  with torch.no_grad():
   for n in assert_registry(base):n.P.zero_();n.F.zero_();n.R.zero_();n.prospective.zero_();n.receiver_enabled.zero_()
  result=self.backend.accuracy(base,self.backend.current_task,icl=True)
  task=self.backend.current_task;raw=self.backend.persist('ICL_'+str(task.get('preview_seed','fixture'))+'_'+str(task['index'])+'.pt',result)
  return result|{'raw':raw,'scope':'synthetic_bare_ICL_not_science' if self.backend.fixture else 'bare_ICL_train_context_validation_only'}
 def hooks(self,m,arm):return {'native_nodes':len(assert_registry(m)),'role':self.backend.role_scope}
 def diagnostics(self,m,arm):
  if arm=='Hope' and self.backend.current_task['index']>0:
   from .active_cold import persistent_pair
   self.runtime.measured('mechanism_hooks','M3_persistent_cold_pair',lambda:persistent_pair(self),metadata=self.meta('M3_persistent_cold_pair'))
  return {'finite':all(bool(torch.isfinite(t).all()) for t in m.state_dict().values()),'scope':'CPU_engineering_only' if self.backend.fixture else 'native_state_diagnostic'}
 def handoff_ready(self,m,stages):
  if self.case=='handoff_failure':raise RuntimeError('HANDOFF_READY_FAILED')
  if self.backend.fixture and not (self.output/'awake_cold_verified.json').exists():raise ValueError('CHILD_NOT_REAPED')
  self.roles.clear();return {'ready':True,'active_model_retained':self.backend.model is m,'ledger_retained':True,'intent_retained':True}
 def continuation(self,remaining,stages):
  if self.case=='remainder_failure':raise RuntimeError('REMAINDER_WORK_FAILED')
  from .remainder import run_remaining
  return run_remaining(self,remaining,stages)
 def cleanup(self,m,first):
  if self.route and first:self.route.stop(first['cause'])
  if self.r3_mode:
   if self.m2_audit.active:self.m2_event_receipts.append(self.m2_audit.abort(first.get('cause','R3_CLEANUP_ABORT') if first else 'R3_CLEANUP_ABORT'))
   tx=getattr(self.backend,'tx',None)
   if first and tx is not None and getattr(tx,'active',None) is not None:self.backend.persist('r3_interrupted_transaction.pt',tx.export())
   write_new(self.output/'r3_m2_read_audit.json',{'schema':'NLS_R3_M2_AUDIT_HISTORY_V1','events':self.m2_event_receipts,'current':self.m2_audit.receipt(),'scope':'CPU_SYNTHETIC_FIXTURE_NOT_PRODUCTION','allow_submit':False,'science_status':'HOLD'})
  for arm,route in self.routes.items():write_new(self.output/('route_final_'+arm+'.json'),route.receipt())
  from .compact_archive import compact_draw_records
  write_new(self.output/'projection_history.json',getattr(self,'projection_history',[]));self.backend.persist('last_owner_records.pt',{'draws':compact_draw_records(self.draw_records),'steps':self.step_records});write_new(self.output/'callback_bindings.json',self.binding_table)
  ledger=[] if self.runtime is None else self.runtime.ledger.rows
  categories={}
  for row in ledger:
   name=row['category'];slot=categories.setdefault(name,{'rows':0,'charged_rows':0,'host_seconds':0.0,'cuda_known_seconds':0.0,'cuda_unknown_rows':0,'failed_rows':0})
   slot['rows']+=1;slot['charged_rows']+=int(row.get('charged',True));slot['host_seconds']+=float(row.get('host_seconds',0.0));slot['failed_rows']+=int(row.get('status')!='COMPLETED')
   if row.get('CUDA_synchronized_seconds') is None:slot['cuda_unknown_rows']+=int(not self.backend.fixture)
   else:slot['cuda_known_seconds']+=row['CUDA_synchronized_seconds']
  elapsed=None if self.runtime is None else self.runtime.ledger.total_elapsed()
  limit=self.job_wall_limit_seconds
  write_new(self.output/'cost_summary.json',{'schema':'NLS_J2_REV1_COST_SUMMARY_V1','scope':'CPU_FIXTURE_NOT_GPU' if self.backend.fixture else 'SAME_CHECKED_ALLOCATION','allocation_wall_seconds':elapsed,'original_wall_limit_seconds':limit,'remaining_wall_seconds':None if elapsed is None else max(0.0,limit-elapsed),'categories':categories,'projection_history':getattr(self,'projection_history',[]),'cuda_seconds_complete':False if self.backend.fixture else all(v['cuda_unknown_rows']==0 for v in categories.values()),'no_unmeasured_cost_waiver':True,'allow_submit':False,'scientific_gates':'HOLD','diagnostic_partial':self.diagnostic_mode})
  write_new(self.output/'cleanup.json',{'cleaned':True,'first_cause':first,'allow_submit':False})
  if self.case in ('late_cleanup','nonempty_late'):raise RuntimeError('FINAL_CLEANUP_FAILED')
 def resource_guard(self,elapsed,identity):
  if self.backend.fixture:
   if self.case=='diagnostic_resource_guard_failure':
    from .resources import guard_values
    guard_values({'elapsed_seconds':0,'own_run_disk_bytes':0,'memory_current':0,'memory_limit':48*1024**3,'GPU_used_bytes':24000000001,'unknown_compute_processes':False},max_seconds=7200)
   return
  from .resources import make_guard
  sampler=self.r3_peak_sampler if self.r3_mode else None
  if sampler is not None:sampler._raise_failure()
  guard_call=lambda:make_guard(self.output,self.allocation_started,identity,max_seconds=self.job_wall_limit_seconds,
                     lifetime=None if sampler is None else sampler.lifetime)(elapsed,identity)
  if sampler is None:checked=guard_call()
  else:
   with sampler.trace_recorder.external("allocation_boundary","resource_guard"):checked=guard_call()
  if self.r3_mode:
   self.r3_resource_samples.append({'sample_index':len(self.r3_resource_samples)+1,
    'scope':'allocation_boundary_not_continuous_peak','post_cleanup':bool(self.cleanup_complete),
    'elapsed_seconds':checked.get('elapsed_seconds'),'host_memory_current_bytes':checked.get('memory_current'),
    'host_memory_peak_bytes':checked.get('host_memory_peak_bytes'),
    'gpu_memory_current_bytes':checked.get('GPU_used_bytes'),'gpu_memory_peak_bytes':None,
    'unknown_compute_processes_denied':True})
  return checked
 def prepare_r3_sampler_affinity_before_device_init(self,job_id):
  if not self.r3_mode:return None
  affinity_binding=self.r3_binding.get('sampler_affinity_isolation')
  if affinity_binding is None:return None
  if self.r3_affinity_session is not None or self.r3_affinity_api is not None:
   raise ValueError('R3_SAMPLER_AFFINITY_STARTUP_REUSE')
  from .job182_sampler_affinity import (
   ISOLATION_RUN_ID,LinuxThreadAffinityApi,StartupAffinityPreparationError,
   claim_authorized_early_startup,validate_activation)
  validate_activation(affinity_binding,self.pins.get('run_id'))
  expected=self.r3_expected_host
  if (self.r3_binding.get('attempt_id')!=ISOLATION_RUN_ID or
      os.environ.get('SLURM_JOB_ID')!=job_id or
      not isinstance(expected,dict) or expected.get('job_id')!=job_id or
      expected.get('uid')!=os.geteuid() or not isinstance(expected.get('cgroup'),str)):
   raise ValueError('R3_SAMPLER_AFFINITY_ATTEMPT_OR_JOB_BINDING')
  api=None;session=None;inventory=None;stage='claim_pre_torch_bootstrap'
  try:
   early=claim_authorized_early_startup(job_id,self.pins.get('run_id'),expected)
   api=early['api'];session=early['session'];inventory=early['inventory']
   self.r3_affinity_api=api;self.r3_affinity_session=session
   self.r3_affinity_startup_inventory=inventory
   cuda_initialized=bool(torch.cuda.is_initialized())
   if cuda_initialized:raise ValueError('R3_SAMPLER_AFFINITY_CUDA_ALREADY_INITIALIZED')
   post_import=early['after_runtime_import_before_cuda']
   from .io_boundary import write_new
   write_new(self.output.parent/'r3_sampler_affinity_startup.json',{
    'schema':'NLS_R3_SAMPLER_AFFINITY_STARTUP_V2',
    'status':'OWNER_BOUND_BEFORE_RUNTIME_IMPORTS_AND_CUDA',
    'phase':'before_runtime_factory_torch_import',
    'before_runtime_import_inventory':early['before_runtime_import'],
    'before_torch_import_inventory':inventory,
    'after_torch_import_before_cuda_inventory':post_import,
    'parent_apply':early['parent_apply'],'session':session.evidence(),
    'torch_imported_before_bootstrap':early['torch_imported_before_bootstrap'],
    'torch_module_imported_after_bootstrap':True,
    'cuda_initialized_before_device_identity':cuda_initialized,
    'allow_submit':False,'scientific_gates':'HOLD'})
   self.r3_affinity_startup_evidence_written=True
   return session
  except BaseException as wrapped:
   cause=wrapped.cause if isinstance(wrapped,StartupAffinityPreparationError) else wrapped
   if isinstance(wrapped,StartupAffinityPreparationError):
    inventory=wrapped.inventory;session=wrapped.session
   if session is not None:
    self.r3_affinity_api=api;self.r3_affinity_session=session
    self.r3_affinity_startup_inventory=inventory
    if session._parent_prebound and session.parent_restore is None:
     try:session.restore_parent()
     except BaseException as restore_exc:
      restore_error={'type':type(restore_exc).__name__,'message':str(restore_exc)}
     else:restore_error=None
   else:restore_error=None
   from .io_boundary import write_new
   write_new(self.output.parent/'r3_sampler_affinity_startup.json',{
    'schema':'NLS_R3_SAMPLER_AFFINITY_STARTUP_V2',
    'status':'FAILED_BEFORE_DEVICE_IDENTITY_CUDA_INITIALIZATION',
    'phase':stage,'inventory':inventory,
    'session':None if session is None else session.evidence(),
    'first_cause':{'type':type(cause).__name__,'message':str(cause)},
    'owner_restore_error':restore_error,
    'torch_module_imported':True,
    'cuda_initialized_before_device_identity':bool(torch.cuda.is_initialized()),
    'allow_submit':False,'scientific_gates':'HOLD'})
   self.r3_affinity_startup_evidence_written=True
   if cause is wrapped:raise
   raise cause
 def record_r3_sampler_affinity_startup_failure(self,primary):
  session=self.r3_affinity_session
  if (session is None or self.r3_affinity_startup_failure_written or
      self.r3_affinity_evidence_written):return None
  restore_error=None
  if session._parent_prebound and session.parent_restore is None and self.r3_peak_sampler is None:
   try:session.restore_parent()
   except BaseException as exc:
    restore_error={'type':type(exc).__name__,'message':str(exc)}
  from .io_boundary import write_new
  write_new(self.output.parent/'r3_sampler_affinity_startup_failure.json',{
   'schema':'NLS_R3_SAMPLER_AFFINITY_STARTUP_FAILURE_V1',
   'phase':'device_identity_or_first_probe_before_sampler_start',
   'first_cause':{'type':type(primary).__name__,'message':str(primary)},
   'pre_cuda_inventory':self.r3_affinity_startup_inventory,
   'session':session.evidence(),'owner_restore_error':restore_error,
   'sampler_started':self.r3_peak_sampler is not None,
   'allow_submit':False,'scientific_gates':'HOLD'})
  self.r3_affinity_startup_failure_written=True
  return restore_error
 def resource_probe(self,gpu_uuid,pid,job_id):
  from .resources import native_resource_probe
  if self.backend.fixture:raise ValueError('NO_GPU_PROBE_IN_CPU_FIXTURE')
  if not self.r3_mode:return native_resource_probe(gpu_uuid,pid,job_id)
  if self.r3_peak_sampler is not None:raise ValueError('R3_PEAK_INITIAL_PROBE_REUSE')
  from .job_lifecycle import ChildLifetime,native_process_record,validate_process
  expected=self.r3_expected_host
  if (not isinstance(expected,dict) or expected.get('job_id')!=job_id or
      expected.get('uid')!=os.geteuid() or not isinstance(expected.get('cgroup'),str)):
   raise ValueError('R3_PEAK_HOST_IDENTITY_NOT_BOUND')
  parent=native_process_record(pid,gpu_uuid,expected['uid'])
  try:
   # host_identity intentionally has not yet learned the assigned GPU UUID.
   # Bind that later, device_identity-validated UUID alongside the already
   # checked UID/job/cgroup when validating the captured parent record.
   parent_expected={'pid':pid,'start_ticks':parent.get('start_ticks'),
                   'uid':expected['uid'],'job_id':job_id,
                   'gpu_uuid':gpu_uuid,'cgroup':expected['cgroup']}
   validate_process(parent,parent_expected)
   from .job_lifecycle import job_component
   job_component(parent['cgroup'],job_id)
   lifetime=ChildLifetime(parent)
   affinity_session=None;affinity_api=None
   affinity_binding=self.r3_binding.get('sampler_affinity_isolation')
   if affinity_binding is not None:
    from .job182_sampler_affinity import (
     ISOLATION_RUN_ID,validate_activation)
    validate_activation(affinity_binding,self.pins.get('run_id'))
    if self.r3_binding.get('attempt_id')!=ISOLATION_RUN_ID or os.environ.get('SLURM_JOB_ID')!=job_id:
     raise ValueError('R3_SAMPLER_AFFINITY_ATTEMPT_OR_JOB_BINDING')
    affinity_api=self.r3_affinity_api
    affinity_session=self.r3_affinity_session
    if affinity_api is None or affinity_session is None or not affinity_session._parent_prebound:
     raise ValueError('R3_SAMPLER_AFFINITY_NOT_PREPARED_BEFORE_DEVICE_INIT')
    if affinity_api.pid!=pid or affinity_api.cgroup!=parent['cgroup']:
     raise ValueError('R3_SAMPLER_AFFINITY_PARENT_BINDING')
    # The owner session was prepared before device_identity initialized CUDA.
    # New CUDA/NVML helpers inherit that mask and are read back after this probe.
   start=time.monotonic();cpu_start=time.thread_time() if hasattr(time,'thread_time') else time.process_time()
   if self.r3_peak_trace is None:result=native_resource_probe(gpu_uuid,pid,job_id,lifetime)
   else:
    with self.r3_peak_trace.external("initial_boundary","first_resource_check"):result=native_resource_probe(gpu_uuid,pid,job_id,lifetime)
   cpu_end=time.thread_time() if hasattr(time,'thread_time') else time.process_time();end=time.monotonic()
   if affinity_session is not None:
    affinity_session.capture_startup_roster()
   from .r3_peak import PeakSampler
   sampler=PeakSampler(job_id,gpu_uuid,parent['cgroup'],parent,lifetime,
       lambda:native_resource_probe(gpu_uuid,os.getpid(),job_id,lifetime),trace_recorder=self.r3_peak_trace,
       affinity_session=affinity_session)
   sampler.start(result,started=start,ended=end,cpu_seconds=max(0.0,cpu_end-cpu_start))
   self.r3_peak_sampler=sampler
   return result
  except BaseException as primary:
   if self.r3_affinity_session is not None and not self.r3_affinity_evidence_written:
    from .io_boundary import write_new
    self.r3_affinity_start_error={'type':type(primary).__name__,'message':str(primary)}
    if self.r3_peak_sampler is None:
     try:self.r3_affinity_session.restore_parent()
     except BaseException as restore_exc:
      self.r3_affinity_start_error['owner_restore_error']={
       'type':type(restore_exc).__name__,'message':str(restore_exc)}
    write_new(self.output/'r3_sampler_affinity_isolation.json',
     self.r3_affinity_session.evidence()|{'startup_error':self.r3_affinity_start_error})
    self.r3_affinity_evidence_written=True
   if self.r3_peak_sampler is None:
    lifetime=locals().get('lifetime')
    if lifetime is not None:
     failures=lifetime.release_bindings_report()
     if failures:
      from .job_lifecycle import attach_cleanup_failures
      attach_cleanup_failures(primary,failures)
    else:
     binding=getattr(parent,'_nls_binding',None)
     if binding is not None and not binding.closed:
      try:binding.close()
      except BaseException:pass
   raise
 def register_r3_peak_child(self,record):
  if self.r3_mode and not self.backend.fixture:
   if self.r3_peak_sampler is None:raise ValueError('R3_PEAK_SAMPLER_NOT_STARTED')
   self.r3_peak_sampler.register_child(record)
 def close_r3_peak_child(self,record,exit_code):
  if self.r3_mode and not self.backend.fixture:
   if self.r3_peak_sampler is None:raise ValueError('R3_PEAK_SAMPLER_NOT_STARTED')
   self.r3_peak_sampler.close_child(record,exit_code)
 def finalize_r3_peak_sampling(self,post_cleanup=False):
  if not self.r3_mode or self.backend.fixture:return None
  sampler=self.r3_peak_sampler
  summary=None if sampler is None else sampler.finalize(post_cleanup=post_cleanup)
  if (sampler is not None and sampler.affinity_session is not None and
      not self.r3_affinity_evidence_written):
   from .io_boundary import write_new
   from .job182_sampler_affinity import build_archive_evidence
   write_new(self.output/'r3_sampler_affinity_isolation.json',
    build_archive_evidence(sampler.affinity_session,
     sampler_started=sampler.started,cleanup_failures=sampler.cleanup_failures))
   self.r3_affinity_evidence_written=True
  if sampler is not None and not self.r3_peak_evidence_written:
   from .io_boundary import write_new
   # Keep this original evidence object and schema byte-for-byte in shape.
   write_new(self.output/'r3_peak_evidence.json',{
    'schema':'NLS_R3_PEAK_EVIDENCE_ARCHIVE_V1','summary':summary,
    'samples':sampler.rows,'interval_seconds':sampler.interval_seconds,
    'max_gap_seconds':sampler.max_gap_seconds,
    'sampling_overhead_is_in_allocation_wall':True,'allow_submit':False,'scientific_gates':'HOLD'})
   self.r3_peak_evidence_written=True
  if not self.r3_peak_diagnostic_written:
   from .io_boundary import write_new
   from .r3_peak import missing_diagnostic_artifact
   trace=getattr(self,'r3_peak_trace',None)
   if trace is None:
    diagnostic=missing_diagnostic_artifact('R3_DIAGNOSTIC_TRACE_NOT_STARTED')
   else:
    terminal_status=('FAILURE' if summary and summary.get('first_failure') else
                     'NORMAL_COMPLETE' if summary and summary.get('continuous_gpu_peak_complete') else
                     'INCOMPLETE')
    diagnostic=trace.diagnostic_artifact(terminal_status=terminal_status,sampler_summary=summary)
   write_new(self.output/'r3_peak_diagnostic_trace.json',diagnostic)
   self.r3_peak_diagnostic_written=True
  if sampler is None or sampler.finalized:
   from .resources import close_native
   close_native()
  return summary
 def r3_peak_summary(self):
  sampler=self.r3_peak_sampler
  return None if sampler is None or not sampler.finalized else sampler._summary
 def remaining_work_projection(self,stages):
  value=self.projection.assess(self.runtime.ledger.rows,self.backend.fixture,self.backend.tasks,self.backend.completed_remaining)
  self.projection_history=getattr(self,'projection_history',[])+[value];return value
 def activity_metadata(self,name,args):
  if name=='persist_original_m1_readout' and args:
   rows=args[0].get('role_readouts',{}).get('T',[]);task=self.backend.current_task;class_tokens=sum(len(span) for _,span in task['current_candidates']);work={'samples':len(rows)*2,'tokens':len(rows)*class_tokens*2,'steps':0,'role_count':2,'candidate_count':10}
  elif name=='measure_T_reset' and args:
   task=self.backend.current_task;items=len(task['validation']);class_tokens=sum(len(span) for _,span in task['current_candidates']);work={'samples':items,'tokens':items*class_tokens,'steps':0,'role_count':1,'candidate_count':10}
  elif name=='event_readout' and args:
   event=args[0];work={'samples':len(event['roles']['T'])*5,'tokens':0,'steps':0,'comparison_count':5}
  elif name=='persist_arm_endpoint' and len(args)>=3:
   arm,rows,endpoints=args[:3];count=(1 if arm=='Sleep' and 'Hope' in endpoints else 2 if arm=='FakeSleep' else 0);work={'samples':len(rows)*max(1,count),'tokens':0,'steps':0,'comparison_count':count}
  else:work=self.work.get(name,{})
  return self.meta(name)|work
 def meta(self,name,samples=0,tokens=0,steps=0):
  student_work=name in ('KS','KS_update','fresh_current_student','fresh_teacher_targets','active_R_save','active_R_cold_compare','pre_fold_receiver_readout')
  m=self.roles.get('student',self.backend.model) if student_work else self.backend.model
  trainables=sum(p.numel() for p in m.parameters() if p.requires_grad) if m else 0
  slots=sum(t.numel() for n,t in m.named_buffers() if any(x in n for x in ('velocity','.G','.D','_G'))) if m else 0
  return self.pins|{'arm':self.arm,'event':self.event,'layer':'all28','level':'all4','teacher_version':str(self.event)+':frozen_preD','student_version':self.current_steps,'samples':samples,'tokens':tokens,'steps':steps,'trainable_parameters':trainables,'slots':slots,'call_id':name,'ownership':name,'task_index':self.backend.task_index,'preview_seed':self.backend.current_task.get('preview_seed') if self.backend.current_task else None}
 def fixture_policy_rows(self,rows):return [r|{'seconds':.5 if r['category']=='awake' else .01,'measurement_scope':'INJECTED_CPU_NOT_GPU'} for r in rows]
def build_offline(data,pins,output,case='positive'):
 from .synthetic_lm import SyntheticBackend
 b=SyntheticBackend(data,pins,output,json.loads(data['config/backend_fixture.json']),case)
 o=Operations(data,pins,output,b,case)
 # The captured production-fixture path performs a fresh cold child replay.
 # Bind the synthetic allocation tuple before checkpoint capture so the child
 # can compare exact injected job/device/cgroup fields while still checking the
 # real parent PID/start/UID. These values are fixture-only and never reach the
 # production Qwen backend or Slurm identity path.
 o.fixture_allocation={'job_id':'CPU_TEST_JOB_100','gpu_uuid':'CPU_TEST_DEVICE_UUID','cgroup':'/CPU_TEST_CGROUP'}
 return o
def build_production(data,pins,output):
 from .qwen_backend import QwenBackend
 native_pins={k:v for k,v in pins.items() if k!='package_root'}
 o=Operations(data,native_pins,output,QwenBackend(data,native_pins,output))
 from .operational import bind
 locations,start=bind(data,pins,output,pins['package_root']);o.backend.runtime_binding=locations;o.allocation_started=start;return o

def build_d1_production(data,pins,output,attempt,authority,runtime,case='positive'):
 from .qwen_backend import QwenBackend
 native_pins={k:v for k,v in pins.items() if k!='package_root'}
 backend=QwenBackend(data,native_pins,output,d1_val_only=True)
 backend.runtime_binding=runtime
 epoch=runtime['runtime_binding']['allocation_started']
 if runtime['runtime_binding'].get('allocation_started_epoch')!=epoch:
  raise ValueError('D1_FACTORY_SCHEDULER_EPOCH')
 backend.allocation_started=epoch
 o=Operations(data,native_pins,output,backend,case)
 o.allocation_started=epoch
 if o.backend.allocation_started!=o.allocation_started:
  raise ValueError('D1_OPS_BACKEND_SCHEDULER_EPOCH')
 o.d1_mode=True;o.d1_attempt=attempt;o.d1_admission_sha256=authority['admission_sha256']
 o.job_wall_limit_seconds=3600;o.diagnostic_attempt=attempt
 return o

def _configure_diagnostic(o,attempt,authority):
 o.diagnostic_mode=True;o.diagnostic_update_limit=attempt['max_ks_updates'];o.job_wall_limit_seconds=attempt['resources'].get('max_seconds',attempt['resources'].get('max_wall_seconds',3600))
 o.diagnostic_authority=authority;o.diagnostic_attempt=attempt
 return o

def build_diagnostic_fixture(data,pins,output,attempt,authority,case='positive'):
 from .synthetic_lm import SyntheticBackend
 b=SyntheticBackend(data,pins,output,json.loads(data['config/backend_fixture.json']),case)
 o=_configure_diagnostic(Operations(data,pins,output,b,case),attempt,authority)
 o.fixture_allocation={'job_id':'CPU_TEST_JOB_100','gpu_uuid':'CPU_TEST_DEVICE_UUID','cgroup':'/CPU_TEST_CGROUP'}
 if case=='wrong-job':o.fixture_allocation['job_id']='CPU_TEST_FOREIGN_JOB'
 if case=='wrong-device':o.fixture_allocation['gpu_uuid']='CPU_TEST_FOREIGN_DEVICE_UUID'
 if case=='wrong-cgroup':o.fixture_allocation['cgroup']='/CPU_TEST_FOREIGN_CGROUP'
 if case=='wrong-parent':o.child_parent_override='start'
 return o

def build_production_diagnostic(data,pins,output,attempt,authority,phase='driver'):
 from .qwen_backend import QwenBackend
 native_pins={k:v for k,v in pins.items() if k!='package_root'}
 o=Operations(data,native_pins,output,QwenBackend(data,native_pins,output))
 from .operational import bind_diagnostic
 locations,start=bind_diagnostic(data,pins,output,pins['package_root'],attempt,authority,phase)
 o.backend.runtime_binding=locations;o.allocation_started=start
 return _configure_diagnostic(o,attempt,authority)
