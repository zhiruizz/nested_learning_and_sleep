"""Concrete source-owned native model/task operations; data supplied only after entry authorization."""
import torch,copy,io,os,json,hashlib,pathlib,random
from nls.native.cms import assert_registry
from nls.native.model_adapter import attach_all28
from nls.native.gates import OwnedGate
from nls.native.transaction import Transactions
from nls.native.device_checkpoint import capture,restore,TorchRNG
from nls.native.checkpoint import capture as capture_native
from .awake_engine import AwakeEngine
from .scoring import rank_classes
class NativeBackend:
 def __init__(self,data,pins,output,recipe,fixture=False):
  self.data=data;self.pins=pins;self.output=pathlib.Path(output);self.recipe=recipe;self.fixture=fixture;self.model=None;self.provider=TorchRNG('cpu' if fixture else 'cuda:0');self.tasks=[];self.task_index=0;self.current_task=None;self.role_scope='SYNTHETIC_TRAIN_ONLY' if fixture else 'BOUND_TRAIN_VAL_ONLY';self._stores=[];self.completed_remaining=0;self._archive_baseline_state=None;self._archive_baseline_ref=None;self.m2_audit=None;self.task_source=None
 def bind_allocation(self,identity):
  # Only the source-owned parent Context or fresh checked child result calls this.
  # Allocation authority is distinct from immutable scientific/source pins.
  from types import MappingProxyType
  from .identity import FINGERPRINT
  from .job_lifecycle import job_component,validate_process
  import math,re
  if self.fixture:raise ValueError('FIXTURE_CANNOT_BIND_PHYSICAL_ALLOCATION')
  if getattr(self,'_checked_allocation',None) is not None:raise ValueError('CHECKED_ALLOCATION_REBIND_REFUSED')
  runtime=getattr(self,'runtime_binding',None)
  if runtime is None:raise ValueError('CHECKED_ALLOCATION_RUNTIME_BINDING_REQUIRED')
  if runtime.get('status')!='RUNTIME_SCHEDULER_BOUND_PENDING_DEVICE':raise ValueError('CHECKED_ALLOCATION_STATIC_SIGNATURE_REQUIRED')
  owner=runtime['owner'];r=identity.get('resources',{})
  if identity.get('owner')!=owner['user'] or identity.get('uid')!=owner['uid'] or identity.get('host','').split('.')[0]!=owner['host'] or identity.get('host_fingerprint')!=FINGERPRINT or owner['fingerprint']!=FINGERPRINT:raise ValueError('CHECKED_ALLOCATION_OWNER_HOST')
  job=identity.get('job_id');uuid=identity.get('gpu_uuid');job_component(identity.get('cgroup',''),job)
  if not isinstance(uuid,str) or not re.fullmatch(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',uuid) or identity.get('device')!='cuda:0' or '5090' not in identity.get('gpu_name',''):raise ValueError('CHECKED_ALLOCATION_DEVICE')
  started=identity.get('allocation_started')
  if type(started) not in (int,float) or not math.isfinite(started) or started<=0:raise ValueError('CHECKED_ALLOCATION_START')
  if r.get('owner_processes_checked') is not True or r.get('unknown_processes_denied') is not True or r.get('gpu_count')!=1 or r.get('pid')!=os.getpid() or r.get('job_id')!=job or r.get('gpu_uuid')!=uuid:raise ValueError('CHECKED_ALLOCATION_RESOURCE_BINDING')
  records=r.get('process_identity_records',[]);own=[p for p in records if p.get('pid')==r['pid']]
  if len(own)!=1:raise ValueError('CHECKED_ALLOCATION_OWN_PROCESS_REQUIRED')
  process={k:own[0][k] for k in ('pid','start_ticks','uid','job_id','gpu_uuid','cgroup')}
  validate_process(process,process|{'uid':owner['uid'],'job_id':job,'gpu_uuid':uuid})
  if process['cgroup']!=identity['cgroup']:raise ValueError('CHECKED_ALLOCATION_CGROUP_CHANGED')
  from .operational import finalize_runtime_binding
  checked_runtime=finalize_runtime_binding(runtime,identity,process)
  runtime['status']='RUNTIME_BOUND_SAME_JOB'
  runtime['runtime_binding']=checked_runtime
  self._checked_process=MappingProxyType(process)
  self._checked_allocation=MappingProxyType({k:identity[k] for k in ('owner','uid','host','host_fingerprint','job_id','gpu_uuid','device','gpu_name','cgroup','allocation_started')})
  self._checked_runtime_binding=MappingProxyType(checked_runtime)
  return dict(self._checked_allocation)
 def require_allocation(self):
  if self.fixture:return None
  value=getattr(self,'_checked_allocation',None)
  if value is None:raise ValueError('CHECKED_ALLOCATION_REQUIRED_BEFORE_BACKEND_ACTION')
  return value
 def allocation_context(self):
  value=self.require_allocation()
  return {} if self.fixture else {k:value[k] for k in ('job_id','gpu_uuid')}
 def checked_process(self):
  self.require_allocation()
  if self.fixture:raise ValueError('FIXTURE_HAS_NO_PHYSICAL_PROCESS_AUTHORITY')
  return dict(self._checked_process)
 def checked_runtime_binding(self):
  self.require_allocation()
  return dict(self._checked_runtime_binding)
 def persist(self,name,x):
  original=x
  if name=='initial_Hope.pt':
   if not isinstance(x,dict) or 'state' not in x:raise ValueError('ARCHIVE_BASE_SNAPSHOT')
  elif name.startswith('roles_') and name.endswith('.pt'):
   if self._archive_baseline_ref is None:raise ValueError('ARCHIVE_BASE_NOT_READY')
   from .compact_archive import encode_roles
   x=encode_roles(x,self._archive_baseline_ref,self._archive_baseline_state)
  elif name.startswith(('initial_','end_')) and name.endswith('.pt'):
   if self._archive_baseline_ref is None:raise ValueError('ARCHIVE_BASE_NOT_READY')
   from .compact_archive import encode_snapshot
   x=encode_snapshot(x,self._archive_baseline_ref,self._archive_baseline_state)
  elif name.startswith('terminal_') and name.endswith('.pt'):
   if self._archive_baseline_ref is None:raise ValueError('ARCHIVE_BASE_NOT_READY')
   from .compact_archive import encode_snapshot
   if not isinstance(x,dict) or not isinstance(x.get('snapshot'),dict):raise ValueError('ARCHIVE_TERMINAL_SNAPSHOT')
   x=dict(x)|{'snapshot':encode_snapshot(x['snapshot'],self._archive_baseline_ref,self._archive_baseline_state)}
  b=io.BytesIO();torch.save(x,b);v=b.getvalue();self.output.mkdir(parents=True,exist_ok=True);fd=os.open(self.output/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
  with os.fdopen(fd,'wb') as f:f.write(v);f.flush();os.fsync(f.fileno())
  result={'file':name,'sha256':hashlib.sha256(v).hexdigest(),'bytes':len(v)}
  if name=='initial_Hope.pt':
   from .compact_archive import state_digest
   self._archive_baseline_state=original['state']
   self._archive_baseline_ref={'path':'initial_Hope.pt','file_sha256':result['sha256'],'state_sha256':state_digest(self._archive_baseline_state)}
  return result
 def state_hash(self,state):
  h=hashlib.sha256()
  for n,t in state.items():h.update(n.encode()+b'\0');h.update(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
  return h.hexdigest()
 def context(self):return self.pins|self.allocation_context()|{'owned_names':[n for n,p in self.model.named_parameters() if p.requires_grad],'transaction_book':self.tx.export(),'role_scope':self.role_scope}
 def snapshot(self):return capture(self.model,self.context(),self.provider)
 def logits(self,m,ids):
  device=next(m.parameters()).device
  if isinstance(ids,torch.Tensor):
   if ids.ndim==1:x=ids.unsqueeze(0)
   elif ids.ndim==2 and ids.shape[0]==1:x=ids
   else:raise ValueError('LOGIT_PREFIX_TENSOR_SHAPE')
   if x.dtype!=torch.long or x.device!=device:raise ValueError('LOGIT_PREFIX_TENSOR_BINDING')
  else:x=torch.tensor([ids],device=device,dtype=torch.long)
  return m(input_ids=x).logits[0]
 def probe(self,m):return self.logits(m,self.current_task['probe_ids'])
 def attach(self):
  self.require_allocation()
  width=self.model.config.hidden_size;self.bare=self.probe(self.model).detach().clone();bases=self.basis_provider();gates=[[OwnedGate('awake_sigmoid_affine',width,weight=torch.zeros(width,device=next(self.model.parameters()).device),bias=torch.zeros((),device=next(self.model.parameters()).device)) for _ in range(4)] for _ in range(28)]
  attach_all28(self.model,bases,gates);self.model.eval()
  if not torch.equal(self.bare,self.probe(self.model).detach()):raise ValueError('BARE_ZERO_NATIVE_BYTES')
  self.base_names={n for n,p in self.model.named_parameters() if '.nodes.' not in n and '.gates.' not in n};self.base_sha=self.state_hash({n:p for n,p in self.model.named_parameters() if n in self.base_names})
  self.tx=Transactions(self.model,self.pins['run_id'],self.pins['spec_pin'],self.pins['input_pin']);self.common_context=self.context();self.common=capture(self.model,self.common_context,self.provider);self.common_native=capture_native(self.model,self.tx);self.common_sha=self.state_hash(self.common['state']);return {'nodes':len(assert_registry(self.model)),'bare_zero_equal':True}
 def assert_frozen_base(self):
  if self.state_hash({n:p for n,p in self.model.named_parameters() if n in self.base_names})!=self.base_sha:raise ValueError('FROZEN_BACKBONE_PARAMETER_SHA_CHANGED')
  return True
 def reset_common(self,arm):
  expected=self.allocation_context()
  if any(self.common_context.get(k)!=v for k,v in expected.items()):raise ValueError('CHECKED_COMMON_ALLOCATION_CONTEXT')
  restore(self.model,self.common,self.common_context,self.provider);self.tx.import_book(self.common_native['book']);self.current_task=self.tasks[0];self.task_index=0;self.last_wake=None
  snap=self.snapshot();ptrs={v.untyped_storage().data_ptr() for v in snap['state'].values()}
  if any(ptrs&{v.untyped_storage().data_ptr() for v in x['state'].values()} for x in self._stores):raise ValueError('ARM_ALIAS')
  self._stores.append(snap)
  if arm=='Hope' and self._archive_baseline_ref is not None:
   from .active_cold import equal
   if not equal(snap,self.common):raise ValueError('HOPE_ARM_DIFFERS_FROM_ARCHIVE_BASE')
   from .io_boundary import write_new
   write_new(self.output/'initial_Hope_arm_archive_reuse.json',{
    'schema':'NLS_R3_HOPE_BASELINE_REUSE_V1','arm':'Hope',
    'archive_base_file':self._archive_baseline_ref['path'],
    'archive_base_file_sha256':self._archive_baseline_ref['file_sha256'],
    'archive_base_state_sha256':self._archive_baseline_ref['state_sha256'],
    'full_snapshot_byte_equal_to_common':True,
    'scope':'CPU_FIXTURE' if self.fixture else 'same_checked_allocation',
    'allow_submit':False,'scientific_gates':'HOLD'})
  else:self.persist('initial_'+arm+'.pt',snap)
  return snap
 def loss(self,m,b):
  ids=b['tokens'];z=self.logits(m,ids);start=b.get('prefix_length',1)
  if not 1<=start<len(ids):raise ValueError('AWAKE_LABEL_SPAN')
  targets=torch.tensor(ids[start:],device=z.device);return torch.nn.functional.cross_entropy(z[start-1:-1],targets)
 def rank_details(self,m,prefix,candidates):
  rows=[];means=[];totals=[];order=[]
  with torch.no_grad():
   for cid,span in candidates:
    # The candidate span is actual encoded class name + exactly one EOS.
    if not span or span[-1]!=self.eos or self.eos in span[:-1]:raise ValueError('CLASS_NAME_EOS_SPAN')
    from .row_math import row_log_softmax
    z=row_log_softmax(self.logits(m,prefix+span));start=len(prefix)
    if start<1:raise ValueError('SCORER_PREFIX')
    values=[float(z[start+j-1,tok]) for j,tok in enumerate(span)];rows.append({'class_id':cid,'includes_EOS':True,'logprobs':values})
    order.append(cid);means.append(sum(values)/len(values));totals.append(sum(values))
  ranked=rank_classes(rows)
  return ranked,{'candidate_order':order,'class_scores':means,'class_totals':totals,'predicted':ranked[0]['class_id']}
 def rank(self,m,prefix,candidates):return self.rank_details(m,prefix,candidates)[0]
 def accuracy(self,m,task,restricted=False,icl=False):
  audit=getattr(self,'m2_audit',None)
  if audit is not None and audit.active:
   # Refuse before touching validation rows, labels, or predictions.
   audit.observe('NativeBackend.accuracy','validation')
  candidates=task['current_candidates'] if restricted else task['seen_candidates'];preds=[]
  examples=[]
  if icl:
   for cid,_ in candidates:
    pool=[r for r in task['icl_train'] if r['label']==cid and r['split']=='train']
    if len(pool)<4:raise ValueError('ICL_FOUR_TRAIN_PER_CLASS')
    examples.extend(pool[:4])
  detailed=[]
  for row in task['validation']:
   if restricted and row['label'] not in {cid for cid,_ in candidates}:continue
   if row['split']!='val':raise ValueError('EVALUATION_ROLE_DENIED')
   prefix=task['icl_prefix'](examples,row) if icl else row['prefix_ids'];rank,detail=self.rank_details(m,prefix,candidates);record={'id':row['id'],'predicted':rank[0]['class_id'],'label':row['label']};preds.append(record);detailed.append(record|detail)
  if not preds:raise ValueError('EMPTY_VALIDATION')
  return {'accuracy':sum(r['predicted']==r['label'] for r in preds)/len(preds),'predictions':preds,'per_item_scores':detailed,'scope':'synthetic_class_fixture' if self.fixture else 'validation_diagnostic_not_formal_TEST'}
 def accuracy_for_candidates(self,m,task,candidates):
  """Same EOS-inclusive class scorer over a caller-bound candidate prefix."""
  audit=getattr(self,'m2_audit',None)
  if audit is not None and audit.active:
   audit.observe('NativeBackend.accuracy','validation')
  if not isinstance(candidates,list) or not candidates or len(candidates)>150:
   raise ValueError('R3_SCORER_CANDIDATE_SHAPE')
  ids=[cid for cid,_ in candidates]
  if len(ids)!=len(set(ids)):
   raise ValueError('R3_SCORER_DUPLICATE_CLASS')
  for cid,span in candidates:
   if not isinstance(cid,str) or not cid or not isinstance(span,list) or not span or span[-1]!=self.eos or self.eos in span[:-1]:
    raise ValueError('R3_SCORER_EOS_CLASS_SPAN')
  if len(candidates)==150:
   all_candidates=task.get('all_candidates')
   if not isinstance(all_candidates,list) or len(all_candidates)!=150 or candidates!=all_candidates:
    raise ValueError('R3_SCORER_ALL_CLASS_BINDING')
  detailed=[];predictions=[]
  for row in task['validation']:
   if row.get('split')!='val':raise ValueError('EVALUATION_ROLE_DENIED')
   rank,detail=self.rank_details(m,row['prefix_ids'],candidates)
   prediction={'id':row['id'],'predicted':rank[0]['class_id'],'label':row['label']}
   predictions.append(prediction);detailed.append(prediction|detail)
  if not detailed:raise ValueError('R3_SCORER_EMPTY_VALIDATION')
  return {'accuracy':sum(r['predicted']==r['label'] for r in predictions)/len(predictions),
          'predictions':predictions,'per_item_scores':detailed,
          'scope':'CPU_SYNTHETIC_FIXTURE_ONLY' if self.fixture else 'BOUND_TRAIN_VAL_ONLY'}
 def awake(self,arm):
  batches=self.current_task['ordered_batches'];before=[int(n.commit_count) for n in assert_registry(self.model)[:4]];engine=AwakeEngine(self.model,self.recipe['awake']);result=engine.run(batches,lambda b:self.loss(self.model,b),lambda _:self.accuracy(self.model,self.current_task,True)['accuracy'],getattr(self,'measure',None),getattr(self,'metadata',None));self.last_wake=result;result['periodic_P_commit_increments']=[a-b for a,b in zip(result['periodic_P_commits'],before)];result['frozen_backbone_SHA_equal']=self.assert_frozen_base();self.persist('awake_'+arm+'.pt',result);return result
 def selection_names(self,m,sender):
  scope=self.recipe['SFT_group']
  if scope=='all_P_F':return [n for n,p in m.named_parameters() if n.endswith(('.P','.F'))]
  if scope=='fixture_receiver_R':return [n for n,p in m.named_parameters() if n.endswith(f'.nodes.{sender+1}.R')]
  raise ValueError('UNAPPROVED_SFT_GROUP')
 def prefix(self):return list(self.current_task['sleep_context_ids'])
 def finish_arm(self,arm):return self.persist('end_'+arm+'.pt',self.snapshot())
