"""Concrete protected model consumer. Not invoked by any offline fixture.
POSIX capture guarantees exact owned consumed bytes, not hostile-host isolation.
"""
import json,os,pathlib,torch
from .native_backend import NativeBackend
from .protected_readers import ProtectedBundle,ProtectedBlob
from .metadata_binding import normalize,bases
from .interfaces import UnconfiguredScience
class TokenizerAdapter:
 def __init__(self,raw,eos,pad,bos):self.raw=raw;self.eos_token_id=eos;self.pad_token_id=pad;self.bos_token_id=bos
 def encode(self,text,add_special_tokens=False):
  if add_special_tokens:raise ValueError('BOS_INSERTION_NOT_AUTHORIZED')
  return self.raw.encode(text,add_special_tokens=False).ids

def require_recipe(data):
 from .recipe_authority import require_approval
 r,_=require_approval(data)
 if json.loads(data['config/j2a_spec.json']).get('production_prerequisites_state')!='SUPERVISOR_SIGNED':raise UnconfiguredScience('CLOSED_PRODUCTION_PREREQUISITES_BEFORE_MODEL_GPU')
 t=r['teacher_sampler']
 if t['algorithm']!='source-owned raw categorical torch.multinomial' or t['temperature']!=1 or t['top_p']!=1 or t['top_k']!=0 or t['max_new_tokens']!=64 or t['processors'] or t['repetition_penalty']!=1:raise UnconfiguredScience('UNSUPPORTED_TEACHER_RECIPE_BEFORE_MODEL_ACTION')
 if r['prefix']['rule'] not in ('uniform_teacher_nonEOS_prefix','uniform_nonempty_teacher_suffix') or r['SFT_group']!='all_P_F':raise UnconfiguredScience('UNSUPPORTED_APPROVED_RECIPE')
 return r
class QwenBackend(NativeBackend):
 def __init__(self,data,pins,output,d1_val_only=False):
  # Constructor is pure; no actual root/file/model/tokenizer access.
  recipe=json.loads(data['config/recipe.json']);super().__init__(data,pins,output,recipe,False);self.metadata=normalize(data);self.eos=self.pad=self.metadata['declared_token_ids']['eos_token'];self.tokenizer=None;self.d1_val_only=bool(d1_val_only)
 def load(self):
  require_recipe(self.data)
  runtime=getattr(self,'runtime_binding',None)
  if runtime is None:raise UnconfiguredScience('RUNTIME_LOCATIONS_NOT_BOUND_BEFORE_OPEN')
  # `Operations.bind_runtime` follows the captured assigned-device/resource
  # check. Keep the protected project blobs unopened until that checked object
  # is present; recipe approval alone is not resource authorization.
  self.require_allocation()
  if not self.d1_val_only:
   protected=('config/production_bases.pt','private_inputs/task0_preflight_val.jsonl')
   deferred=getattr(self.data,'deferred',None)
   materialize=getattr(self.data,'materialize',None)
   if not isinstance(deferred,set) or not set(protected)<=deferred or not callable(materialize):
    raise ValueError('J2A_PROTECTED_ASSETS_NOT_DEFERRED_BEFORE_RESOURCE_CHECK')
   materialize(*protected)
  from .proposed_spans import from_approved
  self.span_policy=from_approved(self.data) if 'generated_span_policy' in self.recipe else None
  import random
  torch.manual_seed(401);torch.cuda.manual_seed_all(401);random.seed(401)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True);torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','6')))
  small=ProtectedBundle.capture(pathlib.Path(runtime['model_root']),self.metadata['files'])
  config=small.json('config.json');generation=small.json('generation_config.json');tokcfg=small.json('tokenizer_config.json')
  if config['hidden_size']!=1024 or config['num_hidden_layers']!=28 or config['model_type']!='qwen3':raise ValueError('PROTECTED_MODEL_METADATA')
  from tokenizers import Tokenizer
  raw=small.tokenizer(Tokenizer,{'strings':self.metadata['declared_token_strings'],'ids':self.metadata['declared_token_ids']})
  self.tokenizer=TokenizerAdapter(raw,self.eos,self.pad,None)
  from transformers import AutoConfig,AutoModelForCausalLM
  args=dict(config);kind=args.pop('model_type');cfg=AutoConfig.for_model(kind,**args)
  # No from_pretrained/path reopen/cache/discovery/network/custom remote code.
  model=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.bfloat16,attn_implementation='eager',trust_remote_code=False)
  desc=self.metadata['weight_descriptor_only'];blob=ProtectedBlob.capture(pathlib.Path(runtime['model_root'])/'model.safetensors',{'bytes':desc['bytes'],'sha256':desc['sha256']})
  from safetensors.torch import load as load_bytes
  state=blob.consume(load_bytes);missing,unexpected=model.load_state_dict(state,strict=False)
  if unexpected or (missing and not (missing==['lm_head.weight'] and cfg.tie_word_embeddings)):raise ValueError('EXACT_PROTECTED_STATE_KEYS')
  model.tie_weights();del state,blob
  self.model=model.to('cuda:0').eval()
  if self.d1_val_only:
   from .d1_task_source import load_task0_val
   task,summary=load_task0_val(self.data,self.tokenizer,self.recipe,
       receipt_sha256=json.loads(self.data['config/d1_attempt.json'])['val_receipt_sha256'],
       projection_root=pathlib.Path(runtime['deployment_root']))
   self.tasks=[task];self.current_task=task;self.task_index=0;self.d1_val_summary=summary
  else:
   from .task_source import load_tasks,TaskSource
   self.task_source=TaskSource(getattr(self,'m2_audit',None))
   self.tasks=load_tasks(self.data,self.tokenizer,self.recipe,runtime,audit=getattr(self,'m2_audit',None));self.current_task=self.tasks[0]
  self.base_model_declarations={'config_ids':{k:config.get(k) for k in ('bos_token_id','eos_token_id','pad_token_id')},'generation_ids':{k:generation.get(k) for k in ('bos_token_id','eos_token_id','pad_token_id')},'effective_tokenizer_ids':{'bos':None,'eos':self.eos,'pad':self.pad},'consumed_small_sha':{k:b.anchor['sha256'] for k,b in small.blobs.items()}}
  return self.model
 def basis_provider(self):return bases(self.data,device=next(self.model.parameters()).device)
