"""Shared raw causal LM sampling/scoring. No Transformers generation processors."""
import torch,hashlib
from .interfaces import validate_span
from .shared_seeds import SeedTable
from .proposed_spans import active
class LanguagePolicy:
 def __init__(self,owner,eos,pad,recipe,logits,span_policy=None):self.span_policy=span_policy;self.table=SeedTable(401,owner['route']['conditional_event_plan']);self.seeds=self.table.seeds;self.eos=eos;self.pad=pad;self.recipe=recipe;self.logits=logits
 def seed_receipt(self):return self.table.receipt()
 def sample(self,model,prefix,key,draw_id,version,route,teacher_pin):
  if not prefix:raise ValueError('NONEMPTY_APPROVED_CONTEXT_REQUIRED')
  g=torch.Generator(device='cpu').manual_seed(self.seeds[key]);context=list(prefix);zs=[];lps=[];completion=[]
  with torch.no_grad():
   for _ in range(64):
    from .row_math import row_log_softmax
    z=self.logits(model,context)[-1].float();lp=row_log_softmax(z)
    if not torch.isfinite(z).all():raise ValueError('RAW_NONFINITE_LOGITS')
    token=int(torch.multinomial(lp.exp().cpu(),1,generator=g));completion.append(token);zs.append(z.cpu().clone());lps.append(lp[token].cpu().clone());context.append(token)
    if token==self.eos:break
  r={'source':'generated','id':draw_id,'draw_key':list(key),'seed':self.seeds[key],'tokens':context+[self.pad,self.pad],'attention':[1]*len(context)+[0,0],'prefix_mask':[1]*len(prefix)+[0]*(len(completion)+2),'prefix_ids':list(prefix),'completion':completion,'eos':self.eos,'pad':self.pad,'route':route,'student_version':version,'teacher_pin':teacher_pin,'temperature':1.,'top_p':1.,'processors':[],'sampled_logits':torch.stack(zs),'sampled_logprobs':torch.stack(lps),'EOS_observed':completion[-1]==self.eos,'generator_after':g.get_state().clone()}
  r['termination_reason']='EOS' if r['EOS_observed'] else 'LENGTH_CAP';r['right_censored']=not r['EOS_observed']
  if self.span_policy is not None:active(r,self.span_policy)
  if r['EOS_observed']:validate_span(r['tokens'],r['attention'],r['prefix_mask'],r['eos'],r['pad'])
  return r
 def causal_logits(self,model,r,*,activation_recompute=False):
  positions=active(r,self.span_policy);targets={i-1 for i in positions};values=[]
  for i in range(len(r['tokens'])):
   if i in targets:
    if activation_recompute:
     from torch.utils.checkpoint import checkpoint
     device=next(model.parameters()).device
     prefix=torch.tensor(r['tokens'][:i+1],device=device,dtype=torch.long)
     z=checkpoint(lambda token_ids:self.logits(model,token_ids),prefix,use_reentrant=False,preserve_rng_state=True)
     values.append(z[-1].float())
    else:values.append(self.logits(model,r['tokens'][:i+1])[-1].float())
   else:values.append(torch.zeros_like(r['sampled_logits'][0],device=next(model.parameters()).device))
  return torch.stack(values)
 def check_behavior_score(self,z,r):
  a=active(r,self.span_policy);q=z.detach()[torch.tensor(a,device=z.device)-1];q_cpu=q.detach().contiguous().cpu()
  if not torch.equal(q_cpu,r['sampled_logits']):raise ValueError('ACTUAL_BEHAVIOR_SCORE_LOGITS_MISMATCH')
  from .row_math import row_log_softmax
  tok=torch.tensor(r['completion'],device=q.device);lp=row_log_softmax(q)[torch.arange(len(a),device=q.device),tok].cpu()
  if not torch.equal(lp,r['sampled_logprobs']):raise ValueError('ACTUAL_BEHAVIOR_SCORE_PROB_MISMATCH')
  raw=q_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
  attestation={'actual_behavior_logits_byte_equal':True,'sampled_logprobs_byte_equal':True,'dtype':str(q_cpu.dtype),'shape':list(q_cpu.shape),'raw_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
  previous=r.get('_sampled_logits_attestation')
  if previous is not None and previous!=attestation:raise ValueError('SAMPLED_LOGITS_ATTESTATION_CHANGED')
  r['_sampled_logits_attestation']=attestation
 def offline_batch(self,selected,u):return [selected[(4*u+j)%len(selected)] for j in range(4)]
 def student_context(self,teacher):
  rule=self.recipe['prefix']['rule'];n=len(teacher['completion'])-1
  if rule=='synthetic_zero_cut':cut=0
  elif rule=='uniform_teacher_nonEOS_prefix':
   g=torch.Generator(device='cpu');g.set_state(teacher['generator_after']);cut=int(torch.randint(0,n+1,(1,),generator=g))
  elif rule=='uniform_nonempty_teacher_suffix':
   from .proposed_spans import teacher_suffix
   if self.span_policy is None:raise ValueError('PROPOSED_PREFIX_DISABLED')
   if 'stored_prefix_cut' not in teacher:teacher['stored_prefix_cut']=teacher_suffix(teacher)[0]
   cut=teacher['stored_prefix_cut']
  else:raise ValueError('UNAPPROVED_PREFIX_RULE')
  return teacher['prefix_ids']+teacher['completion'][:cut],teacher['completion'][cut:]
 def selection_norm(self,model,r,names):
  named=dict(model.named_parameters());old={n:p.requires_grad for n,p in named.items()}
  if not names or not set(names)<=set(named):raise ValueError('SFT_PARAMETER_GROUP')
  try:
   for n,p in named.items():p.requires_grad_(n in names)
   z=self.causal_logits(model,r);self.check_behavior_score(z,r);a=active(r,self.span_policy);ix=torch.tensor(a,device=z.device)-1;tok=torch.tensor(r['completion'],device=z.device)
   from .row_math import row_log_softmax
   loss=-row_log_softmax(z)[ix,tok].mean();grads=torch.autograd.grad(loss,[named[n] for n in names],allow_unused=False)
   return float(torch.sqrt(sum(g.float().square().sum() for g in grads))),{n:g.detach().cpu().clone() for n,g in zip(names,grads)}
  finally:
   for n,p in named.items():p.requires_grad_(old[n])
