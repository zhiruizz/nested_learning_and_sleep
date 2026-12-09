"""Device/dtype-aware owned snapshots and injected/native RNG providers; CPU tested only."""
import copy,random,torch,io,hashlib

def owned(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:owned(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return type(x)(owned(v) for v in x)
 return copy.deepcopy(x)
class TorchRNG:
 def __init__(self,device='cpu'):self.device=device
 def capture(self):
  x={'cpu':torch.get_rng_state().clone(),'python':random.getstate(),'device':self.device,'cuda':None}
  if self.device.startswith('cuda'):x['cuda']=torch.cuda.get_rng_state(self.device).cpu().clone()
  return x
 def validate(self,x):
  if x['device']!=self.device:raise ValueError('RNG_DEVICE_BINDING')
  torch.Generator(device='cpu').set_state(x['cpu'].clone());random.Random().setstate(x['python'])
  if self.device.startswith('cuda'):
   if x['cuda'] is None:raise ValueError('MISSING_CUDA_RNG')
   torch.Generator(device=self.device).set_state(x['cuda'].clone())
  elif x['cuda'] is not None:raise ValueError('UNEXPECTED_CUDA_RNG')
 def apply(self,x):
  self.validate(x);torch.set_rng_state(x['cpu']);random.setstate(x['python'])
  if self.device.startswith('cuda'):torch.cuda.set_rng_state(x['cuda'],self.device)

def capture(model,context,provider,optimizer=None):
 if provider.device.startswith('cuda') and any(not context.get(k) for k in ('job_id','gpu_uuid','source_pin','spec_pin','input_pin')):raise ValueError('CUDA_CHECKPOINT_IDENTITY_CONTEXT_REQUIRED')
 params=dict(model.named_parameters());owned_names=set(context['owned_names'])
 if {n for n,p in params.items() if p.requires_grad}!=owned_names:raise ValueError('CHECKPOINT_OWNERSHIP')
 return {'state':owned(model.state_dict()),'grads':{n:None if p.grad is None else owned(p.grad) for n,p in params.items()},'flags':{n:p.requires_grad for n,p in params.items()},'map':{n:{'device':str(t.device),'dtype':str(t.dtype),'shape':list(t.shape)} for n,t in model.state_dict().items()},'context':copy.deepcopy(context),'RNG':owned(provider.capture()),'optimizer':None if optimizer is None else owned(optimizer.state_dict())}

def restore(model,saved,context,provider,optimizer=None):
 current=model.state_dict();params=dict(model.named_parameters())
 if saved['context']!=context or set(current)!=set(saved['state']) or set(params)!=set(saved['flags']) or set(params)!=set(saved['grads']):raise ValueError('DEVICE_CHECKPOINT_CONTEXT_NAMES')
 if {n for n,f in saved['flags'].items() if f}!=set(context['owned_names']) or any(type(f)!=bool for f in saved['flags'].values()):raise ValueError('DEVICE_CHECKPOINT_FLAGS')
 def validate(x):
  if isinstance(x,torch.Tensor) and x.is_floating_point() and not torch.isfinite(x).all():raise ValueError('DEVICE_CHECKPOINT_NONFINITE')
  if isinstance(x,dict):
   for v in x.values():validate(v)
  if isinstance(x,(list,tuple)):
   for v in x:validate(v)
 validate(saved)
 for n,t in current.items():
  meta={'device':str(t.device),'dtype':str(t.dtype),'shape':list(t.shape)}
  if saved['map'][n]!=meta or saved['state'][n].shape!=t.shape or saved['state'][n].dtype!=t.dtype:raise ValueError('DEVICE_DTYPE_MAP')
 for n,g in saved['grads'].items():
  if g is not None and (g.shape!=params[n].shape or g.dtype!=params[n].dtype):raise ValueError('DEVICE_GRAD_SLOT')
 provider.validate(saved['RNG'])
 if (optimizer is None)!=(saved['optimizer'] is None):raise ValueError('OPTIMIZER_PRESENCE')
 # Validate optimizer state on an isolated clone before touching destination.
 if optimizer is not None:copy.deepcopy(optimizer).load_state_dict(owned(saved['optimizer']))
 staged={n:t.to(current[n].device).clone() for n,t in saved['state'].items()};backup=capture(model,context,provider,optimizer);ids={n:id(p) for n,p in params.items()}
 def apply(x,states):
  with torch.no_grad():
   for n,t in current.items():t.copy_(states[n])
  for n,p in params.items():p.requires_grad_(x['flags'][n]);p.grad=None if x['grads'][n] is None else x['grads'][n].to(p.device).clone()
  if optimizer is not None:optimizer.load_state_dict(owned(x['optimizer']))
  provider.apply(x['RNG'])
 try:apply(saved,staged)
 except BaseException:apply(backup,{n:t.to(current[n].device) for n,t in backup['state'].items()});raise
 if ids!={n:id(p) for n,p in model.named_parameters()}:raise ValueError('PARAMETER_REBOUND')

def encode(snapshot):
 b=io.BytesIO();torch.save(snapshot,b);v=b.getvalue();return v,{'sha256':hashlib.sha256(v).hexdigest(),'bytes':len(v)}
def decode(b,receipt):
 if hashlib.sha256(b).hexdigest()!=receipt['sha256'] or len(b)!=receipt['bytes']:raise ValueError('DEVICE_CHECKPOINT_BYTES')
 return torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
