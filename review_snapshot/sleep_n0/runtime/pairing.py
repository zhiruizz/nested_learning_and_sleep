"""Owned tensor snapshots across arm lifecycles; no Python-id proof across processes."""
def pointers(x):
 import torch
 if isinstance(x,torch.Tensor):return {(str(x.device),x.untyped_storage().data_ptr())}
 if isinstance(x,dict):
  out=set()
  for v in x.values():out|=pointers(v)
  return out
 if isinstance(x,(list,tuple)):
  out=set()
  for v in x:out|=pointers(v)
  return out
 return set()
def require_owned_arm(snapshot,previous):
 now=pointers(snapshot)
 if not now:raise ValueError('ARM_SNAPSHOT_EMPTY')
 for old in previous:
  if now & pointers(old):raise ValueError('ARM_SNAPSHOT_ALIAS')
