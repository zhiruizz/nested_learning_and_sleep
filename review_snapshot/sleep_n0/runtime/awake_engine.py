"""Native task-local200 wake, parameterized only by a bound recipe. No default rates."""
import torch
from nls.native.cms import assert_registry,PERIODS
class AwakeEngine:
 def __init__(self,model,recipe):self.model=model;self.recipe=recipe
 def step(self,s,loss,capture_gradients=False):
  if not 1<=s<=200:raise ValueError('TASK_LOCAL_WAKE_STEP')
  r=self.recipe
  if r['router_boundary']!='carry_to_next_task_local_period':raise ValueError('ROUTER_BOUNDARY_NOT_BOUND')
  loss.backward()
  grads={n:p.grad.detach().cpu().clone() for n,p in self.model.named_parameters() if p.requires_grad and p.grad is not None} if capture_gradients else None
  for n in assert_registry(self.model):
   n.accumulate_and_wake(r['F_lr'],r['F_momentum'])
   if s<200 and s%PERIODS[n.level]==0:n.compute_pending(r['P_lr'][n.level]);n.commit_persistent()
  with torch.no_grad():
   for layer in self.model.model.layers:
    for g in layer.mlp.gates:
     if g.formula!='awake_sigmoid_affine':raise ValueError('RETAINED_TRAINABLE_ROUTER_REQUIRED')
     for name in ('weight','bias'):
      p=getattr(g,name)
      if p.grad is None or not torch.isfinite(p.grad).all():raise ValueError('ROUTER_GRADIENT')
      getattr(g,name+'_G').add_(p.grad);p.grad=None
     g.fill.add_(1)
     if s%16==0:
      for name in ('weight','bias'):
       v=getattr(g,name+'_velocity');v.mul_(.5).add_(getattr(g,name+'_G'));getattr(g,name).add_(v,alpha=-.000625);getattr(g,name+'_G').zero_()
      g.fill.zero_();g.updates.add_(1)
  self.model.cms_clocks.advance();return grads
 def run(self,batches,loss_fn,peak_fn,measure=None,metadata=None):
  rows=[];peaks={};router_first=None
  if len(batches)!=200:raise ValueError('FROZEN_200_BATCHES')
  for s,b in enumerate(batches,1):
   def update():
    loss=loss_fn(b)
    if not torch.isfinite(loss):raise ValueError('NONFINITE_AWAKE_LOSS')
    self.step(s,loss);return float(loss.detach())
   if s==16:router_first=int(self.model.model.layers[0].mlp.gates[0].fill)+1
   value=measure('awake','awake_update',update,metadata=metadata('awake_update',1,len(b['tokens']),1)) if measure else update()
   rows.append({'step':s,'id':b['id'],'tokens':len(b['tokens']),'loss':value})
   if s in (50,100,150,200):peaks[s]=measure('scoring','awake_val_peak',lambda:peak_fn(s),metadata=metadata('awake_val_peak')) if measure else peak_fn(s)
  nodes=assert_registry(self.model)
  if [int(nodes[i].accum_count) for i in range(4)]!=[8,8,200,200]:raise ValueError('TASK200_PENDING_COUNTS')
  return {'router_first_update_consumed':router_first,'rows':rows,'peaks':peaks,'steps':200,'tokens':sum(x['tokens'] for x in rows),'periodic_P_commits':[int(nodes[i].commit_count) for i in range(4)],'pending_counts':[int(nodes[i].accum_count) for i in range(4)],'router_fill':int(self.model.model.layers[0].mlp.gates[0].fill)}
