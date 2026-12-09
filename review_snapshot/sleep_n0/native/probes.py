"""Shared targeted native probe for explicit model forward; no real-model call here."""
import torch
from .cms import assert_registry
from .checkpoint import digest

def targeted(model,forward,transaction):
 nodes=assert_registry(model);base_before={n:digest(p) for n,p in model.named_parameters() if '.nodes.' not in n}
 y=forward(model);cot=torch.linspace(.25,1.,y.numel(),device=y.device,dtype=torch.float32).reshape(y.shape)
 (y.float()*cot).mean().backward()
 pregrad={f'{n.layer}:{n.level}':n.F.grad.detach().cpu().clone() for n in nodes}
 if any(torch.count_nonzero(v)==0 for v in pregrad.values()):raise ValueError('TARGETED_F_GRAD_ZERO')
 for n in nodes:n.accumulate_and_wake(.001)
 model.cms_clocks.advance();teacher,student=transaction.prepare('N0-targeted-D',0,list(range(28)),.001)
 pending={str(l):model.model.layers[l].mlp.nodes[0].D.detach().cpu().clone() for l in range(28)}
 if any(torch.count_nonzero(v)==0 for v in pending.values()):raise ValueError('TARGETED_PENDING_D_ZERO')
 target=student.model.layers[0].mlp;receiver=target.nodes[1]
 with torch.no_grad():receiver.R.copy_(torch.arange(receiver.R.numel(),device=receiver.R.device).reshape(receiver.R.shape)/65536)
 before=forward(student).detach().cpu().clone();non_target={n:digest(p) for n,p in student.state_dict().items() if n not in {'model.layers.0.mlp.nodes.1.'+k for k in ('P','R','receiver_enabled')}}
 target.fold(1,target.binding_for(1));after=forward(student).detach().cpu().clone()
 if not torch.allclose(before,after,atol=2e-6,rtol=2e-5):raise ValueError('FULL_FORWARD_FOLD_FAILED')
 if non_target!={n:digest(p) for n,p in student.state_dict().items() if n not in {'model.layers.0.mlp.nodes.1.'+k for k in ('P','R','receiver_enabled')}}:raise ValueError('NON_TARGET_FOLD_CHANGED')
 if base_before!={n:digest(p) for n,p in model.named_parameters() if '.nodes.' not in n}:raise ValueError('BASE_CHANGED')
 return {'F_preupdate_gradients':pregrad,'pending_D':pending,'teacher_forward':forward(teacher).detach().cpu().clone(),'student_fold_before':before,'student_fold_after':after,'fold_receiver_disabled':not bool(receiver.receiver_enabled),'scope':'TARGETED_MODEL_NATIVE_PROBE_NOT_M1'}
