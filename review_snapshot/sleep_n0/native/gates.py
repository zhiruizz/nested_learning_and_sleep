"""Closed auditable gate implementations; no captured callable/closure is accepted."""
import torch,hashlib,json
from torch import nn

def tensor_pin(t):
 b=bytes(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).tolist())
 return {'dtype':str(t.dtype),'shape':list(t.shape),'sha256':hashlib.sha256(b).hexdigest()}
class OwnedGate(nn.Module):
    def __init__(self,formula,width,value=0.5,weight=None,bias=None):
        super().__init__()
        if formula not in ('fixture_constant','frozen_sigmoid_affine','awake_sigmoid_affine'):raise ValueError('GATE_FORMULA_NOT_AUDITABLE')
        self.formula=formula;self.width=width
        if formula=='fixture_constant':
            v=torch.tensor(value,dtype=torch.float32)
            if not torch.isfinite(v) or v.numel()!=1:raise ValueError('GATE_VALUE')
            self.register_buffer('value',v.clone())
        else:
            if weight is None or bias is None or list(weight.shape)!=[width] or bias.numel()!=1:raise ValueError('GATE_SHAPE')
            if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():raise ValueError('GATE_NONFINITE')
            if formula=='awake_sigmoid_affine':
                self.weight=nn.Parameter(weight.detach().clone());self.bias=nn.Parameter(bias.detach().clone())
                for n,t in [('weight_G',weight),('bias_G',bias),('weight_velocity',weight),('bias_velocity',bias)]:self.register_buffer(n,torch.zeros_like(t))
                self.register_buffer('fill',torch.zeros((),dtype=torch.int64));self.register_buffer('updates',torch.zeros((),dtype=torch.int64))
            else:self.register_buffer('weight',weight.detach().clone());self.register_buffer('bias',bias.detach().clone())
    def forward(self,h):
        if self.formula=='fixture_constant':return self.value.to(h.device)
        return torch.sigmoid(h.to(self.weight.dtype)@self.weight+self.bias).unsqueeze(-1)
    @torch.no_grad()
    def awake_accumulate(self,period,lr,momentum):
        if self.formula!='awake_sigmoid_affine' or period!=16 or lr!=.000625 or momentum!=.5:raise ValueError('RECOVERED_ROUTER_CONTRACT')
        for name in ('weight','bias'):
            p=getattr(self,name)
            if p.grad is None or not torch.isfinite(p.grad).all():raise ValueError('ROUTER_GRADIENT')
            getattr(self,name+'_G').add_(p.grad);p.grad=None
        self.fill.add_(1)
        if int(self.fill)==period:
            for name in ('weight','bias'):
                v=getattr(self,name+'_velocity');g=getattr(self,name+'_G');v.mul_(momentum).add_(g);getattr(self,name).add_(v,alpha=-lr);g.zero_()
            self.fill.zero_();self.updates.add_(1)
    def binding(self):
        return {'formula':self.formula,'width':self.width,'state':{k:tensor_pin(t) for k,t in self.state_dict().items()},'class':'native.gates.OwnedGate','ownership':'registered_parameters_and_owned_clock_buffers' if self.formula=='awake_sigmoid_affine' else 'cloned_registered_frozen_buffers'}
def validate_gate(g,width):
    if type(g) is not OwnedGate or g.width!=width or 'forward' in g.__dict__ or g._forward_hooks or g._forward_pre_hooks or g._backward_hooks:raise ValueError('UNOWNED_OR_UNAUDITED_GATE')
    if g.formula=='fixture_constant':
        if set(g.state_dict())!={'value'} or g.value.dtype!=torch.float32 or g.value.shape!=torch.Size([]):raise ValueError('GATE_STATE_SCHEMA')
    elif g.formula=='awake_sigmoid_affine':
        if set(g.state_dict())!={'weight','bias','weight_G','bias_G','weight_velocity','bias_velocity','fill','updates'}:raise ValueError('GATE_STATE_SCHEMA')
    elif g.formula=='frozen_sigmoid_affine':
        if set(g.state_dict())!={'weight','bias'}:raise ValueError('GATE_STATE_SCHEMA')
    else:raise ValueError('GATE_FORMULA_NOT_AUDITABLE')
def own_gate(g,width):
    validate_gate(g,width)
    # Reconstruct from the closed formula and cloned buffers rather than deepcopying
    # arbitrary hooks, instance methods or extra caller attributes.
    if g.formula=='fixture_constant':return OwnedGate(g.formula,width,value=float(g.value))
    result=OwnedGate(g.formula,width,weight=g.weight,bias=g.bias)
    result.load_state_dict({k:v.detach().clone() for k,v in g.state_dict().items()});return result
