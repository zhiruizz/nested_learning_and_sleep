"""All28x4 forward state owned; explicit full-MLP parallel additive placement."""
import torch,copy
from torch import nn
from .cms import FixedBasisCMS,ClockBank,assert_registry
from .gates import OwnedGate,own_gate,tensor_pin

class ParallelMLP(nn.Module):
    placement='frozen_full_MLP_output_plus_parallel_linear_coefficients'
    def __init__(self,base,layer,bases,gates,storage_dtype,accum_dtype):
        super().__init__();self.base=base
        self.nodes=nn.ModuleList([FixedBasisCMS(*bases[(layer,i)],layer,i,storage_dtype,accum_dtype) for i in range(4)])
        d=bases[(layer,0)][0].shape[1]
        if not isinstance(gates,(tuple,list)) or len(gates)!=4:raise ValueError('FOUR_OWNED_GATES_REQUIRED')
        self.gates=nn.ModuleList([own_gate(g,d) for g in gates]).to(device=bases[(layer,0)][0].device)
        for p in self.base.parameters():p.requires_grad_(False)
    def binding_for(self,i):
        n=self.nodes[i]
        return {'node':[n.layer,n.level],'basis':tensor_pin(n.A),'fast_basis':tensor_pin(n.A_F),'coefficient_shape':list(n.P.shape),'storage_dtype':str(n.P.dtype),'accumulation_dtype':str(n.G.dtype),'gate':self.gates[i].binding(),'placement':self.placement,'base_class':type(self.base).__module__+'.'+type(self.base).__qualname__,'base_state':{k:tensor_pin(t) for k,t in self.base.state_dict().items()},'receiver_enabled':bool(n.receiver_enabled),'prospective':bool(n.prospective),'fast_disabled':bool(n.fast_disabled)}
    def fold(self,i,binding):
        actual=self.binding_for(i)
        if binding!=actual:raise RuntimeError('WRONG_BASIS_GATE_PLACEMENT_OR_ENABLE_BINDING')
        self.nodes[i].fold_receiver(actual['basis']['sha256'])
    def forward(self,h):
        y=self.base(h)
        for n,g in zip(self.nodes,self.gates):y=y+n(h,g(h)).to(y.dtype)
        return y

def attach_all28(model,bases,gates,storage_dtype=torch.float32,accum_dtype=torch.float32):
    layers=model.model.layers
    if len(layers)!=28 or set(bases)!={(l,i) for l in range(28) for i in range(4)}:raise RuntimeError('BIND_ALL_28x4')
    if hasattr(model,'cms_clocks'):raise RuntimeError('ALREADY_ATTACHED')
    # Validate every layer first: no half-wrapped model on bad gate/basis.
    wrappers=[]
    for l,layer in enumerate(layers):
        if isinstance(layer.mlp,ParallelMLP):raise RuntimeError('ALREADY_WRAPPED')
        wrappers.append(ParallelMLP(layer.mlp,l,bases,gates[l],storage_dtype,accum_dtype))
    for p in model.parameters():p.requires_grad_(False)
    for layer,wrapper in zip(layers,wrappers):
        layer.mlp=wrapper
        for n in wrapper.nodes:n.P.requires_grad_(True);n.F.requires_grad_(True)
        for gate in wrapper.gates:
            if gate.formula=='awake_sigmoid_affine':
                for p in gate.parameters():p.requires_grad_(True)
    model.add_module('cms_clocks',ClockBank());assert_registry(model)
    return model

class FixtureLayer(nn.Module):
    def __init__(self,d):
        super().__init__();self.mlp=nn.Sequential(nn.Linear(d,d,bias=False),nn.Tanh())
        with torch.no_grad():self.mlp[0].weight.copy_(torch.eye(d)*0.125)
    def forward(self,h):return self.mlp(h)
class FixtureBody(nn.Module):
    def __init__(self,d):super().__init__();self.layers=nn.ModuleList([FixtureLayer(d) for _ in range(28)])
class NativeFixture(nn.Module):
    def __init__(self,d=16,storage_dtype=torch.float32,accum_dtype=torch.float32):
        super().__init__();self.model=FixtureBody(d)
        a=torch.eye(d);af=a.roll(1,0)
        attach_all28(self,{(l,i):(a,af) for l in range(28) for i in range(4)},[[OwnedGate('fixture_constant',d) for _ in range(4)] for _ in range(28)],storage_dtype,accum_dtype)
    def forward(self,h):return torch.stack([layer(h) for layer in self.model.layers],dim=0)
