"""Native coefficient state reused by fixture and model adapter; no live schedule default."""
import torch
import hashlib
from torch import nn

PERIODS=(16,64,256,1024)
class ClockBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('tick',torch.zeros((),dtype=torch.int64))
        self.register_buffer('wake_counts',torch.zeros(4,dtype=torch.int64))
        self.register_buffer('commit_counts',torch.zeros(4,dtype=torch.int64))
    def advance(self):
        self.tick.add_(1); self.wake_counts.add_(1)
    def live_events(self):
        raise RuntimeError('UNCONFIGURED:CC-TIMELINE')

class FixedBasisCMS(nn.Module):
    """d x r coefficient ownership. Basis rows and all states own storage via clone."""
    def __init__(self,A,A_F,layer,level,storage_dtype=torch.float32,accum_dtype=torch.float32):
        super().__init__()
        if A.ndim!=2 or A_F.shape!=A.shape: raise ValueError('BASIS_SHAPE')
        r,d=A.shape
        if not 0<r<=d or not torch.isfinite(A).all() or not torch.isfinite(A_F).all():raise ValueError('BASIS_VALUES')
        for a in (A,A_F):
            if not torch.allclose(a.float()@a.float().T,torch.eye(r,device=a.device),atol=2e-6,rtol=2e-5):raise ValueError('BASIS_NOT_ORTHONORMAL')
        self.layer,self.level,self.storage_dtype,self.accum_dtype=layer,level,storage_dtype,accum_dtype
        self.register_buffer('A',A.detach().to(dtype=storage_dtype).clone())
        self.register_buffer('A_F',A_F.detach().to(dtype=storage_dtype).clone())
        for name in ('P','F','R'):
            self.register_parameter(name,nn.Parameter(torch.zeros(d,r,dtype=storage_dtype,device=A.device),requires_grad=name!='R'))
        for name in ('G','D','F_velocity','R_velocity'):
            self.register_buffer(name,torch.zeros(d,r,dtype=accum_dtype,device=A.device))
        for name in ('accum_count','awake_count','commit_count'):
            self.register_buffer(name,torch.zeros((),dtype=torch.int64,device=A.device))
        for name in ('pending','receiver_enabled','prospective','fast_disabled'):
            self.register_buffer(name,torch.zeros((),dtype=torch.bool,device=A.device))
        self.basis_sha=hashlib.sha256(bytes(self.A.detach().contiguous().cpu().reshape(-1).view(torch.uint8).tolist())).hexdigest()
        self.assert_owned()
    def assert_owned(self):
        ts=list(self.parameters())+list(self.buffers())
        ptrs=[t.untyped_storage().data_ptr() for t in ts if t.numel()]
        if len(ptrs)!=len(set(ptrs)):raise RuntimeError('ALIASED_NODE_STATE')
    def forward(self,h,gate):
        if not torch.isfinite(h).all():raise RuntimeError('NONFINITE_H')
        x=h.to(self.P.dtype)
        p=self.P+(self.D.to(self.P.dtype) if bool(self.prospective) else 0)
        out=(x@self.A.T)@p.T
        if not bool(self.fast_disabled):out=out+(x@self.A_F.T)@self.F.T
        if bool(self.receiver_enabled):out=out+(x@self.A.T)@self.R.T
        return out*gate
    @torch.no_grad()
    def accumulate_and_wake(self,fast_lr,momentum=0.0):
        if bool(self.pending):raise RuntimeError('PENDING_EVENT_BLOCKS_WAKE')
        for p in (self.P,self.F):
            if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError('MISSING_NONFINITE_WAKE_GRAD')
        self.G.add_(self.P.grad.to(self.G.dtype));self.accum_count.add_(1)
        self.F_velocity.mul_(momentum).add_(self.F.grad.to(self.F_velocity.dtype))
        self.F.add_(self.F_velocity.to(self.F.dtype),alpha=-fast_lr)
        self.P.grad=None;self.F.grad=None;self.awake_count.add_(1)
    @torch.no_grad()
    def compute_pending(self,lr):
        if bool(self.pending):raise RuntimeError('DUPLICATE_PENDING')
        self.D.copy_(-lr*self.G);self.pending.fill_(True)
        # G/count retained until consumption; D has independent storage.
    @torch.no_grad()
    def commit_persistent(self):
        if not bool(self.pending):raise RuntimeError('MISSING_PENDING')
        self.P.add_(self.D.to(self.P.dtype));self.G.zero_();self.D.zero_();self.accum_count.zero_()
        self.pending.fill_(False);self.prospective.fill_(False);self.commit_count.add_(1)
    @torch.no_grad()
    def prune_fast(self):
        self.F.zero_();self.F_velocity.zero_();self.F.grad=None;self.fast_disabled.fill_(False)
    @torch.no_grad()
    def activate_receiver(self):
        if bool(self.receiver_enabled) or torch.count_nonzero(self.R):raise RuntimeError('OLD_RECEIVER_BRANCH_ON')
        self.R.zero_();self.R_velocity.zero_();self.receiver_enabled.fill_(True)
    @torch.no_grad()
    def fold_receiver(self,basis_sha):
        actual=hashlib.sha256(bytes(self.A.detach().contiguous().cpu().reshape(-1).view(torch.uint8).tolist())).hexdigest()
        if basis_sha!=actual or actual!=self.basis_sha:raise RuntimeError('WRONG_BASIS_BINDING')
        if not bool(self.receiver_enabled):raise RuntimeError('RECEIVER_NOT_ENABLED')
        self.P.add_(self.R);self.R.zero_();self.R_velocity.zero_();self.R.grad=None
        self.receiver_enabled.fill_(False)

def assert_registry(model,expected_layers=28):
    nodes=[n for n in model.modules() if isinstance(n,FixedBasisCMS)]
    if len(nodes)!=expected_layers*4 or {(n.layer,n.level) for n in nodes}!={(l,i) for l in range(expected_layers) for i in range(4)}:raise RuntimeError('NOT_FULL_REGISTRY')
    objects=[id(n) for n in nodes];ptrs=[]
    for n in nodes:
        n.assert_owned();ptrs.extend(t.untyped_storage().data_ptr() for t in list(n.parameters())+list(n.buffers()) if t.numel())
    if len(set(objects))!=len(objects) or len(set(ptrs))!=len(ptrs):raise RuntimeError('CROSS_NODE_ALIAS')
    return nodes
