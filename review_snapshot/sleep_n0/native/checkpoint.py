"""Complete prevalidation + transactional rollback; no Parameter replacement."""
import io,hashlib,json,random,copy
import torch

def raw(t):return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
def digest(t):return hashlib.sha256(raw(t)).hexdigest()
def tensor_record(t):return {'shape':list(t.shape),'dtype':str(t.dtype),'sha256':digest(t)}
def capture(model,tx):
    state={n:t.detach().cpu().clone() for n,t in model.state_dict().items()};params=dict(model.named_parameters())
    return {'state':state,'grads':{n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in params.items()},'requires_grad':{n:p.requires_grad for n,p in params.items()},'book':tx.export(),'torch_rng':torch.get_rng_state().clone(),'python_rng':copy.deepcopy(random.getstate()),'roles':{n:('parameter' if n in params else 'buffer') for n in state},'records':{n:tensor_record(t) for n,t in state.items()},'forward_bindings':[model.model.layers[l].mlp.binding_for(i) for l in range(28) for i in range(4)]}
def encode(model,tx):
    x=capture(model,tx);buf=io.BytesIO();torch.save(x,buf);b=buf.getvalue()
    return b,{'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'state_records':x['records'],'book':x['book']}
def decode_bound(b,receipt):
    if hashlib.sha256(b).hexdigest()!=receipt['sha256'] or len(b)!=receipt['bytes']:raise RuntimeError('CHECKPOINT_BYTE_SHA')
    return torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
def restore(model,tx,x):
    current=model.state_dict();params=dict(model.named_parameters());ids={n:id(p) for n,p in params.items()}
    if set(x)!={'state','grads','requires_grad','book','torch_rng','python_rng','roles','records','forward_bindings'}:raise RuntimeError('CHECKPOINT_SCHEMA')
    tx.validate_book(x['book'])
    if set(current)!=set(x['state']) or set(current)!=set(x['records']) or set(current)!=set(x['roles']) or set(params)!=set(x['grads']) or set(params)!=set(x['requires_grad']):raise RuntimeError('CHECKPOINT_NAME_SET')
    ptrs=[]
    for n,t in x['state'].items():
        if not isinstance(t,torch.Tensor) or t.device.type!='cpu' or tensor_record(t)!=x['records'][n] or t.shape!=current[n].shape or t.dtype!=current[n].dtype:raise RuntimeError('SLOT_CONTENT_SHAPE_DTYPE')
        if (t.is_floating_point() or t.is_complex()) and not torch.isfinite(t).all():raise RuntimeError('NONFINITE_STATE:'+n)
        if x['roles'][n]!=('parameter' if n in params else 'buffer'):raise RuntimeError('SLOT_ROLE')
        ptrs.append(t.untyped_storage().data_ptr())
        if n.endswith(('.accum_count','.awake_count','.commit_count')) and t.item()<0:raise RuntimeError('NEGATIVE_COUNT')
        # Immutable base/basis/gate must match fresh destination built from pinned sources.
        if '.base.' in n or '.gates.' in n or n.endswith(('.A','.A_F')):
            if not torch.equal(t,current[n].cpu()):raise RuntimeError('FROZEN_FORWARD_STATE_CHANGED:'+n)
    if len(ptrs)!=len(set(ptrs)):raise RuntimeError('CHECKPOINT_ALIAS_BUFFER')
    for n,g in x['grads'].items():
        if type(x['requires_grad'][n])!=bool:raise RuntimeError('INVALID_REQUIRES_GRAD_FLAG')
        expected=('.nodes.' in n and n.endswith(('.P','.F')))
        if x['requires_grad'][n]!=expected:raise RuntimeError('OWNERSHIP_GRAD_FLAGS')
        if g is not None and (not isinstance(g,torch.Tensor) or g.device.type!='cpu' or g.shape!=params[n].shape or g.dtype!=params[n].dtype or not torch.isfinite(g).all()):raise RuntimeError('GRAD_SLOT')
    bindings=[model.model.layers[l].mlp.binding_for(i) for l in range(28) for i in range(4)]
    if len(x['forward_bindings'])!=112:raise RuntimeError('FORWARD_BINDING_COUNT')
    for expected,saved in zip(bindings,x['forward_bindings']):
        # Dynamic flags are validated against saved named boolean tensors below.
        if {k:v for k,v in expected.items() if k not in ('receiver_enabled','prospective','fast_disabled')}!={k:v for k,v in saved.items() if k not in ('receiver_enabled','prospective','fast_disabled')}:raise RuntimeError('FROZEN_FORWARD_METADATA')
        l,i=saved['node'];prefix=f'model.layers.{l}.mlp.nodes.{i}.'
        for flag in ('receiver_enabled','prospective','fast_disabled'):
            if type(saved[flag])!=bool or saved[flag]!=bool(x['state'][prefix+flag]):raise RuntimeError('FORWARD_FLAG_BINDING')
        if saved['receiver_enabled'] or saved['prospective'] or saved['fast_disabled']:raise RuntimeError('INTERRUPTED_FORWARD_FLAGS')
    # Isolated validators never mutate global/destination RNG on a rejection.
    rng=x['torch_rng']
    if not isinstance(rng,torch.Tensor) or rng.device.type!='cpu' or rng.dtype!=torch.uint8 or rng.ndim!=1:raise RuntimeError('TORCH_RNG_SCHEMA')
    torch.Generator(device='cpu').set_state(rng.clone())
    random.Random().setstate(copy.deepcopy(x['python_rng']))
    tick=int(x['state']['cms_clocks.tick']);counts=x['state']['cms_clocks.wake_counts']
    if tick<0 or not torch.equal(counts,torch.full_like(counts,tick)):raise RuntimeError('CLOCK_WAKE_COUNT')
    expected_commits=[sum(e['sender']==i for e in x['book']['events'].values()) for i in range(4)]
    if x['state']['cms_clocks.commit_counts'].tolist()!=expected_commits:raise RuntimeError('CLOCK_EVENT_COUNT')
    # Allocate/copy sources before committing. Own all restored tensor and gradient storage.
    staged={n:t.to(current[n].device).clone() for n,t in x['state'].items()}
    grads={n:None if g is None else g.to(params[n].device).clone() for n,g in x['grads'].items()}
    backup=capture(model,tx)
    def apply(state,gs,flags,book,trng,prng):
        with torch.no_grad():
            for n,t in current.items():t.copy_(state[n])
        for n,p in params.items():p.requires_grad_(flags[n]);p.grad=None if gs[n] is None else gs[n].clone()
        tx.import_book(book);torch.set_rng_state(trng);random.setstate(prng)
    try:apply(staged,grads,x['requires_grad'],x['book'],rng.clone(),copy.deepcopy(x['python_rng']))
    except BaseException:
        apply(backup['state'],backup['grads'],backup['requires_grad'],backup['book'],backup['torch_rng'],backup['python_rng']);raise
    if ids!={n:id(p) for n,p in model.named_parameters()}:raise RuntimeError('PARAMETER_ID_REPLACED')
