"""Inactive data-independent proposal: seed401, one ordered CPU RNG stream, QR rows."""
import torch,hashlib,io

def generate(width,rank=16):
 if type(width)!=int or width<rank or rank!=16:raise ValueError('BASIS_DIMENSIONS')
 g=torch.Generator(device='cpu').manual_seed(401);bases={};records=[]
 for layer in range(28):
  for level in range(4):
   pair=[]
   for kind in ('A','A_F'):
    draw=torch.randn(width,rank,generator=g,dtype=torch.float32)
    q,r=torch.linalg.qr(draw,mode='reduced');sign=torch.where(torch.diag(r)<0,-torch.ones(rank),torch.ones(rank));a=(q*sign).T.contiguous()
    if not torch.allclose(a@a.T,torch.eye(rank),atol=2e-6,rtol=2e-5):raise ValueError('BASIS_ORTHOGONALITY')
    b=a.numpy().tobytes();records.append({'layer':layer,'level':level,'kind':kind,'draw_ordinal':len(records),'shape':list(a.shape),'dtype':'torch.float32','sha256':hashlib.sha256(b).hexdigest()});pair.append(a.clone())
   bases[(layer,level)]=tuple(pair)
 return bases,{'status':'INACTIVE_ENGINEERING_PROPOSAL_NOT_SCIENCE_APPROVAL','seed':401,'mapping':'lexical layer0..27/level0..3/A then A_F, one CPU Generator; QR diag sign normalized','torch_version':str(torch.__version__),'width':width,'rank':rank,'records':records,'production_active':False,'production_width_from_cached_metadata':None}
