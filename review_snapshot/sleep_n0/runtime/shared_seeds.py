"""Supervisor-accepted local engineering mapping. No arm key and no awake RNG use."""
import torch,hashlib,json
class SeedTable:
 def __init__(self,seed,plan):
  if seed!=401:raise ValueError('FROZEN_GENERATION_SEED')
  g=torch.Generator(device='cpu').manual_seed(seed);self.seeds={}
  for p in plan:
   e=p['sender']
   for j in range(p['teacher_candidates']):self.seeds[(e,'teacher',j)]=int(torch.randint(0,2**31-1,(1,),generator=g))
   self.seeds[(e,'selection',0)]=int(torch.randint(0,2**31-1,(1,),generator=g))
   for u in range(p['updates']):
    for j in range(4):self.seeds[(e,'student',u*4+j)]=int(torch.randint(0,2**31-1,(1,),generator=g))
 def receipt(self):return {'base_seed':401,'arm_in_seed':False,'mapping':'event/teacher/selection/student; source-owned dedicated CPU Generator','sha256':hashlib.sha256(json.dumps([(list(k),v) for k,v in self.seeds.items()],sort_keys=True).encode()).hexdigest()}
