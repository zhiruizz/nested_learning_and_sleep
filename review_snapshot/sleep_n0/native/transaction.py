"""Explicit pending/receiver/commit state machine. No scientific event scheduling."""
import copy
import torch
from .cms import FixedBasisCMS,assert_registry

def snapshot(model):
    from .model_adapter import ParallelMLP
    from .gates import validate_gate
    for module in model.modules():
        if isinstance(module,ParallelMLP):
            for g in module.gates:validate_gate(g,module.nodes[0].P.shape[0])
    teacher=copy.deepcopy(model)
    for p in teacher.parameters():p.requires_grad_(False)
    for a,b in zip(model.state_dict().values(),teacher.state_dict().values()):
        if a.untyped_storage().data_ptr()==b.untyped_storage().data_ptr():raise RuntimeError('SNAPSHOT_ALIAS')
    return teacher

class Transactions:
    def __init__(self,model,run_id,spec_pin,input_pin):
        self.model=model;self.run_id=run_id;self.spec_pin=spec_pin;self.input_pin=input_pin
        self.events={};self.active=None;self.role_bindings={}
    def node(self,l,i):return self.model.model.layers[l].mlp.nodes[i]
    def prepare(self,event_id,sender,layers,lr,terminal=False):
        if self.active is not None or event_id in self.events:raise RuntimeError('DUPLICATE_EVENT_OR_ACTIVE')
        if sender not in range(4) or terminal!=(sender==3) or len(set(layers))!=len(layers):raise RuntimeError('EVENT_BINDING')
        for l in layers:
            n=self.node(l,sender)
            if bool(n.pending):raise RuntimeError('STALE_PENDING')
            if not terminal and bool(self.node(l,sender+1).receiver_enabled):raise RuntimeError('OLD_RECEIVER_BRANCH_ON')
        # Capture pre-D teacher before any mutation, fixed-D diagnostic uses same pending D.
        teacher=snapshot(self.model)
        event={'run_id':self.run_id,'spec_pin':self.spec_pin,'input_pin':self.input_pin,'event_id':event_id,'sender':sender,'layers':list(layers),'terminal':terminal,'phase':'PREPARED','consumptions':0}
        self.active=event_id;self.events[event_id]=event
        for l in layers:self.node(l,sender).compute_pending(lr)
        student=snapshot(self.model)
        if not terminal:
            for l in layers:
                n=student.model.layers[l].mlp.nodes[sender];n.prospective.fill_(True);n.fast_disabled.fill_(True)
                student.model.layers[l].mlp.nodes[sender+1].activate_receiver()
        # Separate student used for KS; commit copies new R only, never replaces Parameters.
        self.role_bindings[event_id]={(l,i):self.static_binding(self.model.model.layers[l].mlp.binding_for(i)) for l in layers for i in range(4)}
        self.student=student
        return teacher,student
    def prepare_joint(self,event_id,layers,learning_rates):
        """Prepare one R3 event over every persistent slot, preserving a pre-D teacher."""
        if self.active is not None or event_id in self.events:
            raise RuntimeError('DUPLICATE_EVENT_OR_ACTIVE')
        if (not isinstance(layers,list) or layers!=list(range(28)) or
                not isinstance(learning_rates,(list,tuple)) or len(learning_rates)!=4 or
                any(type(x) not in (int,float) or x<=0 for x in learning_rates)):
            raise RuntimeError('JOINT_EVENT_BINDING')
        nodes=[self.node(l,i) for l in layers for i in range(4)]
        if any(bool(n.pending) or bool(n.receiver_enabled) or torch.count_nonzero(n.R)
               for n in nodes):
            raise RuntimeError('JOINT_EVENT_STALE_STATE')
        for n in nodes:
            if bool(n.prospective) or bool(n.fast_disabled):
                raise RuntimeError('JOINT_EVENT_NONCANONICAL_INPUT')
        teacher_preD=snapshot(self.model)
        event={'run_id':self.run_id,'spec_pin':self.spec_pin,'input_pin':self.input_pin,
               'event_id':event_id,'sender':None,'layers':list(layers),'terminal':False,
               'phase':'PREPARED','consumptions':0,'joint':True,'slots':[0,1,2,3],
               'receiver_level':3,'learning_rates':list(learning_rates)}
        self.active=event_id;self.events[event_id]=event
        for l in layers:
            for i,lr in enumerate(learning_rates):
                self.node(l,i).compute_pending(lr)
        teacher=snapshot(self.model)
        with torch.no_grad():
            for l in layers:
                for i in range(4):
                    teacher.model.layers[l].mlp.nodes[i].prospective.fill_(True)
        reset=snapshot(teacher)
        with torch.no_grad():
            for l in layers:
                for i in range(4):
                    n=reset.model.layers[l].mlp.nodes[i]
                    n.F.zero_();n.F_velocity.zero_();n.F.grad=None
                    n.fast_disabled.fill_(False);n.receiver_enabled.fill_(False)
                    n.R.zero_();n.R_velocity.zero_();n.prospective.fill_(True)
        student=snapshot(reset)
        with torch.no_grad():
            for l in layers:
                student.model.layers[l].mlp.nodes[3].activate_receiver()
        self.role_bindings[event_id]={(l,i):self.static_binding(self.model.model.layers[l].mlp.binding_for(i))
                                      for l in layers for i in range(4)}
        self.student=student
        return teacher_preD,teacher,reset,student
    @staticmethod
    def static_binding(binding):
        return {k:v for k,v in binding.items() if k not in ('receiver_enabled','prospective','fast_disabled')}
    def trainable_receiver(self):
        if self.active is None:raise RuntimeError('NO_ACTIVE_EVENT')
        e=self.events[self.active]
        if e['terminal']:raise RuntimeError('TERMINAL_HAS_NO_RECEIVER')
        for p in self.student.parameters():p.requires_grad_(False);p.grad=None
        params=[]
        receiver_level=e['receiver_level'] if e.get('joint') is True else e['sender']+1
        for l in e['layers']:
            p=self.student.model.layers[l].mlp.nodes[receiver_level].R;p.requires_grad_(True);params.append(p)
        return params
    def ready(self,event_id):
        if event_id!=self.active or self.events[event_id]['phase']!='PREPARED':raise RuntimeError('WRONG_EVENT')
        self.events[event_id]['phase']='READY'
    @torch.no_grad()
    def commit(self,event_id):
        if event_id!=self.active or self.events.get(event_id,{}).get('phase')!='READY':raise RuntimeError('DUPLICATE_CONSUME_OR_WRONG_EVENT')
        e=self.events[event_id]
        for l in e['layers']:
            for i in range(4):
                expected=self.role_bindings[event_id][(l,i)]
                live=self.static_binding(self.model.model.layers[l].mlp.binding_for(i))
                student=self.static_binding(self.student.model.layers[l].mlp.binding_for(i))
                if live!=expected or student!=expected:raise RuntimeError('CROSS_ROLE_BASIS_GATE_PLACEMENT_CHANGED')
        for l in e['layers']:
            n=self.node(l,e['sender'])
            if not bool(n.pending):raise RuntimeError('MISSING_PENDING')
            if not e['terminal']:
                receiver=self.node(l,e['sender']+1);s=self.student.model.layers[l].mlp.nodes[e['sender']+1]
                if bool(receiver.receiver_enabled) or not bool(s.receiver_enabled):raise RuntimeError('RECEIVER_BINDING')
                if not torch.equal(receiver.A,s.A):raise RuntimeError('WRONG_RECEIVER_BASIS')
        e['phase']='MUTATING' # crash here requires refusal, never automatic double-fold recovery
        for l in e['layers']:
            self.node(l,e['sender']).commit_persistent()
            if not e['terminal']:
                self.node(l,e['sender']).prune_fast()
                receiver=self.node(l,e['sender']+1);s=self.student.model.layers[l].mlp.nodes[e['sender']+1]
                receiver.activate_receiver();receiver.R.copy_(s.R)
                wrapper=self.model.model.layers[l].mlp;wrapper.fold(e['sender']+1,wrapper.binding_for(e['sender']+1))
        self.model.cms_clocks.commit_counts[e['sender']].add_(1)
        e['phase']='COMMITTED';e['consumptions']=1;self.active=None;self.student=None
    @torch.no_grad()
    def commit_joint(self,event_id):
        if event_id!=self.active or self.events.get(event_id,{}).get('phase')!='READY':
            raise RuntimeError('DUPLICATE_CONSUME_OR_WRONG_EVENT')
        e=self.events[event_id]
        if (e.get('joint') is not True or e.get('slots')!=[0,1,2,3] or
                e.get('receiver_level')!=3 or e.get('layers')!=list(range(28)) or
                self.student is None):
            raise RuntimeError('JOINT_EVENT_SCHEMA')
        for l in e['layers']:
            for i in e['slots']:
                expected=self.role_bindings[event_id][(l,i)]
                live=self.static_binding(self.model.model.layers[l].mlp.binding_for(i))
                student=self.static_binding(self.student.model.layers[l].mlp.binding_for(i))
                if live!=expected or student!=expected:
                    raise RuntimeError('CROSS_ROLE_BASIS_GATE_PLACEMENT_CHANGED')
                n=self.node(l,i)
                if not bool(n.pending) or bool(n.receiver_enabled) or torch.count_nonzero(n.R):
                    raise RuntimeError('JOINT_LIVE_STATE_BEFORE_COMMIT')
            s=self.student.model.layers[l].mlp.nodes[3]
            if not bool(s.receiver_enabled) or torch.count_nonzero(self.student.model.layers[l].mlp.nodes[0].R) or torch.count_nonzero(self.student.model.layers[l].mlp.nodes[1].R) or torch.count_nonzero(self.student.model.layers[l].mlp.nodes[2].R):
                raise RuntimeError('JOINT_RECEIVER_LEVEL_BINDING')
        e['phase']='MUTATING'
        for l in e['layers']:
            for i in e['slots']:
                self.node(l,i).commit_persistent()
        for l in e['layers']:
            for i in e['slots']:
                self.node(l,i).prune_fast()
        for l in e['layers']:
            receiver=self.node(l,3);s=self.student.model.layers[l].mlp.nodes[3]
            receiver.activate_receiver();receiver.R.copy_(s.R)
            self.model.model.layers[l].mlp.fold(3,self.model.model.layers[l].mlp.binding_for(3))
        self.model.cms_clocks.commit_counts.add_(1)
        for l in e['layers']:
            for i in e['slots']:
                n=self.node(l,i)
                if bool(n.pending) or bool(n.prospective) or torch.count_nonzero(n.G) or torch.count_nonzero(n.D) or torch.count_nonzero(n.R):
                    raise RuntimeError('JOINT_COMMIT_NOT_CLEAN')
        e['phase']='COMMITTED';e['consumptions']=1;self.active=None;self.student=None
    def export(self):
        return copy.deepcopy({'run_id':self.run_id,'spec_pin':self.spec_pin,'input_pin':self.input_pin,'events':self.events,'active':self.active})
    def validate_book(self,book):
        required={'run_id','spec_pin','input_pin','events','active'}
        if type(book)!=dict or set(book)!=required:raise RuntimeError('BOOK_SCHEMA')
        for k in ('run_id','spec_pin','input_pin'):
            if book[k]!=getattr(self,k):raise RuntimeError('WRONG_'+k.upper())
        if book['active'] is not None:raise RuntimeError('INTERRUPTED_TRANSACTION_REFUSED')
        if type(book['events'])!=dict:raise RuntimeError('EVENT_BOOK_TYPE')
        for key,e in book['events'].items():
            fields={'run_id','spec_pin','input_pin','event_id','sender','layers','terminal','phase','consumptions'}
            joint_fields=fields|{'joint','slots','receiver_level','learning_rates'}
            if type(key)!=str or type(e)!=dict or set(e) not in (fields,joint_fields):raise RuntimeError('EVENT_SCHEMA')
            if any(e[k]!=getattr(self,k) for k in ('run_id','spec_pin','input_pin')):raise RuntimeError('EVENT_BINDING')
            if key!=e['event_id'] or e['phase']!='COMMITTED' or type(e['consumptions'])!=int or e['consumptions']!=1:raise RuntimeError('EVENT_STATE_OR_DUPLICATE')
            if e.get('joint') is True:
                if e['sender'] is not None or e['terminal'] or e['slots']!=[0,1,2,3] or e['receiver_level']!=3 or e['layers']!=list(range(28)) or len(e['learning_rates'])!=4:raise RuntimeError('JOINT_EVENT_ROLE')
            elif type(e['sender'])!=int or e['sender'] not in range(4) or type(e['terminal'])!=bool or e['terminal']!=(e['sender']==3):raise RuntimeError('EVENT_ROLE')
            if type(e['layers'])!=list or not e['layers'] or len(e['layers'])!=len(set(e['layers'])) or any(type(l)!=int or not 0<=l<28 for l in e['layers']):raise RuntimeError('EVENT_LAYERS')
        return copy.deepcopy(book)
    def import_book(self,book):
        b=self.validate_book(book);self.events=b['events'];self.active=b['active']
