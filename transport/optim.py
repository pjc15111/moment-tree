"""Proposal-only transport for four optimizer families. State keyed by names."""
import math
import torch

def polar(u):
    z=u.T if u.size(0)>u.size(1) else u
    z=z/(z.norm()+1e-7)
    if u.is_cuda:z=z.bfloat16()
    for _ in range(5):
        a=z@z.T
        z=3.4445*z+(-4.775*a+2.0315*(a@a))@z
    return (z.T if u.size(0)>u.size(1) else z).float()*max(1,u.size(0)/u.size(1))**.5

def product(group,A,B,delta):
    """Diagonal output tiles of B block_diag(delta) A, sharing QKV inputs."""
    for name,r,c,_ in group:
        left=B.new_empty(r.stop-r.start,A.size(0))
        for other,s,t,first in group:
            left[:,t].addmm_(B[r,s],delta[other],beta=0 if first else 1)
        yield name,left@A[:,c],(B[r,r]@delta[name])@A[c,c]

def fixed_update(u, c, strength, geometry):
    """Add a signed fraction of the native update norm, outside preconditioning."""
    if geometry not in ('plain', 'polar', 'length'):
        raise ValueError(geometry)
    # Early slow-history values can be too small to square in float32.
    # Scale before taking the norm to avoid both underflow and overflow.
    un, cn = u.norm(), c.abs().amax()
    if not torch.isfinite(un + cn):
        raise FloatingPointError("nonfinite native or Transport norm")
    if un == 0 or cn == 0 or strength == 0:
        return u
    direction = c / cn
    direction = direction / direction.norm()
    if geometry == 'polar':
        direction = polar(direction)
        direction = direction / direction.norm()
    result = u + (strength * un) * direction
    if geometry == 'length':
        result = u * (result.norm() / un)
    if not result.isfinite().all():
        raise FloatingPointError("nonfinite fixed update")
    return result

class Transport:
    def __init__(self,net,case,horizon,*,fixed=None,observe=None,lr_scale=1.,probe="native",limit=None):
        self.probe,self.limit=probe,limit
        self.lr_scale=lr_scale
        self.fixed=fixed
        self.observe=observe
        self.case=case
        self.family,_,self.mode=case.partition('-')
        self.horizon=horizon
        self.par=dict(net.named_parameters())
        names={p:k for k,p in self.par.items()}
        self.groups=[]
        self.capture=False
        self.features={}
        self.errors={}
        self.state=dict(step=0,weights={},tracks={},last={})
        for families in net.groups(1 if self.mode=='block1' else 2):
            rows=cols=0
            group=[]
            for family in families:
                w=family[0].weight.size(1)
                for j,layer in enumerate(family):
                    p=layer.weight
                    name=names[p]
                    group.append((name,slice(rows,rows+len(p)),slice(cols,cols+w),j==0))
                    if self.mode:layer.register_forward_hook(self.hook(name,j==0 or self.mode=='matrix'))
                    rows+=len(p)
                cols+=w
            if self.mode=='matrix':
                for name,r,c,_ in group:
                    h,w=self.par[name].shape
                    self.groups.append([(name,slice(0,h),slice(0,w),True)])
            else:self.groups.append(group)
        self.selected={k for g in self.groups for k,*_ in g}
        for k,p in self.par.items():
            buf=self.state['weights'][k]={}
            if self.family=='sf':buf['z']=p.detach().clone()
            else:buf['m']=torch.zeros_like(p)
            if self.family=='mix':buf['s']=torch.zeros_like(p)
            if self.family!='muon' or k not in self.selected:buf['v']=torch.zeros_like(p)

    def hook(self,name,first):
        def save(mod,args,out):
            if not self.capture:return
            if first:self.features[name]=args[0].detach().reshape(-1,args[0].size(-1))
            def error(d):
                self.errors[name]=d.detach().reshape(-1,d.size(-1))
            out.register_hook(error)
        return save

    @torch.no_grad()
    def begin(self):
        # Save the evaluation weights exactly, so validation and checkpoints use x.
        if self.family=='sf':
            self.x={k:p.clone() for k,p in self.par.items()}
            for k,p in self.par.items():p.lerp_(self.state['weights'][k]['z'],.1)

    @torch.no_grad()
    def correction(self,beta,slow,alpha,scale):
        mode=self.mode
        if not mode:return {}
        direct=mode.startswith('x')
        tracks={'fast':beta}
        if mode in ('slow','dual'):
            tracks={'slow':slow}
            if mode=='dual':tracks['fast']=beta
        t=self.state['step']
        for key,mu in tracks.items():
            self.state['tracks'].setdefault(key,dict(factors={},mass=0.,joint={},local={}))
        result={}
        for i,g in enumerate(self.groups):
            x=torch.cat([self.features.pop(k) for k,_,_,first in g if first],-1).float()
            d=torch.cat([self.errors.pop(k) for k,*_ in g],-1).float().mul_(scale)
            n=max(len(d),1)
            delta={}
            for k,*_ in g:
                p=self.par[k]
                if direct:delta[k]=self.x[k]-p
                else:
                    last=self.state['last'].setdefault(k,p.clone())
                    delta[k]=p-last
                    last.copy_(p)
            for key,mu in tracks.items():
                track=self.state['tracks'][key]
                mass=track['mass']
                if i not in track['factors']:
                    track['factors'][i]=(x.new_zeros((x.size(1),)*2),d.new_zeros((d.size(1),)*2))
                A,B=track['factors'][i]
                def accumulate():
                    A.addmm_(x.T,x,beta=mu,alpha=(1-mu)/n)
                    B.addmm_(d.T,d,beta=mu,alpha=(1-mu)/n)
                current=self.probe=='current'
                if current:
                    A.copy_((x.T@x)/n)
                    B.copy_((d.T@d)/n)
                    # Match the historical estimator's unnormalized mass.
                    A.mul_(mass)
                    B.mul_(mass)
                if direct:
                    accumulate()
                    mass=mu*mass+1-mu
                if mass:
                    for k,joint,local in product(g,A,B,delta):
                        if direct:
                            gain=float(mode[1:])/mass**2
                        else:
                            # Mass-corrected historical gradient change.
                            for field,term in [('joint',joint),('local',local)]:
                                if k not in track[field]:track[field][k]=torch.zeros_like(term)
                                track[field][k].add_(term,alpha=1/mass).mul_(mu)
                            joint,local=track['joint'][k],track['local'][k]
                            gain=alpha if key=='slow' else 1/(1-beta**t)
                            if self.family=='muon':gain=beta
                        if self.probe=='local':change=local*gain
                        elif mode in ('matrix','block1'):change=joint*gain
                        else:change=joint*(gain*local.norm()/joint.norm().clamp_min(1e-20))
                        if k in result:result[k].add_(change)
                        else:result[k]=change
                if not direct and not current:accumulate()
            del x,d
        for key,mu in tracks.items():
            track=self.state['tracks'][key]
            track['mass']=mu*track['mass']+1-mu
        assert not self.features and not self.errors
        return result

    @torch.no_grad()
    def step(self,scale):
        state=self.state
        state['step']+=1
        t=state['step']
        fam=self.family
        beta,b2,lr,wd={
            'sf':(.9,.9955159689799007,.0025,.08121616522670176),
            'mix':(.8109381219504399,.9998264265703692,.0003878772442557,.0472351197090468),
            'adam':(.9,.999,.0004,.05),'muon':(.95,.999,.0004,.05)}[fam]
        frac=min(1,t/max(1,int(.5963481*self.horizon)))
        alpha=8.5363279656321*frac
        slow=math.exp(1/((1-frac)/math.log(beta)+frac/math.log(.9988652932526556)))
        warm=max(1,int(self.horizon*(.015 if fam=='sf' else .02)))
        sched=min(1,t/warm)
        if fam!='sf':
            progress=min(1,max(0,(t-warm)/(self.horizon-warm)))
            sched*=.1+.9*math.cos(math.pi/2*progress)**2
        lr*=sched*self.lr_scale
        if fam=='sf':state['total']=state.get('total',0.)+lr**2
        correction=self.correction(beta,slow,alpha,scale)
        ratios=[]
        for k,p in self.par.items():
            g=p.grad
            buf=state['weights'][k]
            ortho=fam=='muon' and k in self.selected
            if not ortho:
                v=buf['v'].lerp_(g.square(),1-b2)
                denom=v.sqrt().add_(1e-8) if fam=='sf' else (v/(1-b2**t)).sqrt().add_(1e-8)
            if fam=='sf':u=g
            else:
                m=buf['m'].lerp_(g,1-beta)
                u=g.lerp(m,beta) if ortho else m/(1-beta**t)
                if fam=='mix':u.add_(buf['s'].lerp_(g,1-slow),alpha=alpha)
            if k in correction:
                c=correction.pop(k)
                ratio=c.norm()/u.norm().clamp_min(1e-20)
                if self.mode=='cap2':c.mul_(.75/ratio.clamp_min(.75))
                if self.limit is not None:
                    # Bound the actual preconditioned increment for text transport.
                    dc=(c/denom).norm()
                    c.mul_((self.limit*(u/denom).norm()/dc.clamp_min(1e-30)).clamp_max(1.))
                if self.probe=='reverse':c=-c
                if self.probe=='roll':c=c.roll(1,0)
                if self.probe in ('length','direction'):
                    # Split the SF data update after preconditioning, before decay.
                    native=(u/denom).norm()
                    changed=((u+c)/denom).norm()
                    if self.probe=='length':
                        u=u*torch.where(native>0,changed/native.clamp_min(1e-30),1.)
                    else:
                        u=(u+c)*(native/changed.clamp_min(1e-30))
                    c=0.
                ratios.append(ratio)
                if self.fixed is not None:
                    native=polar(u) if ortho else u/denom
                    proposal=fixed_update(native,c,*self.fixed)
                    if self.observe is not None:
                        self.observe(k,native,c,proposal)
                    if fam=='sf':
                        rate=lr*math.sqrt(1-b2**t)
                        z=buf['z'].add_(p,alpha=-rate*wd).add_(proposal,alpha=-rate)
                        p.copy_(self.x.pop(k)).lerp_(z,lr**2/state['total'])
                    else:
                        rate=.02*sched*self.lr_scale if ortho else lr
                        p.mul_(1-rate*wd).add_(proposal,alpha=-rate)
                    continue
                u=u+c
            if fam=='sf':
                rate=lr*math.sqrt(1-b2**t)
                z=buf['z'].add_(p,alpha=-rate*wd).addcdiv_(u,denom,value=-rate)
                p.copy_(self.x.pop(k)).lerp_(z,lr**2/state['total'])
            elif ortho:
                rate=.02*sched*self.lr_scale
                p.mul_(1-rate*wd).add_(polar(u),alpha=-rate)
            else:p.mul_(1-lr*wd).addcdiv_(u,denom,value=-lr)
        return dict(lr=lr,raw_ratio=float(torch.stack(ratios).median()) if ratios else 0.)
