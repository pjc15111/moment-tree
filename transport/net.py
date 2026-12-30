import math
import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.h=h
        self.q,self.k,self.v,self.out=[nn.Linear(d,d,bias=False) for _ in range(4)]

    def forward(self,x,mem,mask,causal=False):
        def split(a):
            return a.view(*a.shape[:2],self.h,-1).transpose(1,2)
        y=F.scaled_dot_product_attention(split(self.q(x)),split(self.k(mem)),split(self.v(mem)),
            attn_mask=mask,is_causal=causal)
        return self.out(y.transpose(1,2).reshape_as(x))

class Layer(nn.Module):
    def __init__(self,d,h,decoder,translation):
        super().__init__()
        self.self_att=Attention(d,h)
        self.n1,self.n2=nn.LayerNorm(d),nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.ReLU() if translation else nn.GELU(),
                              nn.Linear(4*d,d))
        self.skip=nn.Identity()
        self.drop=nn.Dropout(.1 if translation else 0.)
        if decoder:
            self.cross=Attention(d,h)
            self.n3=nn.LayerNorm(d)

    def add(self,x,branch):
        # Isolate the identity path so its hook cannot affect the branch.
        return self.skip(x.view_as(x))+self.drop(branch)

    def forward(self,x,mask=None,mem=None,cross=None):
        z=self.n1(x)
        x=self.add(x,self.self_att(z,z,mask,mask is None))
        if mem is not None:x=self.add(x,self.cross(self.n3(x),mem,cross))
        return self.add(x,self.ff(self.n2(x)))

class Text(nn.Module):
    def __init__(self,translation=False,tiny=False,full_vocab=False,*,width=None):
        super().__init__()
        d,h,n,v=(16,2,2,64) if tiny else ((512,8,6,32000) if translation else (1024,8,12,50257))
        if full_vocab:v=32000 if translation else 50257
        if width is not None:d=width
        self.translation=translation
        self.embedding=nn.Embedding(v,d)
        nn.init.normal_(self.embedding.weight,std=d**-.5)
        self.blocks=nn.ModuleList(Layer(d,h,translation,translation) for _ in range(n))
        self.norm=nn.LayerNorm(d)
        if translation:
            self.encoder=nn.ModuleList(Layer(d,h,False,True) for _ in range(n))
            self.encnorm=nn.LayerNorm(d)
        t=torch.arange(1024)[:,None]*torch.exp(-math.log(10000)*torch.arange(d//2)/(d//2))
        self.register_buffer('pos',torch.cat([t.sin(),t.cos()],1))
        self.scale=math.sqrt(d)

    def groups(self,span):
        # Co-index only matrices operating on the same source or target rows.
        for layers in ([self.encoder,self.blocks] if self.translation else [self.blocks]):
            for i in range(0,len(layers),span):
                main,source=[],[]
                for block in layers[i:i+span]:
                    a=block.self_att
                    main.extend([(a.q,a.k,a.v),(a.out,),(block.ff[0],),(block.ff[2],)])
                    if hasattr(block,'cross'):
                        a=block.cross
                        main.extend([(a.q,),(a.out,)])
                        source.append((a.k,a.v))
                yield main
                if source:yield source

    def forward(self,src,target=None):
        def embed(ids,pos):
            return self.embedding(ids)*self.scale+self.pos[pos]
        if self.translation:
            def segments(ids):
                end=ids.eq(1).long()
                seg=end.cumsum(1)-end
                t=torch.arange(ids.size(1),device=ids.device)
                starts=torch.where(end.bool(),t+1,0).cummax(1).values
                return seg,t-F.pad(starts[:,:-1],(1,0))
            a,pa=segments(src)
            b,pb=segments(target)
            mem=embed(src,pa)
            mask=(a[:,:,None]==a[:,None,:]) & src[:,None,:].ne(0)
            for layer in self.encoder:mem=layer(mem,mask[:,None])
            mem=self.encnorm(mem)
            x=embed(F.pad(target[:,:-1],(1,0)).masked_fill(pb==0,0),pb)
            causal=(b[:,:,None]==b[:,None,:]).tril()[:,None]
            cross=((b[:,:,None]==a[:,None,:]) & src[:,None,:].ne(0))[:,None]
            for layer in self.blocks:x=layer(x,causal,mem,cross)
        else:
            x=embed(src,torch.arange(src.size(1),device=src.device))
            for layer in self.blocks:x=layer(x)
        return F.linear(self.norm(x),self.embedding.weight)

class Graph(nn.Module):
    def __init__(self,tiny=False,*,width=None):
        super().__init__()
        d=width or (16 if tiny else 256)
        self.nodes=nn.Linear(9,d)
        self.edges=nn.Linear(3,d)
        self.steps=nn.ModuleList()
        def mlp(n):
            return nn.Sequential(nn.Linear(n,d),nn.LayerNorm(d),nn.ReLU(),nn.Dropout(.1))
        for i in range(3 if tiny else 5):
            g=d if i else 128
            self.steps.append(nn.ModuleList([mlp(3*d+g),mlp(3*d+g),mlp(2*d+g)]))
        self.readout=nn.Linear(d,128)

    def groups(self,span):
        for i in range(0,len(self.steps),span):
            for kind in range(3):
                yield [(step[kind][0],) for step in self.steps[i:i+span]]

    def forward(self,x,e,ij,nidx,eidx,count):
        x,e=self.nodes(x),self.edges(e)
        g=x.new_zeros(count,128)
        src,dst=ij.T
        def pool(t,index,n):
            return t.float().new_zeros(n,t.size(1)).index_add_(0,index,t.float()).to(t.dtype)
        for edge,node,glob in self.steps:
            e=edge(torch.cat([e,x[src],x[dst],g[eidx]],1))
            x=node(torch.cat([x,pool(e,src,len(x)),pool(e,dst,len(x)),g[nidx]],1))
            g=glob(torch.cat([pool(x,nidx,count),pool(e,eidx,count),g],1))
        return self.readout(g)
