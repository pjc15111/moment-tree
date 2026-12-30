"""Split a proposed two-matrix step into three orthogonal components.

Rows index the hidden coordinates. Each routine returns (cancel, both):
cancel is the projection onto known symmetries. both projects onto the
larger space obtained by allowing the two sides to move independently
along those same generators. Thus both - cancel is the shared useful part.
"""
import torch


def divide(x, y):
    # Zero-initialized projections, and null directions of a Gram matrix.
    cutoff = y.amax(dim=(-1, -2), keepdim=True) * (y.size(-1)*torch.finfo(y.dtype).eps)
    return torch.where(y > cutoff, x / y, 0.)


def mlp(a,b,u,v,power=2):
    """One symmetry per neuron for a positively homogeneous activation."""
    def dot(x,y):
        return (x*y).sum(-1,keepdim=True)
    aa,bb,au,bv = dot(a,a),dot(b,b),dot(a,u),dot(b,v)
    def ratio(x,y):
        return torch.where(y>0,x/y,0.)
    t = ratio(au-power*bv,aa+power**2*bb)
    return (t*a,-power*t*b),(ratio(au,aa)*a,ratio(bv,bb)*b)


def vo(a,b,u,v):
    """One product a.T @ b per head. Incoming bias is a column of a."""
    la,L = torch.linalg.eigh(b @ b.mT)
    ra,R = torch.linalg.eigh(a @ a.mT)
    rhs = u @ a.mT - b @ v.mT
    coeff = L @ divide(L.mT @ rhs @ R, la.unsqueeze(-1)+ra.unsqueeze(-2)) @ R.mT
    def project(x,z,basis,eigen):
        rows = basis.mT @ x
        return divide(z @ rows.mT,eigen.unsqueeze(-2)) @ rows
    return (coeff @ a,-coeff.mT @ b),(project(a,u,R,ra),project(b,v,L,la))


def rotation(x,z):
    """Project onto D @ x with D skew-symmetric, independently per group."""
    val,P = torch.linalg.eigh(x @ x.mT)
    C = z @ x.mT
    D = P @ divide(P.mT @ (C-C.mT) @ P,val.unsqueeze(-1)+val.unsqueeze(-2)) @ P.mT
    return ((D-D.mT)*.5) @ x


def qk(a,b,u,v):
    """#46 RMSNorm and half-RoPE. a,b include biases and have shape H × h × (d+1)."""
    h=a.size(-2)
    assert h%4==0
    # The first and second halves form pairs. Half the pairs have frequency 0.
    def split(x):
        i,j = x.chunk(2,-2)
        k = h//4
        return torch.stack((i[:,:k],j[:,:k]),2),torch.cat((i[:,k:],j[:,k:]),1)
    def join(pairs,free):
        i,j = free.chunk(2,1)
        return torch.cat((pairs[:,:,0],i,pairs[:,:,1],j),1)
    def allowed(x,z):
        return join(*(rotation(xx,zz) for xx,zz in zip(split(x),split(z))))
    joint = allowed(torch.cat((a,b),-1),torch.cat((u,v),-1))
    return joint.chunk(2,-1),(allowed(a,u),allowed(b,v))


def parts(kind,a,b,u,v):
    (n,m),(s,t) = {'mlp':mlp,'vo':vo,'qk':qk}[kind](a,b,u,v)
    return (n,m),(s-n,t-m),(u-s,v-t)


def pairs(block):
    """Views of the paired parameters in a #46 block, in PyTorch layout."""
    attn = block.attn
    yield 'mlp',block.mlp.fc,block.mlp.proj,None
    yield 'vo',attn.v,attn.proj,attn.num_heads
    yield 'qk',attn.q,attn.k,attn.num_heads


def unpack(kind,left,right,heads,grad=False):
    def value(p):
        return (p.grad if grad else p).detach().double()
    def incoming(layer):
        return torch.cat((value(layer.weight),value(layer.bias)[:,None]),1)
    a = incoming(left)
    b = incoming(right) if kind=='qk' else value(right.weight).T
    if heads:
        return a.unflatten(0,(heads,-1)),b.unflatten(0,(heads,-1))
    return a,b


@torch.no_grad()
def put(kind,left,right,heads,a,b):
    def incoming(layer,x):
        layer.weight.copy_(x[:,:-1])
        layer.bias.copy_(x[:,-1])
    if heads:
        a,b = a.flatten(0,1),b.flatten(0,1)
    incoming(left,a)
    if kind=='qk':
        incoming(right,b)
    else:
        right.weight.copy_(b.T)
