"""Coordinate-only local topology and deterministic gather-based TV solver."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy import sparse


def topology(xy):
    n = len(xy)
    distances, neighbours = cKDTree(xy).query(xy, k=min(7,n))
    nearest = distances[:,1]
    if np.any(nearest <= 0):
        raise ValueError('Duplicate spatial coordinates are not supported')
    spacing = float(np.median(nearest))
    # A bounded local graph: never connect across a gap wider than 1.5 spacings.
    edges = set()
    for i in range(n):
        for d,j in zip(distances[i,1:], neighbours[i,1:]):
            if d <= 1.5*spacing: edges.add(tuple(sorted((i,int(j)))))
    e = np.array(sorted(edges), dtype=np.int64).reshape(-1,2)
    # Gaussian baseline at exactly one spacing, truncated at 3 spacings.
    pairs = cKDTree(xy).query_pairs(3*spacing, output_type='ndarray')
    if len(pairs):
        w = np.exp(-np.sum((xy[pairs[:,0]]-xy[pairs[:,1]])**2, axis=1)/(2*spacing**2))
        r = np.r_[np.arange(n),pairs[:,0],pairs[:,1]]
        c = np.r_[np.arange(n),pairs[:,1],pairs[:,0]]
        val = np.r_[np.ones(n),w,w]
    else:
        r=c=np.arange(n); val=np.ones(n)
    pool=sparse.csr_matrix((val,(r,c)),shape=(n,n))
    pool=sparse.diags(1/np.asarray(pool.sum(1)).ravel())@pool
    scaled=(xy-xy.min(0))/np.maximum(np.ptp(xy,axis=0),1e-12)
    cell=np.minimum((scaled*4).astype(int),3)
    blocks=cell[:,0]+4*cell[:,1]
    return e,pool.astype(np.float32),blocks,spacing


class TV:
    """min_u 0.5 ||u-z||^2 + sum_e,k lambda_k |u_ik-u_jk|.

    Chambolle-Pock with tau*sigma*||D||^2 < 1. Padded incident-edge
    gathers avoid CUDA scatter reductions / atomic index_add operations.
    """
    def __init__(self, n, edges, device):
        self.device=device
        self.e=torch.as_tensor(edges, dtype=torch.long, device=device)
        deg=np.bincount(edges.ravel(),minlength=n) if len(edges) else np.zeros(n,int)
        self.step=0.95/np.sqrt(max(2*int(deg.max()),1))
        width=max(int(deg.max()),1)
        ids=np.full((n,width),len(edges),dtype=np.int64)
        signs=np.zeros((n,width),np.float32)
        used=np.zeros(n,int)
        for k,(a,b) in enumerate(edges):
            for i,s in ((a,1),(b,-1)):
                ids[i,used[i]]=k; signs[i,used[i]]=s; used[i]+=1
        self.ids=torch.as_tensor(ids,device=device)
        self.signs=torch.as_tensor(signs,device=device)

    @torch.no_grad()
    def solve(self,z,strength,steps):
        if len(self.e)==0: return z.clone()
        strength=torch.as_tensor(strength,device=z.device,dtype=z.dtype)
        u=z.clone(); extrap=u.clone(); p=z.new_zeros((len(self.e),z.shape[1]))
        zero=z.new_zeros((1,z.shape[1])); t=self.step
        a,b=self.e[:,0],self.e[:,1]
        for _ in range(steps):
            p=(p+t*(extrap[a]-extrap[b])).clamp(-strength,strength)
            padded=torch.cat((p,zero),dim=0)
            div=(padded[self.ids]*self.signs[:,:,None]).sum(1)
            new=(u-t*div+t*z)/(1+t)
            extrap=2*new-u; u=new
        return u
