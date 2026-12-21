"""Execution/behavior checks, never a substitute for the real fixed benchmark."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from fence_st_v3.core import fit_counts, lognorm, linearize
from fence_st_v3.spatial import topology
from fence_st_v3 import Config


def generate(side,genes,kind,seed=123):
    rng=np.random.default_rng(seed)
    xy=np.array([(i,j) for i in range(side) for j in range(side)],float)
    n=len(xy); latent=np.zeros((n,6))
    if kind=='layers':
        region=np.minimum((xy[:,0]*6/side).astype(int),5)
        latent[np.arange(n),region]=1
    elif kind=='gradient':
        latent[:,0]=xy[:,0]/side; latent[:,1]=xy[:,1]/side
        latent[:,2]=np.sin(xy[:,0]*np.pi/side)
    elif kind=='unstructured':
        region=rng.integers(0,6,n); latent[np.arange(n),region]=1
    else: raise ValueError(kind)
    load=rng.normal(0,.8,(6,genes))
    eta=latent@load+rng.normal(-.2,.3,(1,genes))
    composition=np.exp(eta); composition/=composition.sum(1,keepdims=True)
    depth=rng.lognormal(np.log(genes*3),.4,n)
    counts=rng.poisson(depth[:,None]*composition).astype(np.float32)
    truth=1e4*composition
    return counts,xy,truth


def main():
    p=argparse.ArgumentParser(); p.add_argument('--size-check',action='store_true'); p.add_argument('--device',default='cpu')
    p.add_argument('--out',default='examples/synthetic_validation.json'); args=p.parse_args()
    records=[]
    kinds=['layers'] if args.size_check else ['layers','gradient','unstructured']
    for kind in kinds:
        x,xy,truth=generate(64 if args.size_check else 16,3000 if args.size_check else 160,kind)
        cfg=Config() if args.size_check else Config(rank=24,reference_rank=0,tv_steps=100)
        y,audit=fit_counts(x,xy,None,cfg,args.device,3156)
        _,pool,_,_=topology(xy)
        gaussian=linearize(pool@lognorm(x))
        mse=lambda a:float(np.mean((np.log1p(a)-np.log1p(truth))**2))
        record={'kind':kind,'shape':list(x.shape),'raw_log_MSE':mse(linearize(lognorm(x))),
                'gaussian_log_MSE':mse(gaussian),'v3_log_MSE':mse(y),
                'finite':bool(np.isfinite(y).all()),'nonnegative':bool((y>=0).all()),
                'max_rowsum_error':float(np.max(np.abs(y.sum(1)-1e4))), 'audit':audit}
        records.append(record)
        print(json.dumps({k:v for k,v in record.items() if k!='audit'}),audit['seconds'],flush=True)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(records,indent=2))
if __name__=='__main__': main()
