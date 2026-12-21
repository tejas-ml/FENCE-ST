"""Cross-fitted programwise fused denoising. No tissue-label access."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import time
import numpy as np
import torch
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from .config import Config
from .data import counts_and_coordinates
from .spatial import topology, TV


def lognorm(x):
    return np.log1p(x*(1e4/np.maximum(x.sum(1,keepdims=True),1))).astype(np.float32)


def linearize(y):
    y=np.expm1(np.clip(y,0,np.log1p(1e4))).astype(np.float32)
    y*=1e4/np.maximum(y.sum(1,keepdims=True),1e-12)
    return y


def four_way(x,seed):
    rng=np.random.default_rng(seed)
    a=rng.binomial(x.astype(np.int64),.25)
    rem=x.astype(np.int64)-a
    b=rng.binomial(rem,1/3); rem-=b
    c=rng.binomial(rem,.5); d=rem-c
    return [v.astype(np.float32) for v in (a,b,c,d)]


def reference_matrix(psdata, genes, config):
    if psdata is None or not config.use_reference or config.reference_rank==0:
        return None
    if not psdata.var_names.is_unique:
        raise ValueError('Reference gene names must be unique')
    if len(genes.difference(psdata.var_names)):
        raise ValueError('Reference must contain all target genes; set use_reference=false to omit it')
    # Deterministic subsample bounds reference cost. No obs, fractions or annotations read.
    ids=np.linspace(0,psdata.n_obs-1,min(psdata.n_obs,4096),dtype=int)
    x=psdata[ids,genes].X
    x=np.asarray(x.toarray() if sparse.issparse(x) else x,dtype=np.float32)
    if x.size>config.max_dense_entries or not np.isfinite(x).all() or (x<0).any() or (x>20).any():
        raise ValueError('Reference .X must be nonnegative log1p expression (values <=20)')
    return lognorm(np.expm1(x)) if len(x)>1 else None


def basis(a,reference,cfg,seed):
    y=lognorm(a)
    mu=y.mean(0)
    # Moderate variance scaling avoids both abundant-gene domination and rare-gene explosion.
    scale=np.maximum(y.std(0),.3).astype(np.float32)
    z=(y-mu)/scale
    rank=min(cfg.rank,min(z.shape)-1)
    _,_,v=randomized_svd(z,n_components=rank,n_iter=4,random_state=seed)
    q=v.T
    ref_added=0
    if reference is not None:
        r=(reference-reference.mean(0))/scale
        r-=r@q@q.T
        _,s,v=randomized_svd(r,n_components=min(cfg.reference_rank,min(r.shape)-1),n_iter=3,random_state=seed)
        keep=s>max(float(s.max())*1e-5,1e-5) if len(s) else np.zeros(0,bool)
        extra=v[keep].T
        ref_added=extra.shape[1]
        q=np.linalg.qr(np.concatenate((q,extra),axis=1))[0]
    return mu,scale,q.astype(np.float32),ref_added


def losses(pred,target,edges,weight):
    """Per-spot, per-feature risk; edge contrast term shares endpoints equally."""
    out=(pred-target)**2
    if len(edges) and weight:
        a,b=edges[:,0],edges[:,1]
        diff=((pred[a]-pred[b])-(target[a]-target[b]))**2
        # Normalize global edge risk to average edge squared contrast, independently of degree.
        acc=np.zeros_like(out)
        np.add.at(acc,a,diff); np.add.at(acc,b,diff)
        out+=weight*len(out)/(2*len(edges))*acc
    return out


def blocked_se(diff,blocks):
    means=np.stack([diff[blocks==b].mean(0) for b in np.unique(blocks)])
    return means.std(0,ddof=1)/np.sqrt(len(means)) if len(means)>1 else np.full(diff.shape[1:],np.inf)


def select_modes(zb,zc,edges,blocks,tv,cfg,device):
    # z's are standardized to unit training-view RMS by caller.
    tb=torch.as_tensor(zb,device=device); tc=torch.as_tensor(zc,device=device)
    base=.5*(losses(zb,zc,edges,cfg.contrast_weight)+losses(zc,zb,edges,cfg.contrast_weight))
    best=base.mean(0); bestgain=np.ones(zb.shape[1],np.float32); bestlam=np.zeros_like(bestgain)
    for lam in cfg.tv_strengths:
        ub=tv.solve(tb,float(lam),cfg.tv_steps).cpu().numpy()
        uc=tv.solve(tc,float(lam),cfg.tv_steps).cpu().numpy()
        for gain in cfg.gains:
            risk=.5*(losses(gain*ub,zc,edges,cfg.contrast_weight)+losses(gain*uc,zb,edges,cfg.contrast_weight))
            mean=risk.mean(0)
            # Compare every candidate to the fixed no-op, never to a moving incumbent.
            margin=cfg.selection_margin*blocked_se(base-risk,blocks)
            take=(mean<best)&(base.mean(0)-mean>margin)
            best[take]=mean[take]; bestgain[take]=gain; bestlam[take]=lam
    return bestgain,bestlam,{'baseline_risk':float(base.mean()),'selected_risk':float(best.mean()),
                           'gain':bestgain.tolist(),'lambda':bestlam.tolist()}


def program_output(y,mu,scale,q,rms,gain,lam,tv,cfg,device,depth_ratio=1):
    z=(y-mu)/scale
    latent=z@q
    # Variance-to-signal odds transfer from 1/4 counts to full counts (heuristic).
    g=np.where(gain>0,depth_ratio*gain/(1-gain+depth_ratio*gain+1e-12),0)
    strength=lam/np.sqrt(depth_ratio)
    fused=tv.solve(torch.as_tensor(latent/rms,device=device),strength,cfg.tv_steps).cpu().numpy()
    refined=fused*rms*g
    residual=z-latent@q.T
    return np.maximum(mu+scale*(refined@q.T+cfg.residual_keep*residual),0).astype(np.float32)


def fit_counts(x,xy,reference=None,config=None,device='cpu',random_seed=3156):
    cfg=config or Config()
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; pass device="cpu" explicitly')
    start=time.perf_counter()
    edges,pool,blocks,spacing=topology(xy)
    full=lognorm(x); outputs=[]; audits=[]
    previous_threads=torch.get_num_threads()
    previous_det=torch.are_deterministic_algorithms_enabled()
    previous_warn=torch.is_deterministic_algorithms_warn_only_enabled()
    previous_tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.set_num_threads(cfg.cpu_threads)
        torch.use_deterministic_algorithms(cfg.deterministic)
        torch.backends.cuda.matmul.allow_tf32=False
        with threadpool_limits(limits=cfg.cpu_threads),torch.inference_mode():
            tv=TV(len(x),edges,device)
            for repeat in range(cfg.repeats):
                seed=int(random_seed)+1009*repeat
                a,b,c,d=four_way(x,seed)
                mu,scale,q,nref=basis(a,reference,cfg,seed)
                yb,yc,yd=map(lognorm,(b,c,d))
                za=((lognorm(a)-mu)/scale)@q
                rms=np.maximum(np.sqrt(np.mean(za**2,axis=0)),.1)
                zb=((yb-mu)/scale)@q/rms; zc=((yc-mu)/scale)@q/rms
                gain,lam,audit=select_modes(zb,zc,edges,blocks,tv,cfg,device)
                pb=program_output(yb,mu,scale,q,rms,gain,lam,tv,cfg,device)
                pooled=pool@yb
                # Independent fourth view D gates the whole output, including basis loss.
                # Match actual output -> normalize -> log1p before scoring.
                def risk(y):
                    actual=lognorm(linearize(y))
                    per=np.zeros(len(y),np.float64)
                    # Bound peak memory: never allocate edges x all genes.
                    for lo in range(0,y.shape[1],256):
                        hi=min(lo+256,y.shape[1])
                        error=(actual[:,lo:hi]-yd[:,lo:hi])/scale[lo:hi]
                        per+=np.sum(error**2,axis=1)
                        if len(edges) and cfg.contrast_weight:
                            aidx,bidx=edges[:,0],edges[:,1]
                            edge=np.sum((error[aidx]-error[bidx])**2,axis=1)
                            factor=cfg.contrast_weight*len(y)/(2*len(edges))
                            np.add.at(per,aidx,factor*edge); np.add.at(per,bidx,factor*edge)
                    return per/y.shape[1]
                base_risk=risk(pooled)
                candidates=[('raw',None)]+[('program',alpha) for alpha in cfg.program_alphas]
                selected=('gaussian',0.); best=float(base_risk.mean()); trials=[]
                for name,alpha in candidates:
                    candidate=yb if name=='raw' else (1-alpha)*pooled+alpha*pb
                    r=risk(candidate); se=float(blocked_se((base_risk-r)[:,None],blocks)[0])
                    eligible=float((base_risk-r).mean())>cfg.selection_margin*se
                    trials.append({'expert':name,'alpha':alpha,'risk':float(r.mean()),'paired_block_se':se,'eligible':bool(eligible)})
                    if eligible and r.mean()<best:
                        selected=(name,alpha); best=float(r.mean())
                if selected[0]=='raw': result=full
                elif selected[0]=='gaussian': result=pool@full
                else:
                    pfull=program_output(full,mu,scale,q,rms,gain,lam,tv,cfg,device,depth_ratio=4)
                    result=(1-selected[1])*(pool@full)+selected[1]*pfull
                outputs.append(lognorm(linearize(result)))
                audit.update({'seed':seed,'rank':q.shape[1],'reference_directions':nref,
                              'expert':selected[0],'alpha':selected[1],'trials':trials,
                              'gaussian_risk':float(base_risk.mean()),'selected_gate_risk':best,
                              'quarter_count_zero_spots':[int((v.sum(1)==0).sum()) for v in (a,b,c,d)]})
                audits.append(audit)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_det,warn_only=previous_warn)
        torch.backends.cuda.matmul.allow_tf32=previous_tf32
    result=linearize(np.mean(outputs,axis=0))
    return result,{'architecture':'FENCE-ST v3 / cross-fitted programwise fused denoiser',
                   'config':cfg.to_dict(),'seed':int(random_seed),'device':str(device),
                   'seconds':time.perf_counter()-start,'spacing':spacing,'edges':len(edges),'folds':audits,
                   'selection_uses_labels':False,'reference_used':reference is not None,
                   'note':'Selection risks are not independent test scores or ARI estimates.'}


def fit(adata,psdata=None,config=None,device='cuda:0',random_seed=3156):
    cfg=config or Config()
    counts,xy=counts_and_coordinates(adata,cfg.max_dense_entries)
    ref=reference_matrix(psdata,adata.var_names,cfg)
    return fit_counts(counts,xy,ref,cfg,device,random_seed)
