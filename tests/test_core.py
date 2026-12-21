import json
import numpy as np
import pandas as pd
import pytest
import torch
import anndata as ad
from scipy.optimize import minimize
from fence_st_v3 import Config, fit
from fence_st_v3.core import four_way, basis, lognorm, linearize, select_modes
from fence_st_v3.spatial import TV, topology
from model import train


def sample():
    rng=np.random.default_rng(47)
    xy=np.array([(i,j) for i in range(7) for j in range(7)],float)
    rate=np.ones((49,30)); rate[xy[:,0]>3,:10]=8; rate[xy[:,0]<=3,10:20]=8
    x=rng.poisson(rate).astype(np.float32)
    obj=ad.AnnData(lognorm(x),obs=pd.DataFrame(index=[f's{i}' for i in range(49)]),var=pd.DataFrame(index=[f'g{i}' for i in range(30)]))
    obj.layers['counts']=x; obj.obsm['spatial']=xy
    return obj


def cfg(**kw):
    return Config(rank=6,reference_rank=2,repeats=1,tv_steps=50,cpu_threads=1,**kw)


def test_four_way_conservation():
    x=sample().layers['counts']; parts=four_way(x,3156)
    np.testing.assert_array_equal(sum(parts),x)
    assert all((p>=0).all() for p in parts)
    assert all(np.array_equal(a,b) for a,b in zip(parts,four_way(x,3156)))


def test_solver_matches_convex_reference():
    # Independent scalar convex optimization oracle, not another TV implementation.
    z=np.array([[0.],[2.],[5.]],np.float32); edges=np.array([[0,1],[1,2]])
    lam=.3
    out=TV(3,edges,'cpu').solve(torch.tensor(z),lam,500).numpy().ravel()
    objective=lambda u: .5*np.sum((u-z.ravel())**2)+lam*np.abs(np.diff(u)).sum()
    oracle=minimize(objective,z.ravel(),method='Powell',options={'xtol':1e-10,'ftol':1e-10})
    np.testing.assert_allclose(out,oracle.x,atol=1e-4)
    assert objective(out)<objective(z.ravel())


def test_solver_zero_strength_and_constant_signal():
    edges=np.array([[0,1],[1,2]]); tv=TV(3,edges,'cpu')
    z=torch.tensor([[0.,2.],[3.,2.],[9.,2.]])
    np.testing.assert_allclose(tv.solve(z,0.,100),z,atol=1e-5)
    np.testing.assert_allclose(tv.solve(z,1.,100)[:,1],2,atol=1e-5)


def test_graph_no_long_gap_and_rotation_invariance():
    xy=sample().obsm['spatial']; e,p,b,s=topology(xy)
    rotation=np.array([[0.,-1.],[1.,0.]])
    ee,pp,_,ss=topology(xy@rotation*7+100)
    assert s==1 and ss==7
    assert np.all(np.linalg.norm(xy[e[:,0]]-xy[e[:,1]],axis=1)<=1.5)
    np.testing.assert_allclose(np.asarray(p.sum(1)).ravel(),1,atol=1e-6)
    # KNN ties can change local graph, but the radius Gaussian expert is invariant.
    np.testing.assert_allclose(p.toarray(),pp.toarray(),atol=1e-6)


def test_end_to_end_determinism_and_label_isolation():
    a=sample(); y,audit=fit(a,None,cfg(),'cpu',3)
    b=a.copy(); b.obs['Ground Truth']=['secret']*len(b); b.uns['rad_cutoff']=999
    b.X[:]=999
    yy,audit2=fit(b,None,cfg(),'cpu',3)
    np.testing.assert_array_equal(y,yy)
    assert y.shape==a.shape and np.isfinite(y).all() and (y>=0).all()
    np.testing.assert_allclose(y.sum(1),1e4,atol=.01)
    assert audit['selection_uses_labels'] is False
    assert audit['folds'][0]['expert'] in ('raw','gaussian','program')


def test_raw_gene_alignment_and_validation():
    a=sample(); original=a.layers['counts'].copy()
    raw=ad.AnnData(original[:,::-1],var=pd.DataFrame(index=a.var_names[::-1]),obs=a.obs.copy())
    a.raw=raw
    from fence_st_v3.data import counts_and_coordinates
    np.testing.assert_array_equal(counts_and_coordinates(a)[0],original)
    a.raw=None; a.layers['counts'][0,0]=.3
    with pytest.raises(ValueError,match='Non-integer'): fit(a,None,cfg(),'cpu')


def test_reference_order_and_no_annotation_use():
    a=sample(); ref=a.copy(); ref.obs['celltype']='do not read'
    y,audit=fit(a,ref,cfg(),'cpu',8)
    yy,_=fit(a,ref[:,::-1].copy(),cfg(),'cpu',8)
    np.testing.assert_allclose(y,yy,atol=1e-5)
    assert audit['reference_used']


def test_adapter_h5ad_roundtrip(tmp_path,monkeypatch):
    p=tmp_path/'config.json'; p.write_text(json.dumps(cfg().to_dict()))
    monkeypatch.setenv('FENCE_V3_CONFIG',str(p)); monkeypatch.setenv('FENCE_V3_RUN_DIR',str(tmp_path))
    a=sample(); assert train(a,None,device='cpu') is a
    a.write_h5ad(tmp_path/'out.h5ad')
    b=ad.read_h5ad(tmp_path/'out.h5ad')
    np.testing.assert_array_equal(a.layers['denoised'],b.layers['denoised'])
    assert (tmp_path/'selection.json').exists()


def test_counts_split_basis_isolation():
    parts=four_way(sample().layers['counts'],42)
    first=basis(parts[0],None,cfg(),1)
    parts[1][:]=500; parts[2][:]=0; parts[3][:]=1
    second=basis(parts[0],None,cfg(),1)
    for a,b in zip(first[:3],second[:3]): np.testing.assert_array_equal(a,b)


def test_no_spatial_evidence_keeps_constant_modes():
    xy=sample().obsm['spatial']; e,_,blocks,_=topology(xy)
    z=np.ones((len(xy),2),np.float32)
    gain,lam,_=select_modes(z,z,e,blocks,TV(len(xy),e,'cpu'),cfg(),'cpu')
    np.testing.assert_array_equal(gain,1); np.testing.assert_array_equal(lam,0)


def test_global_torch_settings_restored():
    old=torch.get_num_threads(); deterministic=torch.are_deterministic_algorithms_enabled()
    fit(sample(),None,cfg(),'cpu')
    assert torch.get_num_threads()==old
    assert torch.are_deterministic_algorithms_enabled()==deterministic


def test_config_errors_and_duplicate_coordinates():
    with pytest.raises(ValueError): Config(rank=0)
    with pytest.raises(ValueError): Config(tv_strengths=(1,))
    a=sample(); a.obsm['spatial'][0]=a.obsm['spatial'][1]
    with pytest.raises(ValueError,match='Duplicate'): fit(a,None,cfg(),'cpu')
