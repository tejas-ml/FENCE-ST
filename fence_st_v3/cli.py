import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .config import Config
from .core import fit
from .data import load_bundle, counts_and_coordinates, matrix_fingerprint


def dump(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(path)


def train_command(args):
    ad,ps=load_bundle(args.input)
    y,audit=fit(ad,ps,Config.load(args.config),args.device,args.seed)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    np.save(out/'denoised.npy',y)
    dump(out/'selection.json',audit)
    dump(out/'gene_order.json',ad.var_names.tolist())
    dump(out/'spot_order.json',ad.obs_names.tolist())
    if args.save_h5ad:
        ad.layers['denoised']=y; ad.uns['fence_v3_audit']=json.dumps(audit)
        ad.write_h5ad(out/'denoised.h5ad')
    print(json.dumps({'out':str(out),'seconds':audit['seconds'],'choices':[(f['expert'],f['alpha']) for f in audit['folds']]}))


def benchmark(args):
    # Evaluation imports and label access live entirely outside the model.
    from .evaluation import DLPFC, dataset_path, evaluation_environment, score
    cfg=Config.load(args.config); env=evaluation_environment()
    names=args.sections or DLPFC
    if len(set(names))!=len(names) or len(set(args.seeds))!=len(args.seeds):
        raise ValueError('Sections and seeds must be unique')
    out=Path(args.out); rows=[]
    for name in names:
        for seed in args.seeds:
            source=dataset_path(args.root,name)
            digest=hashlib.sha256()
            with source.open('rb') as handle:
                for block in iter(lambda: handle.read(1024*1024),b''): digest.update(block)
            ad,ps=load_bundle(source)
            counts,xy=counts_and_coordinates(ad,cfg.max_dense_entries)
            provenance={'source_sha256':digest.hexdigest(),'data':matrix_fingerprint(counts,xy,ad.var_names,ad.obs_names),
                        'config':cfg.to_dict(),'seed':seed,'evaluation':env}
            y,audit=fit(ad,ps,cfg,args.device,seed)
            metrics,labels=score(ad,y)
            run=out/name/str(seed); run.mkdir(parents=True,exist_ok=True)
            dump(run/'metrics.json',metrics); dump(run/'selection.json',audit)
            dump(run/'provenance.json',provenance); labels.to_csv(run/'clusters.csv',index=False)
            if args.save_expression: np.save(run/'denoised.npy',y)
            rows.append({'section':name,'seed':seed,**{k:v for k,v in metrics.items() if isinstance(v,(float,int))}})
            print(name,seed,metrics['ARI'],flush=True)
    import pandas as pd
    frame=pd.DataFrame(rows); out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'per_run.csv',index=False)
    by=frame.groupby('section').mean(numeric_only=True).drop(columns=['seed'])
    by.to_csv(out/'per_section.csv')
    complete=set(DLPFC).issubset(by.index)
    summary={'complete_DLPFC12':complete,'seeds':args.seeds,'selection':'label-free; frozen configuration',
             'evaluation':env,'per_section_ARI':by['ARI'].to_dict()}
    if complete:
        ari=by.loc[DLPFC,'ARI']
        summary.update(DLPFC12_mean_ARI=float(ari.mean()),DLPFC12_SD_ARI=float(ari.std()),
                       exceeds_historical_SPIDER=bool(ari.mean()>.5082),historical_SPIDER_ARI=.5082)
        summary['donor_mean_ARI']={f'donor_{i+1}':float(ari.iloc[i*4:(i+1)*4].mean()) for i in range(3)}
    dump(out/'summary.json',summary)
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description='FENCE-ST v3; no domain labels used by fitting')
    sub=p.add_subparsers(dest='command',required=True)
    tr=sub.add_parser('train'); tr.add_argument('--input',required=True); tr.add_argument('--out',required=True)
    tr.add_argument('--seed',type=int,default=3156); tr.add_argument('--save-h5ad',action='store_true')
    be=sub.add_parser('benchmark'); be.add_argument('--root',required=True); be.add_argument('--out',required=True)
    be.add_argument('--sections',nargs='+'); be.add_argument('--seeds',nargs='+',type=int,default=[3156,0,1])
    be.add_argument('--save-expression',action='store_true')
    for parser in (tr,be):
        parser.add_argument('--device',default='cuda:0'); parser.add_argument('--config')
    args=p.parse_args()
    (train_command if args.command=='train' else benchmark)(args)
