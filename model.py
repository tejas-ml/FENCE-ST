"""Drop-in benchmark adapter; returns adata with a linear-expression layer."""
import json
import os
from pathlib import Path
from fence_st_v3 import Config, fit


def train(adata, psdata, key_added='denoised', device='cuda:0', random_seed=3156):
    config=Config.load(os.environ.get('FENCE_V3_CONFIG'))
    expression,audit=fit(adata,psdata,config,device,random_seed)
    adata.layers[key_added]=expression
    # Store JSON string: portable through AnnData h5ad serialization.
    adata.uns[key_added+'_fence_v3_audit']=json.dumps(audit)
    out=os.environ.get('FENCE_V3_RUN_DIR')
    if out:
        path=Path(out); path.mkdir(parents=True,exist_ok=True)
        (path/'selection.json').write_text(json.dumps(audit,indent=2))
    return adata
