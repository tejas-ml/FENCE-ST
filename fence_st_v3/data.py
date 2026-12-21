"""Whitelisted data access. Training never reads realST.obs or realST.uns."""
import hashlib
import pickle
from pathlib import Path
import numpy as np
from scipy import sparse


def dense(x, max_entries=30000000):
    if len(x.shape) != 2 or np.prod(x.shape) > max_entries:
        raise ValueError(f"Matrix {x.shape} exceeds max_dense_entries={max_entries}")
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)


def counts_and_coordinates(adata, max_entries=30000000):
    if not adata.var_names.is_unique or not adata.obs_names.is_unique:
        raise ValueError("Gene and spot names must be unique; resolve duplicates explicitly")
    if adata.n_obs < 3 or adata.n_vars < 2:
        raise ValueError("At least three spots and two genes are required")
    if adata.raw is not None:
        if not adata.raw.var_names.is_unique:
            raise ValueError("Duplicate gene names in .raw")
        missing = adata.var_names.difference(adata.raw.var_names)
        if len(missing):
            raise ValueError(f".raw is missing {len(missing)} selected genes")
        raw = adata.raw[:, adata.var_names].X
    elif "counts" in adata.layers:
        raw = adata.layers["counts"]
    else:
        raise ValueError("Raw UMI counts are required in .raw.X or layers['counts']; .X is not used as counts")
    x = dense(raw, max_entries)
    if x.shape != adata.shape or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Raw counts must be finite, non-negative and match the selected genes")
    if not np.allclose(x, np.rint(x), atol=1e-5, rtol=0):
        raise ValueError("Non-integer raw counts: normalized/log-transformed data cannot be thinned")
    if x.max() > 2**24 or x.sum() <= 0:
        raise ValueError("Counts must be nonzero overall and exactly representable as float32 integers")
    xy = np.asarray(adata.obsm.get("spatial"), dtype=np.float64)
    if xy.shape != (adata.n_obs, 2) or not np.isfinite(xy).all():
        raise ValueError("obsm['spatial'] must contain finite n_spots x 2 coordinates")
    return x, xy


def matrix_fingerprint(x, xy, genes, spots):
    h = hashlib.sha256()
    for a in (x, xy):
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    for names in (genes, spots):
        for n in names:
            b = str(n).encode()
            h.update(len(b).to_bytes(8, "little"))
            h.update(b)
    return h.hexdigest()


def split_counts(x, fraction, seed):
    a = np.random.default_rng(seed).binomial(x.astype(np.int64), fraction).astype(np.float32)
    return a, x - a


def load_bundle(path):
    """Only load trusted pickle files: pickle can execute code."""
    path = Path(path)
    if path.suffix == ".h5ad":
        import anndata as ad
        return ad.read_h5ad(path), None
    with path.open("rb") as f:
        bundle = pickle.load(f)
    if not isinstance(bundle, dict) or "realST" not in bundle:
        raise ValueError("Expected a trusted pickle dict with realST and optional pseudoST")
    return bundle["realST"], bundle.get("pseudoST")

