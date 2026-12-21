"""Fixed user-supplied SPIDER-style evaluation; clustering is never used in fit."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, homogeneity_score, matthews_corrcoef, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

DLPFC = ["151507", "151508", "151509", "151510", "151669", "151670",
         "151671", "151672", "151673", "151674", "151675", "151676"]
DATASET_NAMES = DLPFC + ["CID44971"]
K, N_PCA, EVAL_SEED, LABEL = 7, 20, 3156, "Ground Truth"


def dataset_path(root, name):
    if name not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset {name}")
    return Path(root) / (f"data/processed/dlpfc12/DLPFC_{name}.pickle" if name in DLPFC else "data/processed/CID44971_experiment.pickle")


def rscript_path():
    path = shutil.which("Rscript")
    if path is None:
        raise RuntimeError("Rscript is missing. Install R and mclust; see docs/SETUP.md. No clustering fallback is allowed.")
    return path


def evaluation_environment():
    try:
        import scanpy as sc
    except ImportError as exc:
        raise RuntimeError("Scanpy evaluation dependencies are missing or incompatible. Use docs/SETUP.md and requirements-benchmark-py310.txt.") from exc
    import sklearn
    script = 'if (!requireNamespace("mclust", quietly=TRUE)) stop("mclust is not installed"); cat(as.character(getRversion()), "\\n", as.character(packageVersion("mclust")), "\\n", sep="")'
    r = subprocess.run([rscript_path(), "--vanilla", "-e", script], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"R/mclust preflight failed: {r.stderr}")
    lines = r.stdout.strip().splitlines()
    return {"scanpy": sc.__version__, "scikit_learn": sklearn.__version__, "numpy": np.__version__,
            "R": lines[-2], "mclust": lines[-1], "K": K, "PCA": N_PCA, "model": "EEI", "clustering_seed": EVAL_SEED}


def mclust(pcs):
    """Rscript replaces rpy2 transport, not the statistical procedure."""
    with tempfile.TemporaryDirectory(prefix="fence_mclust_") as tmp:
        source, dest = Path(tmp)/"pcs.csv", Path(tmp)/"labels.txt"
        np.savetxt(source, pcs, delimiter=",", fmt="%.17g")
        script = '''args <- commandArgs(trailingOnly=TRUE)
if (!requireNamespace("mclust", quietly=TRUE)) stop("mclust is not installed")
x <- as.matrix(read.csv(args[1], header=FALSE, check.names=FALSE))
set.seed(3156)
fit <- mclust::Mclust(x, G=7, modelNames="EEI", verbose=FALSE)
if (is.null(fit) || is.null(fit$classification)) stop("mclust EEI failed")
write.table(fit$classification, file=args[2], row.names=FALSE, col.names=FALSE, quote=FALSE)
'''
        rfile = Path(tmp)/"cluster.R"
        rfile.write_text(script)
        r = subprocess.run([rscript_path(), "--vanilla", str(rfile), str(source), str(dest)], capture_output=True, text=True)
        if r.returncode or not dest.exists():
            raise RuntimeError(f"mclust EEI failed: {r.stderr}")
        labels = np.loadtxt(dest, dtype=int, ndmin=1)
    if labels.shape != (len(pcs),):
        raise RuntimeError("mclust returned the wrong number of labels")
    return labels


def cluster_expression(expression):
    import scanpy as sc
    x = np.asarray(expression, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Denoised expression must be a finite non-negative matrix")
    if min(x.shape) <= N_PCA:
        raise ValueError("Fixed ARPACK PCA(20) requires both dimensions > 20")
    tmp = sc.AnnData(x)
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    pcs = sc.tl.pca(tmp.X, n_comps=N_PCA, svd_solver="arpack", random_state=EVAL_SEED)
    return mclust(pcs)


def global_metrics(pred, true):
    return {"ARI": adjusted_rand_score(true, pred), "NMI": normalized_mutual_info_score(true, pred),
            "HS_spider_call": homogeneity_score(pred, true), "homogeneity": homogeneity_score(true, pred),
            "completeness": homogeneity_score(pred, true)}


def radius_graph(xy, radius):
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Evaluation rad_cutoff must be positive")
    a = NearestNeighbors(radius=radius).fit(xy).radius_neighbors_graph(xy, mode="connectivity")
    a.setdiag(0)
    a.eliminate_zeros()
    return a.tocsr()


def boundary_mask(codes, a):
    return np.array([np.any(codes[a.indices[a.indptr[i]:a.indptr[i+1]]] != codes[i]) for i in range(len(codes))])


def coherence(codes, a):
    s, d = a.nonzero()
    keep = s < d
    if not keep.any():
        raise ValueError("No annotated radius-graph edges; task metrics are undefined")
    return float(np.mean(codes[s[keep]] == codes[d[keep]]))


def task_metrics(pred, true, a):
    t, p = pd.factorize(true)[0], pd.factorize(pred)[0]
    tb, pb = boundary_mask(t, a), boundary_mask(p, a)
    domains, clusters = np.unique(true), np.unique(pred)
    jaccard = np.array([[np.sum((true == x) & (pred == y)) / np.sum((true == x) | (pred == y)) for y in clusters] for x in domains])
    r, c = linear_sum_assignment(-jaccard)
    per = {str(domains[i]): float(jaccard[i,j]) for i,j in zip(r,c)}
    return {"boundary_MCC": float(matthews_corrcoef(tb,pb)) if pb.any() and not pb.all() else 0.0,
            "coherence_minus_truth": coherence(p,a)-coherence(t,a),
            "mean_domain_jaccard": float(np.mean(list(per.values()))), "per_domain_jaccard": per,
            "unmatched_domains": [str(x) for x in domains if str(x) not in per]}


def score(adata, expression):
    if expression.shape != adata.shape:
        raise ValueError("Output expression shape differs from input")
    # These labels are accessed ONLY after fitting has finished.
    original = adata.obs[LABEL]
    true = original.astype(str).to_numpy()
    ok = original.notna().to_numpy() & ~pd.Series(true).isin(["nan", "NaN"]).to_numpy()
    if not ok.any():
        raise ValueError("No annotated spots")
    pred = cluster_expression(expression)
    a = radius_graph(np.asarray(adata.obsm["spatial"], float), float(adata.uns["rad_cutoff"]))
    a = a[np.flatnonzero(ok)][:, np.flatnonzero(ok)]
    metrics = {**global_metrics(pred[ok],true[ok]), **task_metrics(pred[ok].astype(str),true[ok],a)}
    return metrics, pd.DataFrame({"barcode": adata.obs_names, "cluster": pred})

