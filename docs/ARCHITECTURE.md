# Architecture and selection protocol

## Why this change

User-reported v1/v2 results show that predictive molecular smoothing is not a reliable surrogate for cortical-layer clustering. Wider kernels can explain abundant molecules while removing modest but reproducible layer contrasts. V3 changes the representation, penalty and selector together; it does not claim that any label-free objective solves this mismatch.

The model is not a graph autoencoder. Its learned parameters are a gene basis and data-selected program gains/TV strengths; spatial inference is a convex optimization problem, not an encoder reconstructing its own inputs. It removes the original coordinate-only tree bottleneck. It is a new implementation/proposal in this project, not a claim to have invented PCA, fused lasso, count splitting, or mixture selection.

## Four disjoint molecule roles

For each repeat, multinomially divide observed raw counts into A,B,C,D with probabilities 1/4 each, implemented with sequential binomial draws. A fits normalization statistics and the basis. B and C select program parameters. D selects the whole-output expert. Neither the basis nor program parameters are fitted using D. There are two independently randomized repeat splits (not independent biological replicates).

Conditional on a fixed realized count matrix, these shares are negatively dependent. Independent Poisson increments hold under an appropriate Poisson sampling model, not for arbitrary overdispersed/correlated counts. Normalization and log transforms also create bias and within-spot dependence. These are practical self-supervised criteria, not unbiased estimates of latent expression MSE or ARI. No claim of exact statistical coverage is made for the block margin.

## Gene programs

Y = log(1 + 10000 X / row_sum(X)). From A compute mean mu_g and s_g=max(std(Y_A,g),0.3). Let Z=(Y-mu)/s. A randomized SVD (fixed seed) supplies 64 right singular vectors, capped by matrix dimensions. Optional pseudoST expression, normalized to the same log convention and scaled by s, is projected outside that basis. Up to 12 nondegenerate reference singular directions are appended and orthogonalized. Reference type proportions and labels are not used; no reference mixture is forced into the answer.

For each basis vector, divide the projected coefficients by its RMS on A, floored at 0.1. This prevents a high-variance program alone dominating candidate selection. Genes receive moderate variance scaling rather than full noise biwhitening. This implementation is not BiPCA and does not estimate a Marchenko-Pastur rank.

## Spatial optimization

Build a coordinate-only undirected graph from the union of each spot's six nearest neighbours that lie within 1.5 median nearest-neighbour spacings. Large tissue gaps are not bridged. In irregular layouts this is only a local adjacency approximation, not a histological boundary detector. KNN ties can make graph details sensitive to library implementation or rotations.

For each normalized program z, solve

    u_lambda = argmin_u 0.5 sum_i (u_i-z_i)^2
                        + lambda sum_(i,j in E) |u_i-u_j|.

This is graph fused-lasso/total-variation denoising. Unlike squared-difference smoothing, an absolute-difference penalty can retain large jumps, though it can still flatten weak boundaries or produce plateaus. The Chambolle-Pock solver uses 160 iterations, step sizes 0.95/sqrt(2*d_max), so tau*sigma*||D||^2 <=0.95^2<1. Finite iterations approximate the optimizer; no exact convergence certificate is claimed. Padded incident-edge gathers compute D^T without CUDA atomic scatter reductions.

## Program selection

Search lambda in {0,0.15,0.5,1.5} and gain g in {0,0.5,0.75,1}. The candidate output is g*u_lambda. For each program, score B-to-C and C-to-B symmetrically:

    R = mean_i (prediction_i-target_i)^2
        + 0.5 mean_edges (delta prediction-delta target)^2.

The edge term measures preservation of independently observed local contrasts. It is not a direct boundary label. Compute each candidate's paired improvement over g=1,lambda=0 across 4-by-4 coordinate blocks. Require mean improvement > one block standard error, then take the best eligible risk. Otherwise keep g=1,lambda=0. Blocks are a conservative heuristic, not independent samples or a formal hypothesis test; multiple candidates are not multiplicity-adjusted.

Decode transformed programs plus 25% of the residual outside the basis. This residual path retains local expression excluded by the low-rank model. Negative reconstructed log expression is clipped to zero.

## Whole-output gate and fallback

Use D, untouched by basis and mode selection, to compare:

- Raw B expression.
- One-spacing Gaussian pooling of log-normalized B, including self, truncated at 3 spacings (the gate baseline).
- Mixtures of that Gaussian baseline and the program output with alpha={0.25,0.5,0.75,1}.

Every candidate is exponentiated, row-normalized and logged before scoring, matching the actual decoder convention. Compute gene-scaled node MSE plus 0.5 edge-contrast MSE, averaging over all genes. Again require one paired coordinate-block SE improvement over the Gaussian baseline. Otherwise keep the baseline. This does not guarantee a non-decrease in ARI, and our Gaussian implementation need not numerically match the user's v2 unless its self-weight/truncation also match.

The fourth view is held out from fitting the candidates but is used to SELECT the winner; its winning risk is optimistic and is not a final unbiased validation score. The gate can select the Gaussian branch on every real section: inspect audits rather than assuming the program branch improves results.

## Full-depth application

Keep the A-fitted basis and statistics fixed (no unstable refit/rotation of selected modes). Project all counts, use lambda_full=lambda/2, and transform gains by g_full=4g/(1-g+4g), preserving g=0 as zero. These are variance-scaling heuristics for fourfold depth, not exact results for log-normalized counts. They reduce full-depth regularization; they can fail at very low depths or severe overdispersion. The full-depth gate mixture is fixed from the quarter-depth experiment. If raw or Gaussian wins, use that full-depth estimator directly.

Each repeat's output is made nonnegative and normalized to 10,000; average the repeat outputs in log space, exponentiate and normalize once more. Return linear expression in the original spot/gene order. The evaluation applies its own normalization/log transform exactly as before. Zero-count spots may receive spatial or mean imputation; their split counts are recorded in the audit. No expression claim is supported for such spots without measurements.

## Related work and limits of novelty

- Chambolle & Pock, *A first-order primal-dual algorithm for convex problems with applications to imaging*: https://optimization-online.org/2010/06/2646/ . The TV solver follows this established method.
- Neufeld et al., *Inference after latent variable estimation for single-cell RNA sequencing data*: https://arxiv.org/abs/2207.00554 . Count splitting has prior statistical foundations under Poisson assumptions.
- Neufeld et al., *Negative binomial count splitting for single-cell RNA sequencing data*: https://arxiv.org/abs/2307.12985 . Overdispersion requires care; this implementation does not implement their NB split.
- Landa et al., *Biwhitening Reveals the Rank of a Count Matrix*: https://doi.org/10.1137/21M1456807 . Relevant prior work on heteroskedastic count matrices; the simpler variance scaling here is not their algorithm.

The contribution proposed here is the specific separation of program fitting, contrast-aware per-program selection, independent whole-output gating and a preserved one-spacing fallback. It is a benchmark-informed engineering hypothesis. There is no theorem or completed real-data experiment establishing superiority to SPIDER, STAGATE, or v2. Tune only on 151673 (or the fixed label-free rules), and treat the other section ARIs as final reporting after freezing the method.
