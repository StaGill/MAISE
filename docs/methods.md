# Method overview

## MAISE-map

MAISE-map learns shared and condition-specific expression representations on
within-section spatial graphs. It pools observations into superpoints, identifies
reciprocal anchors, estimates a rigid initialization, and fits a thin-plate-spline
deformation of the query toward the fixed reference. Conformal support gates
identify overlapping support and retain explicit unmatched observations.

Coordinates are represented in a joint min–max-normalized frame. The result
stores both the original coordinates and this shared frame. Reference coordinates
remain fixed during alignment and coordinate sampling.

Joint coordinate samples are generated from the fitted pair-posterior alignment
state. Each sample is an entire query-coordinate field, preserving the spatial
dependence induced by the shared mapping. Saving the fitted state supports
coordinate replay and additional sampling without repeating neural training.

## MAISE-infer

Both inference backends operate on common support and a design matrix containing
an intercept, a condition contrast, and optional numeric covariates. Reference
and query are coded as −0.5 and +0.5, respectively, so the condition coefficient
represents **query minus reference**.

Raw counts are normalized by their full library sizes to 10,000 counts and
log-transformed. Selected genes are standardized for fitting; reported effects
and standard errors are restored to log1p(CP10k) expression units. Numeric
covariates are standardized across the observations retained for inference.

### Pooled local WLS

At each reference knot, the model uses a shared spatial neighborhood for all
coefficients and genes. Gaussian distance weights define a local weighted
least-squares estimate. The `k` parameter selects the neighborhood size.
The implementation supports CPU and CUDA execution.

### Multiscale MGWR

MGWR uses coefficient-specific neighborhoods and backfitting. Bandwidth candidates
can be supplied explicitly and are selected by AICc. The fitted bandwidths and
convergence information are retained in result metadata. This backend runs on CPU.

### Coordinate uncertainty and reporting

`uncertainty="total"` propagates joint coordinate draws around the fitted canonical
model and reports response variance, alignment variance, and their sum. The
result includes the backend-specific degrees of freedom and local tests.
For MGWR, the coordinate propagation conditions on the selected bandwidths.

`uncertainty="response"` computes response-only uncertainty without requiring
coordinate samples. Uncomputed alignment and total standard errors are represented
as missing values, rather than measured zeros.

The gene summary aggregates local p-values with ACAT and applies Benjamini–Hochberg
correction across the requested gene family. Estimation status is retained in
both the local table and gene summary.
