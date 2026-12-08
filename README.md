# MAISE

## Spatial transcriptomics alignment and spatial effect inference

MAISE aligns spatial transcriptomics sections to a common reference and estimates
spatially varying expression effects. It connects expression-informed alignment
and spatial regression through a shared representation of coordinate uncertainty.

### MAISE-map

- Align reference and query sections using spatial graphs, shared expression
  representations, rigid initialization, and thin-plate-spline deformation.
- Identify overlapping support and retain matching weights.
- Sample joint coordinate uncertainty and save fitted alignment results.

### MAISE-infer

- Estimate local expression effects with **pooled local WLS** or **multiscale MGWR**.
- Include numeric covariates and propagate alignment uncertainty into standard errors.
- Export spatial effects, local tests, gene-level summaries, and plots.

## Installation

Create a Python 3.11 environment and follow the [installation guide](docs/installation.md)
to install PyTorch and the PyG sampler for your platform. Then install MAISE from
this repository:

```bash
git clone https://github.com/StaGill/MAISE.git
cd MAISE
python -m pip install '.[map,infer,plot]'
```

To install without cloning:

```bash
python -m pip install 'maise[map,infer,plot] @ git+https://github.com/StaGill/MAISE.git'
```

For CPU-only MGWR and plotting, install `'.[plot]'`.

## Quick start

```python
import maise

reference, query = maise.datasets.synthetic_pair(seed=42)
mapping = maise.map.fit(
    reference, query, seed=42, device="cpu", n_epochs=5,
    n_top_genes=64, hidden=64, z_shared=16, z_ko=8,
    n_programs=16, pool_super_ctrl=100, pool_super_ko=100,
)
mapping.sample_coordinates(n_draws=20, seed=42)

result = maise.infer.fit(
    reference, query, mapping=mapping, backend="pooled",
    genes=["Gene000", "Gene001"], k=80,
)
maise.pl.alignment(mapping)
maise.pl.effect(result, "Gene000")
result.gene_summary
```

Select `backend="mgwr"` to use coefficient-specific spatial bandwidths.

## Tutorials

1. [Align two sections](docs/tutorials/01_map.ipynb)
2. [Estimate spatial effects](docs/tutorials/02_infer.ipynb)
3. [Use your own AnnData files](docs/tutorials/03_own_data.ipynb)

See the [data format](docs/data-format.md), [method overview](docs/methods.md),
and [API reference](docs/api.md) for more detail. Tutorials generate their own
small synthetic datasets and require no external data downloads.

## Citation and support

Software citation metadata is available in [CITATION.cff](CITATION.cff).
Include the software version and repository URL in your methods.

Questions and bug reports are welcome through
[GitHub Issues](https://github.com/StaGill/MAISE/issues).

## License

MAISE is distributed under the [MIT license](LICENSE).
