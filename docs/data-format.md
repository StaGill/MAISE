# Input and output

## AnnData inputs

Pass two AnnData objects: a fixed **reference** and a moving **query**.

| Field | Contents |
|---|---|
| `obs_names` | Unique observation identifiers within each section |
| `var_names` | Unique gene identifiers |
| `layers['counts']` | Non-negative, finite raw counts, dense or sparse |
| `obsm['spatial']` | Finite two-dimensional coordinates, one row per observation |
| `obs` | Optional numeric covariates used by inference |

Use the same gene identifiers and coordinate units across sections. The two
sections may contain different genes; MAISE selects the common genes for the
requested operation. Preserve the complete raw count layer for library-size
normalization. Do not replace it with the high-variable-gene matrix.

Gene and observation identifiers remain associated with their original rows.
The mapping result records the ordered identifiers used for the fit. Inference
requires the corresponding AnnData rows in that order.

## Alignment results

`MapResult` contains the original and common-frame coordinates, reference/query
identifiers, overlap-support masks, matching information, fitted alignment state,
and optional joint coordinate samples. Reference coordinates are fixed in the
common frame. Coordinate samples move query observations jointly.

## Inference results

`InferenceResult.estimates` is a tidy table of reference locations and genes with
the spatial effect, standard-error components, degrees of freedom, local tests,
and estimation status. `gene_summary` contains gene-level p-values, BH-adjusted
q-values, and status. `metadata` records the backend, preprocessing, fitting
parameters, and expression scale.

Call `result.save('result.h5')` to write the result together with a `.sha256`
checksum sidecar. Keep both files together and reload with `maise.io.load`.
Original expression matrices are not included in saved mapping results; retain
the input AnnData files for subsequent inference.
