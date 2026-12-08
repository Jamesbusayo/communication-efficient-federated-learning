# Validation evidence

Executed in the build environment using Python 3.13.5 and CPU PyTorch. The exact direct dependency versions are listed in `requirements-tested.txt`.

- `PYTHONPATH=src pytest -q`: 11 tests passed, including dense codecs, sparse indices and byte budget, malformed packet rejection, error-feedback conservation, deterministic complete partitioning, weighted aggregation, confidence intervals and end-to-end execution/analysis.
- `fedcompress suite --matrix configs/smoke_matrix.json`: 10 synthetic runs completed (2 seeds, 5 variants, 2 rounds). The analysis command generated CSV and PNG files. Sample actual outputs are included in `examples/` and labelled synthetic. No target-reaching performance claim is made.
- Network validation: started two independent HTTP worker processes on localhost, ran the two-round synthetic baseline in remote mode, then repeated the same configuration locally. Final validation accuracy, test accuracy, test loss, and upload/download/total payload bytes matched exactly in that environment. This verifies the basic communication path, not deployment across hosts, security, realistic network behaviour or scale.
- The MNIST/Fashion-MNIST experiment matrices have not been executed. No claim about accuracy, convergence, statistical significance, novelty or bandwidth savings at a target accuracy on these datasets is supported yet.

Synthetic example output is an execution check, not benchmark data. Short runs with tiny datasets can have poor accuracy. Do not present them as publication results.
