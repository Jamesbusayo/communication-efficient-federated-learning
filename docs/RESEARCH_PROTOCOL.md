# Research protocol (draft, to approve before the main study)

## Objective and definitions

Evaluate uplink model-update compression under heterogeneous client data and bandwidth. Separate the algorithm's effect on accuracy and convergence from the communication representation. The primary benchmark is MNIST; Fashion-MNIST provides an optional replication. Use public datasets only, not confidential bank or personal data. Federated learning alone does not provide differential privacy or protection against model inversion. This prototype does not implement either secure aggregation or differential privacy.

At round t, client i receives the global vector w_t, trains for E local epochs, and calculates delta_i = w_local_i - w_t. The server computes w_(t+1) = w_t + sum_i (n_i / sum_j n_j) decode(packet_i). With no compression this is FedAvg (up to floating-point rounding). All clients participate synchronously; no client dropout or partial participation. The model has no batch-normalisation buffers. SGD state is reset per round.

Compression:

- FP32 baseline: lossless float32 payload.
- FP16: deterministic half-precision conversion, no stochastic rounding.
- INT8: one symmetric scale s = max(abs(delta))/127 (with positive minimum), q = clip(round(delta/s), -127, 127), reconstructed s*q. This is not the QSGD algorithm.
- Top-k: retain ceil(f*d) largest-magnitude entries, with uint32 indices and float32 values; no unbiased rescaling.
- Error feedback: corrected update u_i = delta_i + r_i; transmit Q(u_i), then set r_i = u_i - decode(Q(u_i)). Residual persists per client. This is an adaptation of error feedback to local deltas; no convergence theorem is claimed.
- Bandwidth-aware Top-k: choose maximum sparse k fitting the upload payload budget floor(B_i * 1e6 * T / 8), where B_i is Mbit/s and T seconds. If dense FP32 fits, send dense. If only the empty sparse header fits, send zero retained coordinates. This is a simple budget heuristic, not a claim of algorithmic novelty. It only controls uplink payload time, not full round latency.

## Experimental design

1. Confirm literature gap with a current structured review (search strategy, inclusion/exclusion, related adaptive and residual methods). Existing compression alone is not novel.
2. Pilot run on MNIST subset. Verify loss decreases, baseline accuracy is reasonable, packet lengths match expectations, and target accuracy is realistic. Select training hyperparameters using validation, not final test. Pilot results are not confirmatory evidence.
3. Freeze primary dataset, seed list, target threshold, acceptable accuracy degradation (e.g. propose 1 percentage point, justify before collecting main results), rounds, learning rate, and compression methods. Decide feasible replication count based on pilot variance and resource budget; five is a starting point, not a power calculation.
4. Use paired seed values across variants. Each seed controls initial weights, training/validation split, client partitions and per-round client minibatch order. The same seed gives comparable data and training randomness within a scenario. Inspect class histograms and client sizes: class-wise Dirichlet partitions change both label mix and sample counts; alpha is a concentration parameter, not a direct measurement of heterogeneity.
5. Compare IID with Dirichlet alpha 1.0, 0.5, 0.1. Uniform links versus fixed heterogeneous links (factors 0.1, 0.25, 0.5, 1, 2 repeated across clients). These are experimental assumptions, not measured real-world network distributions. Consider sensitivity analysis or randomized mapping of bandwidth to clients as a later extension.
6. Compare baseline, FP16, INT8, fixed Top-k at 25% and 10%, 10% Top-k with error feedback, adaptive with and without error feedback. The fixed sparsity comparisons need not have equal byte budgets; interpret accuracy vs bytes jointly. A budget-matched control and additional adaptive deadlines are useful follow-up experiments if the primary results motivate them.
7. Freeze main runs, retain raw results, compare within each matched scenario. Report unexpected and null findings. Do not choose a favourable seed or omit failed target attempts.

## Hypotheses (not conclusions)

H1: compression reduces uplink model payload compared with float32 FedAvg; total savings are limited by uncompressed downlink traffic. H2: data heterogeneity modifies the relationship between compression and convergence. H3: adaptive budget-based sparsity with error feedback may improve the communication/accuracy trade-off under heterogeneous links. The last two require empirical evidence. H1 byte reduction alone does not demonstrate learning effectiveness.

## Measurement

Binary header: 9 bytes (magic, encoding identifier, uint32 dimension). Dense float32: 9+4d; FP16: 9+2d; INT8: 9+4+d; sparse: 9+4+8k. Count actual serialized bytes of each model packet. Include one global model download per client per round; no implicit broadcast discount. Record both uplink and downlink. Exclude HTTP/TCP/TLS framing, HTTP sample-count metadata, connection setup, data downloads, and monitoring traffic. Do not call these measured wire/network bytes. If using sparse k near d/2 or larger, index overhead can eliminate savings.

The estimated communication-only time per client is up_bytes*8/(uplink_Mbps*1e6) + down_bytes*8/(downlink_Mbps*1e6) + RTT_ms/1000. The maximum over clients models parallel, independent links without shared bottlenecks. This excludes computation, queuing, retransmissions and scheduling. Real wall time is recorded separately and differs in local sequential and HTTP parallel modes. Never treat this estimate as measured network performance.

Validation split is taken before partitioning. Evaluate validation per round and held-out test once at the last fixed round. Report final test accuracy and loss; validation accuracy against total bytes and rounds; payload savings; target success count; bytes and rounds to first target attainment; and estimated network time. A run failing target attainment is censored at its final byte budget; current analysis reports conditional means only, not a survival model. The analysis exports per-run observations and matched-seed method-minus-baseline differences, descriptive SDs and unadjusted two-sided 95% t intervals. Intervals with fewer than two observations are blank; small samples and multiple comparisons warrant caution. To claim non-inferiority, use a justified pre-specified margin and inferential procedure; the software does not automatically establish it. Formal interaction tests and censoring-aware models can be added after protocol review. Do not report all exploratory intervals as confirmatory tests.

## Reproducibility and limitations

Use the same dependency versions, dataset cache, model and seed protocol across workers. CPU deterministic mode is enabled; CUDA reproducibility across platforms/versions is not guaranteed. The benchmark worker downloads the public dataset then trains on its assigned subset. This is not a true private data ownership setup. A genuine institution-specific dataset loader is beyond this prototype. The HTTP coordinator also loads benchmark data to construct validation/test sets and verify client sample counts. No secure aggregation, adversary model, dropout tolerance, online client discovery, or fault recovery.

## Foundational references

These are starting points, not a current exhaustive novelty review.

- McMahan et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS. https://proceedings.mlr.press/v54/mcmahan17a.html
- Alistarh et al. (2017). QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding. NeurIPS. https://arxiv.org/abs/1610.02132
- Karimireddy et al. (2019). Error Feedback Fixes SignSGD and other Gradient Compression Schemes. ICML. https://proceedings.mlr.press/v97/karimireddy19a.html

## Manuscript plan

Introduction and gap; related work; mathematical model and codec; experimental protocol; actual results (tables/plots); discussion including external validity, bandwidth model and non-IID assumptions; reproducibility and conclusion. Do not invent an abstract claiming improvements before results are collected. Preserve raw outputs, final configuration, code revision and hardware details for each reported result.
