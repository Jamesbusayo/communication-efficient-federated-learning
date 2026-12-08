# Infrastructure handoff

## Responsibility split

The repository includes the Python research application, worker/server protocol, codecs, experiment runners and analysis. The infrastructure owner builds deployment, secure networking, CI/CD, monitoring and cost controls. No cloud resources are provisioned and no Dockerfile, Terraform, cloud credentials or deployment workflows are included.

## Architecture

```text
              Coordinator job (fedcompress run)
            /          |            \
     worker 0       worker 1       worker N-1
     local subset   local subset   local subset
            \          |            /
               binary model updates
                 results volume
```

Worker service: CPU or compatible GPU, Python package installed, public dataset cache mounted, unique client ID, identical JSON config per run. Coordinator: same code/version/config, validation/test data, writeable results volume, outbound connectivity to all worker endpoints. The coordinator initiates connections; workers do not need to contact each other.

| Interface | Contract |
|---|---|
| Worker start | `fedcompress worker --config /app/config.json --id 0 --host 0.0.0.0 --port 8000` |
| Readiness | `GET /health` returns client_id, config_id, last_round; for a new run last_round must be 0 |
| Training | `POST /train`, dense binary model body, `X-Round` header (1-based); binary compressed update response with `X-Samples` and `X-Train-Loss` |
| Coordinator | `fedcompress run --config /app/config.json --out /results --workers http://worker-0:8000 http://worker-1:8000 ...` (one endpoint per configured client, ID order) |
| Results | `/results/<config_id>/summary.json` written last on success; raw CSV files and checkpoint retained |

HTTP is a minimal experimental transport and is unauthenticated. Bind to a trusted private network only; enforce identity, access restriction and TLS through infrastructure if required. Do not use Internet-facing load balancers or expose the worker port publicly. The endpoints are not designed for hostile inputs. Do not automatically retry training POSTs or restart workers mid-run; a completed POST changes in-memory state, and retries/restarts can invalidate the experiment. If a worker fails, abandon the run and restart the entire group with a fresh output root. No distributed checkpoint/resume is implemented.

## Suggested build sequence

1. Local Docker image, non-root user, compatible pinned dependencies, persistent dataset cache and results volumes. Avoid embedding credentials or datasets in the image.
2. Docker Compose: one coordinator job and two worker services. Use the offline smoke config first. Readiness check before coordinator starts, then scale to a fresh ten-client research run. Do not configure training request retries.
3. GitHub Actions: unit tests, offline smoke suite, dependency/security scanning, build and push versioned image to your chosen registry. Save image digest and commit hash with run metadata.
4. AWS deployment: private ECS tasks on Fargate or EC2 for workers and coordinator, private service discovery or explicitly generated endpoint list, IAM least privilege, private security groups and encrypted result storage. Use Terraform for repeatable provisioning if desired. Choose CPU versus GPU based on pilot measurements. ECS task lifetimes and per-run orchestration must preserve worker state for each run. Use a job scheduler/orchestrator for matrices rather than launching the full grid simultaneously.
5. Persist results and checkpoints in an S3 bucket (upload via job wrapper or mounted volume; the research code itself writes local files). Track stdout logs, exit code, runtime, CPU/memory, networking and costs with CloudWatch or your preferred tooling. Configure budget alerts and teardown. Keep experiment result artifacts separate from confidential data and secrets.
6. Optional controlled network experiment: impose and verify link limits using a suitable environment (e.g., Linux traffic control on hosts with appropriate privileges); capture aggregate bytes and latency with monitoring. Configured simulated link profiles do not actually throttle sockets. Keep measured network and analytical model results distinct.

## Acceptance checklist

- [ ] Rebuild from clean checkout with documented environment and dependency lock.
- [ ] Run tests and synthetic smoke suite in CI.
- [ ] Two separate worker processes/containers pass readiness; local and remote baseline agree on selected numerical metrics within tolerance.
- [ ] Ten workers start with unique IDs and correct config; no training requests reach public endpoints.
- [ ] Coordinator completes one actual MNIST pilot and writes all outputs; artifacts survive job termination.
- [ ] Cloud run records code revision, image digest, dataset version/cache, resources and topology.
- [ ] Cost guardrails, private networking, monitoring and cleanup are demonstrated.

For a public portfolio, document actual infrastructure decisions, diagrams, test evidence and trade-offs. Do not claim production scale or real-world performance before benchmarking.
