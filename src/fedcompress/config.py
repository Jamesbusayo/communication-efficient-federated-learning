from dataclasses import dataclass, asdict
import json
import hashlib
from pathlib import Path

METHODS = ("none", "fp16", "int8", "topk", "adaptive")

@dataclass(frozen=True)
class Config:
    dataset: str = "mnist"
    data_dir: str = "data"
    seed: int = 42
    clients: int = 10
    rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.05
    partition: str = "iid"
    alpha: float = 0.5
    min_client_samples: int = 16
    validation_fraction: float = 0.1
    train_limit: int = 0
    test_limit: int = 0
    method: str = "none"
    keep_fraction: float = 0.1
    error_feedback: bool = False
    network: str = "uniform"
    upload_mbps: float = 5.0
    download_mbps: float = 20.0
    rtt_ms: float = 30.0
    upload_budget_s: float = 0.05
    target_accuracy: float = 0.90
    threads: int = 1
    device: str = "cpu"

    def __post_init__(self):
        if self.dataset not in ("mnist", "fashion_mnist", "synthetic") or self.partition not in ("iid", "dirichlet") or self.method not in METHODS or self.network not in ("uniform", "heterogeneous"):
            raise ValueError("Unknown dataset, partition, compression method or network")
        if min(self.clients, self.rounds, self.local_epochs, self.batch_size, self.min_client_samples, self.threads) < 1 or self.clients < 2:
            raise ValueError("Positive sizes and at least two clients required")
        if not (0 < self.validation_fraction < 1 and 0 < self.keep_fraction <= 1 and 0 < self.target_accuracy <= 1):
            raise ValueError("Invalid fraction or target")
        if min(self.alpha, self.lr, self.upload_mbps, self.download_mbps, self.upload_budget_s) <= 0 or self.rtt_ms < 0 or min(self.train_limit, self.test_limit, self.seed) < 0:
            raise ValueError("Invalid numeric configuration")
        if self.method == "none" and self.error_feedback:
            raise ValueError("Error feedback requires a compressed method")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")

    def identity(self):
        # Data path is not an experimental factor. All other settings are hashed.
        d = asdict(self); d.pop("data_dir")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    @property
    def variant(self):
        name = f"topk_{self.keep_fraction:g}" if self.method == "topk" else self.method
        return name + ("_ef" if self.error_feedback else "")


def load_config(path):
    return Config(**json.loads(Path(path).read_text()))
