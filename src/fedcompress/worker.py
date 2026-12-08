import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from .model import CNN, vector, load_vector
from .codec import decode, compress_update


def link(cfg, client_id):
    # Fixed per-client bandwidth factors; independent of model, seed and method.
    factors = (0.1, 0.25, 0.5, 1.0, 2.0)
    factor = factors[client_id % len(factors)] if cfg.network == "heterogeneous" else 1.
    return cfg.upload_mbps*factor, cfg.download_mbps*factor, cfg.rtt_ms


class Worker:
    def __init__(self, cfg, client_id, dataset, indices):
        self.cfg, self.client_id = cfg, client_id
        self.dataset = Subset(dataset, indices)
        self.model = CNN().to(cfg.device)
        self.n_params = vector(self.model).size
        self.residual = np.zeros(self.n_params, dtype=np.float32)
        self.last_round = 0

    def train(self, packet, round_id):
        if round_id != self.last_round+1:
            raise ValueError("Worker requires consecutive rounds; restart all workers for a new run")
        cfg = self.cfg
        global_vector = decode(packet, self.n_params)
        load_vector(self.model, global_vector, cfg.device)
        # Matched training randomness across compression variants.
        seed = (cfg.seed*1000003 + round_id*1009 + self.client_id) % (2**63-1)
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(self.dataset, batch_size=cfg.batch_size, shuffle=True, generator=generator)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=cfg.lr)
        criterion = nn.CrossEntropyLoss()
        self.model.train()
        total_loss, examples = 0., 0
        for _ in range(cfg.local_epochs):
            for x, y in loader:
                x, y = x.to(cfg.device), y.to(cfg.device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model(x), y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()*y.numel()
                examples += y.numel()
        delta = vector(self.model)-global_vector
        uplink, _, _ = link(cfg, self.client_id)
        budget = int(uplink*1e6/8*cfg.upload_budget_s)
        response, next_residual = compress_update(delta, self.residual, cfg.method, cfg.keep_fraction,
                                                   budget, cfg.error_feedback)
        self.residual = next_residual
        self.last_round = round_id
        return response, len(self.dataset), total_loss/examples
