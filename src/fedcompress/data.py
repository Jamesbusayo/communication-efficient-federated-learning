import numpy as np
import torch
from torch.utils.data import TensorDataset, Subset


def synthetic(n, seed):
    """Offline sanity-check data; not a research benchmark."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.randn(n, 1, 28, 28, generator=g)*0.15
    for i, label in enumerate(y.tolist()):
        r, c = 3+5*(label//5), 2+5*(label%5)
        x[i, 0, r:r+5, c:c+5] += 1.5
    return TensorDataset(x, y)


def datasets(cfg):
    if cfg.dataset == "synthetic":
        train, test = synthetic(1000, 100), synthetic(300, 101)
        labels = train.tensors[1].numpy()
    else:
        from torchvision import datasets as tv, transforms
        cls = tv.MNIST if cfg.dataset == "mnist" else tv.FashionMNIST
        transform = transforms.ToTensor()
        train = cls(cfg.data_dir, train=True, download=True, transform=transform)
        test = cls(cfg.data_dir, train=False, download=True, transform=transform)
        labels = np.asarray(train.targets)
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(train))
    if cfg.train_limit:
        order = order[:cfg.train_limit]
    n_val = max(1, round(len(order)*cfg.validation_fraction))
    val_idx, train_idx = order[:n_val], order[n_val:]
    if not len(train_idx):
        raise ValueError("Not enough training data after validation split")
    test_idx = rng.permutation(len(test))[:cfg.test_limit or len(test)]
    return train, train_idx, labels, Subset(train, val_idx.tolist()), Subset(test, test_idx.tolist())


def partition_indices(indices, labels, clients, mode, alpha, seed, minimum=1):
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=int)
    if clients*minimum > len(indices):
        raise ValueError("Insufficient samples for requested minimum client size")
    if mode == "iid":
        return [a.tolist() for a in np.array_split(rng.permutation(indices), clients)]
    if mode != "dirichlet" or alpha <= 0:
        raise ValueError("Invalid partition mode")
    for _ in range(1000):
        parts = [[] for _ in range(clients)]
        for label in np.unique(labels[indices]):
            pool = rng.permutation(indices[labels[indices] == label])
            counts = rng.multinomial(len(pool), rng.dirichlet(np.full(clients, alpha)))
            for k, chunk in enumerate(np.split(pool, np.cumsum(counts)[:-1])):
                parts[k].extend(chunk.tolist())
        if min(map(len, parts)) >= minimum:
            return [rng.permutation(p).tolist() for p in parts]
    raise ValueError("Could not satisfy minimum client size; increase samples or alpha")


def partition_histogram(parts, labels):
    return [[int(x) for x in np.bincount(labels[p], minlength=10)] for p in parts]
