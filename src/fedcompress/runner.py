from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import platform
import time
import numpy as np
import torch
from .data import datasets, partition_indices, partition_histogram
from .model import CNN, vector, load_vector, evaluate
from .worker import Worker, link
from .codec import encode, decode
from .transport import RemoteWorker


def setup(cfg):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return datasets(cfg)


def partitions(cfg, train_idx, labels):
    return partition_indices(train_idx, labels, cfg.clients, cfg.partition, cfg.alpha, cfg.seed, cfg.min_client_samples)


def weighted_delta(updates, counts):
    if not updates or len(updates) != len(counts) or min(counts) <= 0:
        raise ValueError("Invalid aggregation weights")
    return np.average(np.stack(updates).astype(np.float64), axis=0, weights=counts).astype(np.float32)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def run(cfg, out_root="results", urls=None):
    path = Path(out_root)/cfg.identity()
    if path.exists():
        raise FileExistsError(f"{path} exists. Use a new output root or explicitly remove incomplete runs.")
    if urls is not None and (len(urls) != cfg.clients or len(set(urls)) != cfg.clients):
        raise ValueError("Provide one distinct worker URL for each client, in client ID order")
    train, train_idx, labels, val, test = setup(cfg)
    parts = partitions(cfg, train_idx, labels)
    torch.manual_seed(cfg.seed)
    model = CNN().to(cfg.device)
    global_vector = vector(model)
    workers = [Worker(cfg, i, train, p) for i,p in enumerate(parts)] if urls is None else [RemoteWorker(u,i,cfg) for i,u in enumerate(urls)]
    path.mkdir(parents=True)
    write_json(path/"config.json", asdict(cfg))
    write_json(path/"environment.json", {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__), "numpy": np.__version__, "execution": "local" if urls is None else "http", "device": cfg.device})
    write_json(path/"partitions.json", {"sizes": list(map(len, parts)), "class_counts": partition_histogram(parts, labels)})
    initial = evaluate(model, val, cfg)
    cumulative_up = cumulative_down = 0
    cumulative_network = 0.
    hit = {"round": 0, "bytes": 0} if initial["accuracy"] >= cfg.target_accuracy else None
    rows = [{"round": 0, "val_accuracy": initial["accuracy"], "val_loss": initial["loss"], "train_loss": None,
             "upload_bytes": 0, "download_bytes": 0, "cumulative_bytes": 0, "cumulative_upload_bytes": 0,
             "round_wall_s": 0., "network_round_s_est": 0., "cumulative_network_s_est": 0., "update_ratio": None}]
    def append_round(row):
        with (path/"rounds.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if f.tell() == 0: writer.writeheader()
            writer.writerow(row)
    append_round(rows[0])
    with (path/"clients.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["round","client","samples","upload_bytes","download_bytes","uplink_mbps","downlink_mbps","network_s_est","train_loss","encoding_id","retained_fraction"])
        writer.writeheader()
        for t in range(1,cfg.rounds+1):
            start = time.perf_counter()
            packet = encode(global_vector)
            if urls is None:
                replies = [w.train(packet,t) for w in workers]
            else:
                with ThreadPoolExecutor(max_workers=cfg.clients) as pool:
                    replies = list(pool.map(lambda w: w.train(packet,t), workers))
            updates, counts, losses, durations = [], [], [], []
            up = 0; down = len(packet)*cfg.clients
            for i, (response,n,loss) in enumerate(replies):
                if n != len(parts[i]) or not np.isfinite(loss):
                    raise ValueError("Worker returned unexpected sample count or loss")
                updates.append(decode(response, global_vector.size)); counts.append(n); losses.append(loss)
                ul,dl,rtt = link(cfg,i)
                seconds = len(response)*8/(ul*1e6)+len(packet)*8/(dl*1e6)+rtt/1000
                durations.append(seconds); up += len(response)
                retained = (len(response)-13)/8/global_vector.size if response[4] == 3 else 1.
                writer.writerow(dict(round=t,client=i,samples=n,upload_bytes=len(response),download_bytes=len(packet),uplink_mbps=ul,downlink_mbps=dl,network_s_est=seconds,train_loss=loss,encoding_id=response[4],retained_fraction=retained))
            f.flush()
            global_vector = global_vector + weighted_delta(updates, counts)
            load_vector(model, global_vector, cfg.device)
            val_metrics = evaluate(model, val, cfg)
            cumulative_up += up; cumulative_down += down; cumulative_network += max(durations)
            row = {"round": t, "val_accuracy": val_metrics["accuracy"], "val_loss": val_metrics["loss"],
                   "train_loss": float(np.average(losses, weights=counts)), "upload_bytes": up, "download_bytes": down,
                   "cumulative_bytes": cumulative_up+cumulative_down, "cumulative_upload_bytes": cumulative_up,
                   "round_wall_s": time.perf_counter()-start, "network_round_s_est": max(durations),
                   "cumulative_network_s_est": cumulative_network, "update_ratio": len(packet)*cfg.clients/up}
            rows.append(row); append_round(row)
            if hit is None and val_metrics["accuracy"] >= cfg.target_accuracy:
                hit = {"round": t, "bytes": cumulative_up+cumulative_down}
            print(f"{cfg.identity()} round {t}/{cfg.rounds} val_acc={val_metrics['accuracy']:.4f} bytes={cumulative_up+cumulative_down:,}", flush=True)
    # Held-out test is evaluated once, at the fixed final round; no test-based tuning.
    test_metrics = evaluate(model, test, cfg)
    torch.save(model.state_dict(), path/"model.pt")
    summary = {"config_id": cfg.identity(), "variant": cfg.variant, "dataset": cfg.dataset,
               "partition": cfg.partition, "alpha": cfg.alpha if cfg.partition != "iid" else None,
               "network": cfg.network, "seed": cfg.seed, "execution": "local" if urls is None else "http",
               "target_accuracy": cfg.target_accuracy, "target_reached": hit is not None,
               "rounds_to_target": None if hit is None else hit["round"], "bytes_to_target": None if hit is None else hit["bytes"],
               "final_val_accuracy": rows[-1]["val_accuracy"], "final_test_accuracy": test_metrics["accuracy"],
               "final_test_loss": test_metrics["loss"], "total_bytes": cumulative_up+cumulative_down,
               "upload_bytes": cumulative_up, "download_bytes": cumulative_down,
               "network_seconds_est": cumulative_network, "wall_seconds": sum(r["round_wall_s"] for r in rows),
               "params": global_vector.size, "rounds": cfg.rounds}
    write_json(path/"summary.json", summary)
    return path
