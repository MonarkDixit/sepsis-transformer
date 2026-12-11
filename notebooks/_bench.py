"""Time training steps of the transformer on each available device."""
import time

import numpy as np
import torch
from torch import nn

from src.models.dataset import TripletWindowDataset, collate_batch
from src.models.transformer import SepsisTransformer, load_config
from src.models.train_transformer import INPUT_KEYS, choose_training_patients


def time_steps(device, batch, steps=5):
    torch.manual_seed(0)
    model = SepsisTransformer.from_config(load_config()["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    inputs = [batch[key].to(device) for key in INPUT_KEYS]
    targets = batch["y"].to(device)
    timings = []
    for _ in range(steps + 1):
        started = time.monotonic()
        loss = loss_fn(model(*inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss.item()
        timings.append(time.monotonic() - started)
    return timings[0], float(np.mean(timings[1:]))


def main():
    patients, _ = choose_training_patients(0.05)
    started = time.monotonic()
    dataset = TripletWindowDataset("A_train", patient_ids=patients)
    print(f"dataset load: {time.monotonic() - started:.1f}s, samples={len(dataset)}")

    lengths = dataset.window_lengths()
    order = np.argsort(lengths, kind="stable")
    short = order[len(order) // 2 - 128: len(order) // 2 + 128]
    long = order[-256:]
    started = time.monotonic()
    for _ in range(20):
        collate_batch([dataset[i] for i in short])
    print(f"collate: {(time.monotonic() - started) / 20 * 1000:.1f} ms per batch of 256")

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    for name, picks in [("median-length batch", short), ("max-length batch", long)]:
        batch = collate_batch([dataset[i] for i in picks])
        print(f"\n{name}: padded length={batch['mask'].shape[1]}")
        for device in devices:
            first, mean = time_steps(torch.device(device), batch)
            print(f"  {device}: first step {first:.2f}s, then {mean:.3f}s per step")


if __name__ == "__main__":
    main()