"""Transformer for hourly sepsis prediction from sparse observation triplets.

Adapted from STraTS (Tipirneni and Reddy, "Self-supervised transformer for
sparse and irregularly sampled multivariate clinical time-series", ACM TKDD
2022; reference implementation: https://github.com/sindhura97/STraTS). This
is an independent PyTorch implementation of the STraTS design; no code is
copied from that repository.

Architecture, for one patient-hour (see src/models/dataset.py for inputs):
  1. Each observed triplet (variable, value, relative time) is embedded as
     variable embedding + CVE(value) + CVE(time / time_scale_hours), where
     CVE is Linear(1, sqrt(d)) -> tanh -> Linear(sqrt(d), d).
  2. A transformer encoder (post-norm, padding mask) contextualizes the
     triplets in the 48-hour window.
  3. Fusion attention pools the encoded triplets into one vector.
  4. A small feed-forward network embeds the 6 static features.
  5. The pooled and static vectors are concatenated and mapped to one logit.

Causality comes from the input itself: the window only contains triplets
with hour <= t, so the prediction for hour t cannot depend on later data.

Windows with no observations (for example hour 0 before any measurement)
cannot be pooled by attention, because every position is padding. For those
rows the pooled vector is replaced by a learned "empty window" vector, so
the prediction comes from the static features alone and is always finite.

Ablation options: num_layers sets the encoder depth, and
use_time_embedding=False drops the time embedding, so the model knows which
values fall in the 48-hour window but not when each was measured.
input_mode="grid" replaces the triplet tokens with one token per hour: that
hour's grid row (src/models/grid_dataset.py) through a linear projection,
plus the same time embedding; everything after the tokens is unchanged. With
the default settings the parameter names match earlier checkpoints.

Self-check (runs on random tensors, no data needed):
    python -m src.models.transformer
"""
import json
import math
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "transformer.json"

NUM_VARIABLES = 33
NUM_STATIC = 6


class ContinuousValueEmbedding(nn.Module):
    """STraTS continuous value embedding: Linear -> tanh -> Linear."""

    def __init__(self, d_model):
        super().__init__()
        hidden = int(math.sqrt(d_model))
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, d_model, bias=False),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(-1))


class FusionAttention(nn.Module):
    """Attention pooling over the sequence (STraTS fusion self-attention)."""

    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.Tanh(),
            nn.Linear(2 * d_model, 1, bias=False),
        )

    def forward(self, x, mask):
        scores = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return pooled, weights


class SepsisTransformer(nn.Module):
    def __init__(
        self,
        num_variables=NUM_VARIABLES,
        num_static=NUM_STATIC,
        d_model=64,
        num_layers=2,
        num_heads=4,
        ff_multiplier=2,
        dropout=0.2,
        time_scale_hours=48.0,
        use_time_embedding=True,
        input_mode="triplet",
        num_grid_features=None,
    ):
        super().__init__()
        if input_mode not in ("triplet", "grid"):
            raise ValueError(f"input_mode must be 'triplet' or 'grid', not {input_mode!r}")
        self.time_scale_hours = float(time_scale_hours)
        self.use_time_embedding = bool(use_time_embedding)
        self.input_mode = input_mode

        if input_mode == "triplet":
            self.variable_embedding = nn.Embedding(num_variables, d_model)
            self.value_embedding = ContinuousValueEmbedding(d_model)
        else:
            # Ablation: one token per hour, the hour's grid row projected to d.
            if not num_grid_features:
                raise ValueError("input_mode='grid' needs num_grid_features.")
            self.row_projection = nn.Linear(num_grid_features, d_model)
        # Ablation: without the time embedding the model sees which values
        # are in the 48-hour window but not when each was measured.
        self.time_embedding = (
            ContinuousValueEmbedding(d_model) if self.use_time_embedding else None
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_multiplier * d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.pool = FusionAttention(d_model)
        self.empty_window = nn.Parameter(torch.zeros(d_model))

        self.static_net = nn.Sequential(
            nn.Linear(num_static, 2 * d_model),
            nn.Tanh(),
            nn.Linear(2 * d_model, d_model),
            nn.Tanh(),
        )
        self.head = nn.Linear(2 * d_model, 1)

    @classmethod
    def from_config(cls, model_config):
        return cls(**model_config)

    def forward(self, var=None, val=None, time=None, mask=None, static=None, features=None):
        """Return one logit per row.

        Args:
            var      (B, L) long   variable index (triplet input)
            val      (B, L) float  normalized value (triplet input)
            time     (B, L) float  hours relative to the prediction hour (<= 0)
            mask     (B, L) bool   True for real tokens
            static   (B, 6) float
            features (B, L, F) float  hourly grid rows (grid input)
        """
        has_data = mask.any(dim=1)
        # Give empty rows one visible (dummy) position so attention stays
        # finite; their pooled output is replaced below.
        attend = mask.clone()
        attend[:, 0] |= ~has_data

        if self.input_mode == "triplet":
            tokens = self.variable_embedding(var) + self.value_embedding(val)
        else:
            tokens = self.row_projection(features)
        if self.time_embedding is not None:
            tokens = tokens + self.time_embedding(time / self.time_scale_hours)
        encoded = self.encoder(tokens, src_key_padding_mask=~attend)
        pooled, _ = self.pool(encoded, attend)
        pooled = torch.where(
            has_data.unsqueeze(-1), pooled, self.empty_window.expand_as(pooled)
        )
        fused = torch.cat([pooled, self.static_net(static)], dim=-1)
        return self.head(fused).squeeze(-1)


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _random_batch(batch_size=6, length=12, seed=0):
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.tensor([length, 7, 3, 1, 0, 0])[:batch_size]
    mask = torch.arange(length).unsqueeze(0) < lengths.unsqueeze(1)
    var = torch.randint(0, NUM_VARIABLES, (batch_size, length), generator=generator)
    val = torch.randn(batch_size, length, generator=generator)
    time = -torch.randint(0, 48, (batch_size, length), generator=generator).float()
    var, val, time = var * mask, val * mask, time * mask
    static = torch.randn(batch_size, NUM_STATIC, generator=generator)
    return {"var": var, "val": val, "time": time, "mask": mask, "static": static}


def main():
    torch.manual_seed(42)
    config = load_config()
    model = SepsisTransformer.from_config(config["model"])
    parameters = sum(p.numel() for p in model.parameters())
    print(f"parameters={parameters}")

    batch = _random_batch()
    keys = ["var", "val", "time", "mask", "static"]

    # Forward and backward stay finite, including the two empty rows.
    model.train()
    logits = model(*(batch[key] for key in keys))
    assert logits.shape == (6,), logits.shape
    assert torch.isfinite(logits).all(), logits
    logits.sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None or torch.isfinite(parameter.grad).all(), name
    print("forward/backward finite with empty windows: ok")

    # Padded positions do not affect the output.
    model.eval()
    with torch.no_grad():
        reference = model(*(batch[key] for key in keys))
        noisy = dict(batch)
        padding = ~batch["mask"]
        noisy["var"] = torch.where(padding, torch.randint_like(batch["var"], NUM_VARIABLES), batch["var"])
        noisy["val"] = torch.where(padding, torch.randn_like(batch["val"]) * 10, batch["val"])
        noisy["time"] = torch.where(padding, -torch.rand_like(batch["time"]) * 47, batch["time"])
        changed = model(*(noisy[key] for key in keys))
    max_diff = (reference - changed).abs().max().item()
    assert max_diff < 1e-5, max_diff
    print(f"padding invariance: ok (max diff {max_diff:.2e})")

    # Extra padding columns do not affect the output.
    with torch.no_grad():
        padded = {
            "var": torch.nn.functional.pad(batch["var"], (0, 5)),
            "val": torch.nn.functional.pad(batch["val"], (0, 5)),
            "time": torch.nn.functional.pad(batch["time"], (0, 5)),
            "mask": torch.nn.functional.pad(batch["mask"], (0, 5), value=False),
            "static": batch["static"],
        }
        longer = model(*(padded[key] for key in keys))
    max_diff = (reference - longer).abs().max().item()
    assert max_diff < 1e-5, max_diff
    print(f"batch padding length invariance: ok (max diff {max_diff:.2e})")

    # Ablation variants build, stay finite, and behave as intended.
    one_layer = SepsisTransformer.from_config(dict(config["model"], num_layers=1)).eval()
    assert len(one_layer.encoder.layers) == 1
    no_time = SepsisTransformer.from_config(
        dict(config["model"], use_time_embedding=False)
    ).eval()
    with torch.no_grad():
        for variant in (one_layer, no_time):
            assert torch.isfinite(variant(*(batch[key] for key in keys))).all()
        shifted = dict(batch, time=batch["time"] - 10.0 * batch["mask"])
        time_diff = (no_time(*(batch[key] for key in keys))
                     - no_time(*(shifted[key] for key in keys))).abs().max().item()
        full_diff = (reference - model(*(shifted[key] for key in keys))).abs().max().item()
    assert time_diff == 0.0, time_diff

    grid_model = SepsisTransformer.from_config(
        dict(config["model"], input_mode="grid", num_grid_features=99)
    ).eval()
    grid_mask = torch.arange(48).unsqueeze(0) < torch.tensor([48, 20, 1]).unsqueeze(1)
    grid_inputs = {
        "features": torch.randn(3, 48, 99) * grid_mask.unsqueeze(-1),
        "time": (torch.arange(48).float() - 47).expand(3, 48) * grid_mask,
        "mask": grid_mask,
        "static": torch.randn(3, NUM_STATIC),
    }
    with torch.no_grad():
        grid_out = grid_model(**grid_inputs)
        noisy = dict(grid_inputs, features=torch.where(
            grid_mask.unsqueeze(-1), grid_inputs["features"], torch.randn(3, 48, 99) * 10))
        grid_diff = (grid_out - grid_model(**noisy)).abs().max().item()
    assert torch.isfinite(grid_out).all() and grid_diff < 1e-5, grid_diff
    assert full_diff > 1e-6, full_diff
    print(f"ablation variants: ok (1 layer; without time embedding, changing times "
          f"moves the output by {time_diff:.1e}, versus {full_diff:.1e} with it; "
          f"grid input finite and padding-invariant, max diff {grid_diff:.1e})")
    print("all checks passed")


if __name__ == "__main__":
    main()