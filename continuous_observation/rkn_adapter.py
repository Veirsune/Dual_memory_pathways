"""Causal sensor-regression adapter around the authors' unmodified RKNLayer.

This is an adaptation for the interrupted-observation study, not a reproduction
of the ICML 2019 image experiment. Upstream snapshot: ALRhub/rkn_share commit
7cb29e1c57307a87729fd5e20ca60a22f5798da5 (MIT; see rkn_share/LICENSE).

Default input: [sign-split position features (4), valid, elapsed]. The encoder
receives only the four sensor features. Elapsed is intentionally unused because
the upstream dynamics advance once per fixed-grid observation slot, including
missing slots. Outputs are four standardized position/velocity coordinates.
"""

from pathlib import Path
import math
import sys

import torch
from torch import nn


# The author repository uses absolute imports between its top-level packages.
# Keep the snapshot untouched and make it importable next to this adapter.
_UPSTREAM_ROOT = Path(__file__).resolve().parent / "rkn_share"
if str(_UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM_ROOT))

from rkn.Encoder import Encoder  # noqa: E402
from rkn.RKNLayer import RKNLayer  # noqa: E402
from rkn_cell.RKNCell import RKNCell, var_activation  # noqa: E402


class _SensorEncoder(Encoder):
    def __init__(self, latent_obs_dim: int):
        super().__init__(latent_obs_dim, output_normalization="pre")

    def _build_hidden_layers(self):
        return nn.ModuleList([nn.Linear(4, 30), nn.ReLU()]), 30


class RKNAdapter(nn.Module):
    """Resetting sequence regressor with explicit missing-observation updates.

    ``forward`` accepts float32 [batch, time, 6] and returns
    [batch, time, output_size]. Each call starts from a shared learned initial
    covariance and zero initial mean; no state survives between calls or leaks
    between batch entries. A recurrent state has 5 * latent_obs_dim scalars:
    two mean vectors and three covariance vectors.
    """

    def __init__(self, input_size=6, output_size=4, latent_obs_dim=15):
        super().__init__()
        if input_size != 6:
            raise ValueError("Expected four sign-split sensor features, valid, and elapsed (input_size=6).")
        if output_size < 1 or latent_obs_dim < 1:
            raise ValueError("output_size and latent_obs_dim must be positive.")

        self.input_size = input_size
        self.output_size = output_size
        self.latent_obs_dim = latent_obs_dim
        self.state_size = 5 * latent_obs_dim

        config = RKNCell.get_default_config()
        config.num_basis = 15
        config.bandwidth = min(3, latent_obs_dim - 1)
        config.trans_net_hidden_units = []
        config.trans_covar = 0.1
        config.never_invalid = False
        config.finalize_modifying()

        self.encoder = _SensorEncoder(latent_obs_dim)
        self.rkn_layer = RKNLayer(latent_obs_dim, config)
        self.decoder = nn.Sequential(
            nn.Linear(2 * latent_obs_dim, 30),
            nn.Tanh(),
            nn.Linear(30, output_size),
        )

        # Match the author's full-model initialization: diagonal variance 10,
        # zero position/memory cross-covariance, and learned diagonal priors.
        initial_log_variance = math.log(math.expm1(10.0))
        self.initial_upper_log_variance = nn.Parameter(
            torch.full((1, latent_obs_dim), initial_log_variance)
        )
        self.initial_lower_log_variance = nn.Parameter(
            torch.full((1, latent_obs_dim), initial_log_variance)
        )

    @property
    def state_components(self):
        """Persistent recurrent scalars per sequence, excluding parameters."""
        lod = self.latent_obs_dim
        return {
            "mean": 2 * lod,
            "covariance_upper": lod,
            "covariance_lower": lod,
            "covariance_cross": lod,
        }

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.input_size:
            raise ValueError("Expected x with shape [batch, time, 6].")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("Batch and sequence length must be nonzero.")

        valid = x[..., -2] > 0.5
        sensor_features = torch.where(
            valid[..., None], x[..., :4], torch.zeros_like(x[..., :4])
        )
        latent_obs, latent_var = self.encoder(sensor_features)

        batch_size = x.shape[0]
        lod = self.latent_obs_dim
        initial_mean = x.new_zeros(batch_size, 2 * lod)
        initial_covariance = [
            var_activation(self.initial_upper_log_variance).expand(batch_size, -1),
            var_activation(self.initial_lower_log_variance).expand(batch_size, -1),
            x.new_zeros(batch_size, lod),
        ]
        posterior_mean, _posterior_covariance = self.rkn_layer(
            latent_obs,
            latent_var,
            initial_mean,
            initial_covariance,
            obs_valid=valid,
        )
        return self.decoder(posterior_mean)
