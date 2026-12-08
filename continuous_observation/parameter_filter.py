"""Joint state/parameter EKF for the known spring-damper model family.

The fifth state is kappa = 1 / mass. This is an adaptive physics-informed
reference, not a new algorithm or an information-matched model-free baseline.
All prior/noise values below are fixed before evaluation; no data-dependent
initialization or hyperparameter search is performed.
"""

import numpy as np


KAPPA_BOUNDS = (0.001, 0.05)


def transition(state):
    """Advance [x, y, vx, vy, kappa] once, using the previous positions."""
    state = np.asarray(state, dtype=np.float64)
    predicted = state.copy()
    predicted[..., :2] = state[..., :2] + state[..., 2:4]
    predicted[..., 2:4] = 0.99 * state[..., 2:4] - state[..., 4:5] * state[..., :2]
    return predicted


def transition_jacobian(state):
    """Jacobian of ``transition`` at the previous posterior mean."""
    state = np.asarray(state, dtype=np.float64)
    jacobian = np.zeros((*state.shape[:-1], 5, 5), dtype=np.float64)
    jacobian[..., 0, 0] = jacobian[..., 1, 1] = 1.0
    jacobian[..., 0, 2] = jacobian[..., 1, 3] = 1.0
    jacobian[..., 2, 0] = jacobian[..., 3, 1] = -state[..., 4]
    jacobian[..., 2, 2] = jacobian[..., 3, 3] = 0.99
    jacobian[..., 2, 4] = -state[..., 0]
    jacobian[..., 3, 4] = -state[..., 1]
    jacobian[..., 4, 4] = 1.0
    return jacobian


def parameter_filter(case, parameter_variance=9e-6, parameter_process=1e-8,
                     *, return_details=False):
    """Estimate each current physical state using only observations and masks.

    Args:
        case: Mapping with ``observations`` [N, T, 2] in physical units and
            ``valid`` [N, T]. No other keys, labels, or true parameters are read.
            Invalid observations may contain arbitrary values, including NaN.
        parameter_variance: Initial variance of kappa; default fixed at 9e-6.
        parameter_process: Per-step process variance of kappa; fixed at 1e-8.
        return_details: Also return a dictionary containing kappa [N, T], clip
            counts, and the final covariance [N, 5, 5].

    Returns:
        predictions [N, T, 4] in physical units, or (predictions, details).

    Every sequence starts at mean [0, 0, 0, 0, .01] and diagonal covariance
    [.25, .25, .0025, .0025, parameter_variance]. The world advances before the
    first measurement, matching this study's data generator and nominal KF.
    Missing frames receive a prediction only. Covariance updates use Joseph
    form. Kappa is clipped to broad physical bounds after a measurement update;
    this mean projection is a safeguard, not a truncated-Gaussian posterior.
    """
    parameter_variance = float(parameter_variance)
    parameter_process = float(parameter_process)
    if not np.isfinite(parameter_variance) or parameter_variance < 0:
        raise ValueError("parameter_variance must be finite and nonnegative.")
    if not np.isfinite(parameter_process) or parameter_process < 0:
        raise ValueError("parameter_process must be finite and nonnegative.")

    observations = np.asarray(case["observations"], dtype=np.float64)
    valid = np.asarray(case["valid"], dtype=bool)
    if observations.ndim != 3 or observations.shape[-1] != 2:
        raise ValueError("observations must have shape [N, T, 2].")
    n, steps = observations.shape[:2]
    if valid.shape != (n, steps):
        raise ValueError("valid must have shape [N, T].")
    if n == 0 or steps == 0:
        raise ValueError("N and T must both be positive.")
    if not np.isfinite(observations[valid]).all():
        raise ValueError("Valid observations must be finite.")

    mean = np.zeros((n, 5), dtype=np.float64)
    mean[:, 4] = 0.01
    covariance = np.broadcast_to(
        np.diag([0.25, 0.25, 0.0025, 0.0025, parameter_variance]),
        (n, 5, 5),
    ).copy()
    process = np.diag([1e-4, 1e-4, 1e-4, 1e-4, parameter_process])
    observation_noise = 0.01 * np.eye(2)
    observation_matrix = np.eye(5)[:2]
    identity = np.eye(5)
    estimates = np.empty((n, steps, 4), dtype=np.float64)
    kappas = np.empty((n, steps), dtype=np.float64) if return_details else None
    clips_per_sequence = np.zeros(n, dtype=np.int64)
    lower_clips = upper_clips = 0

    for step in range(steps):
        # Evaluate the linearization before advancing the posterior mean.
        jacobian = transition_jacobian(mean)
        mean = transition(mean)
        covariance = jacobian @ covariance @ jacobian.swapaxes(-1, -2) + process
        covariance = 0.5 * (covariance + covariance.swapaxes(-1, -2))

        observed = valid[:, step]
        if observed.any():
            prior_covariance = covariance[observed]
            residual_covariance = prior_covariance[:, :2, :2] + observation_noise
            # Solve for P H^T S^-1 instead of explicitly inverting S.
            gain = np.linalg.solve(
                residual_covariance.swapaxes(-1, -2),
                prior_covariance[:, :, :2].swapaxes(-1, -2),
            ).swapaxes(-1, -2)
            innovation = observations[observed, step] - mean[observed, :2]
            mean[observed] += np.einsum("bij,bj->bi", gain, innovation)
            correction = identity - gain @ observation_matrix
            posterior_covariance = (
                correction @ prior_covariance @ correction.swapaxes(-1, -2)
                + gain @ observation_noise @ gain.swapaxes(-1, -2)
            )
            covariance[observed] = 0.5 * (
                posterior_covariance + posterior_covariance.swapaxes(-1, -2)
            )

            below = mean[observed, 4] < KAPPA_BOUNDS[0]
            above = mean[observed, 4] > KAPPA_BOUNDS[1]
            clips_per_sequence[observed] += below | above
            lower_clips += int(below.sum())
            upper_clips += int(above.sum())
            mean[observed, 4] = np.clip(mean[observed, 4], *KAPPA_BOUNDS)

        estimates[:, step] = mean[:, :4]
        if return_details:
            kappas[:, step] = mean[:, 4]

    if not return_details:
        return estimates
    return estimates, {
        "kappa": kappas,
        "clip_count": int(clips_per_sequence.sum()),
        "clip_count_per_sequence": clips_per_sequence,
        "lower_clip_count": lower_clips,
        "upper_clip_count": upper_clips,
        "kappa_bounds": KAPPA_BOUNDS,
        "final_covariance": covariance,
        "parameter_variance": parameter_variance,
        "parameter_process": parameter_process,
        "persistent_state_scalars": 30,  # Five means plus the stored 5x5 covariance.
    }
