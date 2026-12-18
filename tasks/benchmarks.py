"""Standard reservoir-computing benchmark tasks.

NARMA-10, Mackey-Glass, Lorenz, nonlinear channel equalization, sine,
multi-oscillator, and a MAPK signal-decoding task. Each generator returns a
TaskData with a train/test split; `compute_metrics` scores predictions.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class TaskData:
    """Container for a benchmark task."""
    name: str
    train_input: np.ndarray
    train_target: np.ndarray
    test_input: np.ndarray
    test_target: np.ndarray
    description: str = ""


def generate_narma10(n_samples: int = 5000,
                     train_ratio: float = 0.7,
                     seed: int = 42) -> TaskData:
    """
    NARMA-10 (Nonlinear Auto-Regressive Moving Average, order 10).

    y(t+1) = 0.3*y(t) + 0.05*y(t)*Σ_{i=0}^{9} y(t-i)
             + 1.5*u(t-9)*u(t) + 0.1

    The standard benchmark for nonlinear transformation combined with
    10-step memory.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, n_samples)
    y = np.zeros(n_samples)

    for t in range(10, n_samples):
        y_sum = np.sum(y[t-10:t])
        y[t] = (0.3 * y[t-1]
                + 0.05 * y[t-1] * y_sum
                + 1.5 * u[t-9] * u[t]
                + 0.1)
        # Clip to prevent divergence
        y[t] = np.clip(y[t], -10, 10)

    u = u.reshape(-1, 1)
    y = y.reshape(-1, 1)

    split = int(n_samples * train_ratio)

    return TaskData(
        name="NARMA-10",
        train_input=u[:split],
        train_target=y[:split],
        test_input=u[split:],
        test_target=y[split:],
        description="Nonlinear Auto-Regressive Moving Average (order 10). "
                    "Tests nonlinear transformation + 10-step memory.",
    )


def generate_mackey_glass(n_samples: int = 5000,
                          tau: int = 17,
                          delta_t: float = 1.0,
                          prediction_horizon: int = 1,
                          train_ratio: float = 0.7,
                          seed: int = 42) -> TaskData:
    """
    Mackey-Glass chaotic time series.

    dx/dt = β * x(t-τ) / (1 + x(t-τ)^n) - γ * x(t)

    With standard parameters: β=0.2, γ=0.1, n=10, τ=17.
    Chaotic for τ > 16.8.
    """
    rng = np.random.default_rng(seed)

    beta = 0.2
    gamma = 0.1
    n_exp = 10
    total = n_samples + tau + 500  # extra for transient

    x = np.zeros(total)
    x[:tau + 1] = 1.2 + rng.uniform(-0.1, 0.1, tau + 1)

    # Euler integration
    for t in range(tau, total - 1):
        x_tau = x[t - tau]
        dx = beta * x_tau / (1 + x_tau ** n_exp) - gamma * x[t]
        x[t + 1] = x[t] + delta_t * dx

    # Remove transient
    x = x[500:]
    x = x[:n_samples + prediction_horizon]

    inputs = x[:-prediction_horizon].reshape(-1, 1)
    targets = x[prediction_horizon:].reshape(-1, 1)

    mean_x, std_x = inputs.mean(), inputs.std()
    inputs = (inputs - mean_x) / std_x
    targets = (targets - mean_x) / std_x

    split = int(len(inputs) * train_ratio)

    return TaskData(
        name=f"Mackey-Glass (τ={tau}, h={prediction_horizon})",
        train_input=inputs[:split],
        train_target=targets[:split],
        test_input=inputs[split:],
        test_target=targets[split:],
        description=f"Chaotic Mackey-Glass time series prediction. "
                    f"τ={tau} (chaotic regime), predicting {prediction_horizon} step(s) ahead.",
    )


def generate_lorenz(n_samples: int = 5000,
                    prediction_horizon: int = 1,
                    train_ratio: float = 0.7,
                    dt: float = 0.01,
                    seed: int = 42) -> TaskData:
    """
    Lorenz attractor time series prediction.
    dx/dt = σ(y - x)
    dy/dt = x(ρ - z) - y
    dz/dt = xy - βz

    Standard chaotic parameters: σ=10, ρ=28, β=8/3.
    """
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    total = n_samples + 2000 + prediction_horizon  # extra for transient

    rng = np.random.default_rng(seed)
    state = np.array([1.0, 1.0, 1.0]) + rng.uniform(-0.01, 0.01, 3)

    trajectory = np.zeros((total, 3))
    trajectory[0] = state

    for t in range(1, total):
        x, y, z = trajectory[t - 1]
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        trajectory[t] = trajectory[t - 1] + dt * np.array([dx, dy, dz])

    # Remove transient
    trajectory = trajectory[2000:]
    trajectory = trajectory[:n_samples + prediction_horizon]

    mean = trajectory.mean(axis=0)
    std = trajectory.std(axis=0)
    trajectory = (trajectory - mean) / std

    # Use x,y as input, predict x,y at t+h
    inputs = trajectory[:-prediction_horizon, :2]
    targets = trajectory[prediction_horizon:, :2]

    split = int(len(inputs) * train_ratio)

    return TaskData(
        name=f"Lorenz (h={prediction_horizon})",
        train_input=inputs[:split],
        train_target=targets[:split],
        test_input=inputs[split:],
        test_target=targets[split:],
        description=f"Lorenz attractor prediction ({prediction_horizon}-step). "
                    f"2D input (x,y) → 2D output (x,y at t+h).",
    )


def generate_channel_equalization(n_samples: int = 5000,
                                  train_ratio: float = 0.7,
                                  seed: int = 42) -> TaskData:
    """
    Nonlinear channel equalization benchmark.
    A digital signal passes through a nonlinear channel with memory;
    the reservoir must recover the original signal.

    Channel model (Jaeger, 2001):
      q(t) = 0.08*d(t)^2 + 0.12*d(t)*d(t-1) + d(t)
             + 0.18*d(t-1)*d(t-2) - 0.1*d(t-1)^3 + 0.05*d(t-2)^2
             + 0.08*d(t)*d(t-2)

    where d(t) is passed through a linear FIR filter first.
    """
    rng = np.random.default_rng(seed)

    # Original digital signal (BPSK: {-1, +1})
    symbols = rng.choice([-1.0, 1.0], size=n_samples + 10)

    # Linear channel (FIR filter)
    h = np.array([0.0, 0.4, -0.2, 0.1, 0.05])
    d = np.convolve(symbols, h, mode='full')[:n_samples + 10]

    # Nonlinear distortion
    q = np.zeros(n_samples + 10)
    for t in range(2, n_samples + 10):
        q[t] = (0.08 * d[t]**2
                + 0.12 * d[t] * d[t-1]
                + d[t]
                + 0.18 * d[t-1] * d[t-2]
                - 0.1 * d[t-1]**3
                + 0.05 * d[t-2]**2
                + 0.08 * d[t] * d[t-2])

    noise = rng.standard_normal(n_samples + 10) * 0.05
    q = q + noise

    q = q[10:].reshape(-1, 1)
    # shift the symbols back by 2 so the target is the symbol the channel
    # memory actually encodes at time t
    symbols = symbols[10 - 2:n_samples + 10 - 2].reshape(-1, 1)

    split = int(n_samples * train_ratio)

    return TaskData(
        name="Channel Equalization",
        train_input=q[:split],
        train_target=symbols[:split],
        test_input=q[split:],
        test_target=symbols[split:],
        description="Nonlinear channel equalization. Recover digital symbols "
                    "from nonlinearly distorted + noisy received signal.",
    )


def generate_sine_prediction(n_samples: int = 3000,
                              frequency: float = 0.05,
                              train_ratio: float = 0.7,
                              seed: int = 42) -> TaskData:
    """
    Sine wave prediction. Input sin(2π*f*t), target sin(2π*f*(t+1)).
    Sanity check: any working reservoir should solve it.
    """
    t = np.arange(n_samples + 1)
    signal = np.sin(2 * np.pi * frequency * t)

    inputs = signal[:-1].reshape(-1, 1)
    targets = signal[1:].reshape(-1, 1)

    split = int(n_samples * train_ratio)

    return TaskData(
        name="Sine Prediction",
        train_input=inputs[:split],
        train_target=targets[:split],
        test_input=inputs[split:],
        test_target=targets[split:],
        description="Simple 1-step sine wave prediction (sanity check).",
    )


def generate_multi_oscillator(n_samples: int = 5000,
                               n_freqs: int = 3,
                               train_ratio: float = 0.7,
                               seed: int = 42) -> TaskData:
    """
    Superimposed oscillators with incommensurate frequencies.
    Tests whether the reservoir can decompose and track multiple timescales.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples + 1).astype(float)

    freqs = [0.02, 0.05, 0.13][:n_freqs]
    phases = rng.uniform(0, 2 * np.pi, n_freqs)

    signal = sum(np.sin(2 * np.pi * f * t + p)
                 for f, p in zip(freqs, phases))
    signal /= n_freqs

    inputs = signal[:-1].reshape(-1, 1)
    targets = signal[1:].reshape(-1, 1)

    split = int(n_samples * train_ratio)

    return TaskData(
        name=f"Multi-Oscillator ({n_freqs} freqs)",
        train_input=inputs[:split],
        train_target=targets[:split],
        test_input=inputs[split:],
        test_target=targets[split:],
        description=f"Prediction of {n_freqs} superimposed sine waves "
                    f"with incommensurate frequencies.",
    )


def generate_mapk_signaling(n_samples: int = 5000,
                            train_ratio: float = 0.7,
                            dt: float = 0.2,
                            substeps: int = 10,
                            rate_acceleration: float = 10.0,
                            seed: int = 42) -> TaskData:
    """
    Signal-decoding task built on the Kholodenko (2000) MAPK cascade ODE
    model (BIOMD0000000010, FEBS Letters 414:81-90).

    Input  : stationary OU-driven receptor activation stimulus modulating
             V1 (the rate at which MKKK is phosphorylated).
    Target : MAPK-PP (doubly phosphorylated MAP kinase) concentration, the
             downstream effector output of the 3-level cascade.

    Decoding the upstream stimulus into the downstream effector requires
    short-term memory (cascade transit delay), nonlinearity (Michaelis-
    Menten kinetics plus Hill feedback), and adaptation (negative feedback
    from MAPK-PP onto MKKK) — the three properties the abstract benchmarks
    probe separately.

    Topology, conservation laws, and Hill feedback are as published. All
    kinetic rates are uniformly scaled by `rate_acceleration` (default 10×)
    to compress the simulation timescale onto the 1-sample-per-second RC
    benchmark rate; this preserves steady-state behaviour and changes only
    the response timescale.
    """
    rng = np.random.default_rng(seed)

    MKKK_tot, MKK_tot, MAPK_tot = 100.0, 300.0, 300.0
    A = rate_acceleration
    V_base = 2.5
    V2 = 0.25 * A
    V5, V7 = 0.5 * A, 0.5 * A
    k3 = k4 = k5 = k6 = 0.025 * A
    K1 = K2 = 10.0
    K3 = K4 = K5 = K6 = K7 = K8 = 15.0
    Ki, n_hill = 9.0, 1.0

    transient = 200
    total = n_samples + transient

    a = np.exp(-1.0 / 3.0)
    u_iid = rng.uniform(-1.0, 1.0, total)
    drive = np.zeros(total)
    for t in range(1, total):
        drive[t] = a * drive[t-1] + (1.0 - a) * u_iid[t] * 4.0
    stimulus = 0.6 + 0.4 * np.tanh(drive)

    MKKK_P = MKK_P = MKK_PP = MAPK_P = MAPK_PP = 0.0
    mapk_pp_trace = np.zeros(total)

    for t in range(total):
        V1 = V_base * stimulus[t]
        for _ in range(substeps):
            MKKK = MKKK_tot - MKKK_P
            MKK  = MKK_tot  - MKK_P - MKK_PP
            MAPK = MAPK_tot - MAPK_P - MAPK_PP
            feedback = 1.0 + (MAPK_PP / Ki) ** n_hill

            dMKKK_P = V1 * MKKK / (feedback * (K1 + MKKK)) \
                      - V2 * MKKK_P / (K2 + MKKK_P)
            dMKK_P  = (k3 * MKKK_P * MKK / (K3 + MKK)
                       + V5 * MKK_PP / (K5 + MKK_PP)
                       - V5 * MKK_P / (K5 + MKK_P)
                       - k4 * MKKK_P * MKK_P / (K4 + MKK_P))
            dMKK_PP = k4 * MKKK_P * MKK_P / (K4 + MKK_P) \
                      - V5 * MKK_PP / (K5 + MKK_PP)
            dMAPK_P = (k5 * MKK_PP * MAPK / (K6 + MAPK)
                       + V7 * MAPK_PP / (K8 + MAPK_PP)
                       - V7 * MAPK_P / (K8 + MAPK_P)
                       - k6 * MKK_PP * MAPK_P / (K7 + MAPK_P))
            dMAPK_PP = k6 * MKK_PP * MAPK_P / (K7 + MAPK_P) \
                       - V7 * MAPK_PP / (K8 + MAPK_PP)

            MKKK_P = np.clip(MKKK_P + dt * dMKKK_P, 0.0, MKKK_tot)
            MKK_P  = np.clip(MKK_P  + dt * dMKK_P,  0.0, MKK_tot)
            MKK_PP = np.clip(MKK_PP + dt * dMKK_PP, 0.0, MKK_tot - MKK_P)
            MAPK_P = np.clip(MAPK_P + dt * dMAPK_P, 0.0, MAPK_tot)
            MAPK_PP= np.clip(MAPK_PP+ dt * dMAPK_PP,0.0, MAPK_tot - MAPK_P)

        mapk_pp_trace[t] = MAPK_PP

    inputs = stimulus[transient:].reshape(-1, 1).copy()
    targets = mapk_pp_trace[transient:].reshape(-1, 1).copy()

    split = int(n_samples * train_ratio)
    mu_in, sd_in = inputs[:split].mean(), inputs[:split].std()
    mu_y,  sd_y  = targets[:split].mean(), targets[:split].std()
    inputs  = (inputs  - mu_in) / (sd_in + 1e-10)
    targets = (targets - mu_y ) / (sd_y  + 1e-10)

    return TaskData(
        name="MAPK Signaling (Kholodenko)",
        train_input=inputs[:split],
        train_target=targets[:split],
        test_input=inputs[split:],
        test_target=targets[split:],
        description="Biological signal-decoding task: predict MAPK-PP "
                    "(doubly phosphorylated MAP kinase) concentration from "
                    "a stationary multi-frequency receptor stimulus, with "
                    "ground truth generated by the Kholodenko (2000) MAPK "
                    "cascade ODE system (BIOMD0000000010). Tests temporal "
                    "signal integration in a canonical biological signaling "
                    "motif: nonlinearity (Michaelis-Menten + Hill feedback), "
                    "short-term memory (cascade transit delay), and "
                    "adaptation (negative feedback from MAPK-PP).",
    )


def get_all_tasks(n_samples: int = 5000, seed: int = 42) -> dict:
    """Return all benchmark tasks."""
    return {
        "narma10": generate_narma10(n_samples=n_samples, seed=seed),
        "mackey_glass": generate_mackey_glass(n_samples=n_samples, seed=seed),
        "lorenz": generate_lorenz(n_samples=n_samples, seed=seed),
        "channel_eq": generate_channel_equalization(n_samples=n_samples, seed=seed),
        "sine": generate_sine_prediction(n_samples=min(n_samples, 3000), seed=seed),
        "multi_osc": generate_multi_oscillator(n_samples=n_samples, seed=seed),
        "mapk": generate_mapk_signaling(n_samples=n_samples, seed=seed),
    }


def compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    """
    Score predictions against targets.

    NRMSE is normalised by the target standard deviation, so it is the
    quantity CCI is built from.

    Returns
    -------
    dict with MSE, RMSE, NRMSE, MAE, R², correlation.
    """
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    std_target = np.std(targets)
    nrmse = rmse / std_target if std_target > 1e-10 else float('inf')
    mae = np.mean(np.abs(predictions - targets))

    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-10 else float('-inf')

    # Pearson r is averaged over output dimensions (Lorenz has 2)
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
        targets = targets.reshape(-1, 1)

    corrs = []
    for d in range(predictions.shape[1]):
        c = np.corrcoef(predictions[:, d], targets[:, d])[0, 1]
        corrs.append(c)
    corr = np.mean(corrs)

    return {
        "MSE": mse,
        "RMSE": rmse,
        "NRMSE": nrmse,
        "MAE": mae,
        "R2": r2,
        "Correlation": corr,
    }
