"""
Echo State Network that takes an arbitrary adjacency matrix as its reservoir.

Reservoirs are either random (the baseline) or derived from a BioNetwork.
Leaky-integrator neurons, spectral-radius scaling, and tanh / sigmoid / relu /
Hill activation; the readout is ridge regression.
"""

import numpy as np
from typing import Optional, Callable, Literal
from dataclasses import dataclass, field
import warnings

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from biorc.networks.biological import BioNetwork
except ImportError:
    from networks.biological import BioNetwork


@dataclass
class ReservoirConfig:
    """Configuration for the reservoir."""
    reservoir_size: int = 100
    spectral_radius: float = 0.9
    input_scaling: float = 1.0
    leak_rate: float = 0.3
    activation: str = "tanh"          # 'tanh', 'sigmoid', 'relu', 'hill'
    hill_n: float = 2.0               # Hill coefficient (if activation='hill')
    hill_K: float = 0.5               # Half-max constant (if activation='hill')
    input_density: float = 1.0        # Fraction of reservoir nodes receiving input
    bias: bool = True
    noise_level: float = 0.0          # State noise for regularization
    washout: int = 100                # Washout steps to discard
    ridge_alpha: float = 1e-6         # Ridge regression regularization
    seed: int = 42


class EchoStateNetwork:
    """
    Echo State Network supporting biological reservoir topologies.

    W_res is either generated randomly (standard ESN) or taken from a
    BioNetwork adjacency matrix.
    """

    def __init__(self, config: ReservoirConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        # Will be set during initialization
        self.W_in = None      # Input weights: (N_res, N_input)
        self.W_res = None     # Reservoir weights: (N_res, N_res)
        self.W_out = None     # Output weights: (N_output, N_res + 1 or N_res + N_input + 1)
        self.W_bias = None    # Bias: (N_res,)

        self.n_input = None
        self.n_output = None
        self.n_reservoir = config.reservoir_size

        self._activation_fn = self._get_activation(config.activation)
        self._is_initialized = False

    def _get_activation(self, name: str) -> Callable:
        """Return the activation function named by `name`."""
        if name == "tanh":
            return np.tanh
        elif name == "sigmoid":
            return lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        elif name == "relu":
            return lambda x: np.maximum(0, x)
        elif name == "hill":
            n = self.config.hill_n
            K = self.config.hill_K
            def hill(x):
                x_pos = np.maximum(x, 0)
                return x_pos**n / (K**n + x_pos**n)
            return hill
        else:
            raise ValueError(f"Unknown activation: {name}")

    def initialize_random(self, n_input: int, n_output: int):
        """Initialize with a standard random reservoir (baseline)."""
        self.n_input = n_input
        self.n_output = n_output
        N = self.n_reservoir

        self.W_in = self.rng.uniform(-1, 1, (N, n_input)) * self.config.input_scaling
        if self.config.input_density < 1.0:
            mask = self.rng.random((N, n_input)) < self.config.input_density
            self.W_in *= mask

        W = self.rng.standard_normal((N, N))
        sparsity_mask = self.rng.random((N, N)) < 0.1  # 10% density
        W *= sparsity_mask
        np.fill_diagonal(W, 0)

        self.W_res = self._scale_spectral_radius(W, self.config.spectral_radius)

        if self.config.bias:
            self.W_bias = self.rng.uniform(-0.1, 0.1, N)
        else:
            self.W_bias = np.zeros(N)

        self._is_initialized = True

    def initialize_from_bionetwork(self, n_input: int, n_output: int,
                                    network: BioNetwork,
                                    scale_factor: int = 0,
                                    input_strategy: str = "random",
                                    preserve_sign: bool = True):
        """
        Initialize reservoir from a biological network topology.

        Parameters
        ----------
        n_input : int
            Dimension of input signal.
        n_output : int
            Dimension of output signal.
        network : BioNetwork
            Biological network whose adjacency defines reservoir topology.
        scale_factor : int
            If > 0, scale up the network by this factor (bio2art style).
            If 0, use the network as-is (reservoir_size set to network size).
        input_strategy : str
            How to connect inputs to reservoir:
            'random' - random sparse input connections
            'hubs' - connect to high-degree nodes
            'stimulus' - connect to nodes named *Stimulus* or first nodes
        preserve_sign : bool
            If True, keep inhibitory (negative) connections from biology.
        """
        try:
            from biorc.networks.biological import scale_network
        except ImportError:
            from networks.biological import scale_network

        self.n_input = n_input
        self.n_output = n_output

        if scale_factor > 0:
            network = scale_network(network, factor=scale_factor,
                                     heterogeneous=True, rng=self.rng)

        A = network.adjacency.copy()
        N = A.shape[0]
        self.n_reservoir = N
        self.config.reservoir_size = N

        if not preserve_sign:
            A = np.abs(A)

        # Break ties between structurally identical nodes; without this the
        # replicated blocks from scale_network() stay degenerate.
        noise = self.rng.standard_normal(A.shape) * 0.05
        noise[A == 0] = 0  # perturb existing edges only, never create new ones
        A = A + noise
        np.fill_diagonal(A, 0)

        self.W_res = self._scale_spectral_radius(A, self.config.spectral_radius)

        self.W_in = np.zeros((N, n_input))
        if input_strategy == "random":
            self.W_in = self.rng.uniform(-1, 1, (N, n_input)) * self.config.input_scaling
            if self.config.input_density < 1.0:
                mask = self.rng.random((N, n_input)) < self.config.input_density
                self.W_in *= mask
        elif input_strategy == "hubs":
            degrees = np.sum(np.abs(A) > 0, axis=0) + np.sum(np.abs(A) > 0, axis=1)
            top_k = max(1, N // 3)
            hub_indices = np.argsort(degrees)[-top_k:]
            for idx in hub_indices:
                self.W_in[idx, :] = self.rng.uniform(-1, 1, n_input) * self.config.input_scaling
        elif input_strategy == "stimulus":
            # Bio networks list stimulus/receptor species first, so the leading
            # nodes stand in for the pathway's physiological input.
            n_input_nodes = max(1, N // 4)
            for idx in range(n_input_nodes):
                self.W_in[idx, :] = self.rng.uniform(-1, 1, n_input) * self.config.input_scaling

        if self.config.bias:
            self.W_bias = self.rng.uniform(-0.1, 0.1, N)
        else:
            self.W_bias = np.zeros(N)

        self._is_initialized = True
        return network  # possibly the scaled copy, not the argument

    def _scale_spectral_radius(self, W: np.ndarray, target_sr: float) -> np.ndarray:
        """Rescale W to the target spectral radius."""
        eigenvalues = np.linalg.eigvals(W)
        current_sr = np.max(np.abs(eigenvalues))
        if current_sr < 1e-10:
            warnings.warn("Spectral radius near zero. Adding noise to reservoir.")
            W = W + self.rng.standard_normal(W.shape) * 0.01
            eigenvalues = np.linalg.eigvals(W)
            current_sr = np.max(np.abs(eigenvalues))
        return W * (target_sr / current_sr)

    def _update_state(self, state: np.ndarray, input_vec: np.ndarray) -> np.ndarray:
        """Single reservoir state update step."""
        pre_activation = (self.W_res @ state +
                          self.W_in @ input_vec +
                          self.W_bias)
        new_state = self._activation_fn(pre_activation)

        alpha = self.config.leak_rate
        state = (1 - alpha) * state + alpha * new_state

        if self.config.noise_level > 0:
            state += self.rng.standard_normal(state.shape) * self.config.noise_level

        return state

    def _collect_states(self, inputs: np.ndarray) -> np.ndarray:
        """
        Drive reservoir with input sequence and collect states.

        Parameters
        ----------
        inputs : np.ndarray
            Shape (T, n_input) — input time series.

        Returns
        -------
        states : np.ndarray
            Shape (T - washout, n_features) — reservoir states after washout.
            n_features = n_reservoir + n_input + 1 (with bias)
        """
        T = inputs.shape[0]
        N = self.n_reservoir
        washout = self.config.washout

        state = np.zeros(N)
        all_states = np.zeros((T, N))

        for t in range(T):
            state = self._update_state(state, inputs[t])
            all_states[t] = state

        states = all_states[washout:]
        inputs_cut = inputs[washout:]

        bias_col = np.ones((states.shape[0], 1))
        features = np.hstack([states, inputs_cut, bias_col])

        return features

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> dict:
        """
        Train the readout layer using ridge regression.

        Parameters
        ----------
        inputs : np.ndarray
            Shape (T, n_input).
        targets : np.ndarray
            Shape (T, n_output).

        Returns
        -------
        info : dict
            Training info including train error.
        """
        assert self._is_initialized, "Call initialize_* first!"

        washout = self.config.washout
        features = self._collect_states(inputs)
        targets_cut = targets[washout:]

        # Ridge regression: W_out = (X^T X + αI)^{-1} X^T Y
        XtX = features.T @ features
        XtY = features.T @ targets_cut
        n_feat = features.shape[1]
        I = np.eye(n_feat)
        self.W_out = np.linalg.solve(
            XtX + self.config.ridge_alpha * I, XtY
        ).T  # (n_output, n_features)

        predictions = features @ self.W_out.T
        train_error = np.mean((predictions - targets_cut) ** 2)
        nrmse = np.sqrt(train_error) / np.std(targets_cut)

        return {
            "train_mse": train_error,
            "train_nrmse": nrmse,
            "n_features": n_feat,
            "n_train_samples": features.shape[0],
        }

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """
        Predict outputs for a new input sequence.

        Parameters
        ----------
        inputs : np.ndarray
            Shape (T, n_input).

        Returns
        -------
        predictions : np.ndarray
            Shape (T - washout, n_output).
        """
        assert self.W_out is not None, "Model not trained!"
        features = self._collect_states(inputs)
        return features @ self.W_out.T

    def memory_capacity(self, seq_length: int = 3000,
                        max_delay: int = 50) -> dict:
        """
        Compute memory capacity (MC) of the reservoir.
        MC = Σ_k r²(y_k, u_{t-k}) for k = 1..max_delay

        Parameters
        ----------
        seq_length : int
            Length of random input sequence.
        max_delay : int
            Maximum delay to test.

        Returns
        -------
        dict with 'total_mc', 'mc_per_delay' (array), 'max_delay'.
        """
        assert self._is_initialized

        u = self.rng.uniform(-0.5, 0.5, (seq_length, self.n_input))

        mc_per_delay = np.zeros(max_delay)

        for k in range(1, max_delay + 1):
            # Target is the input delayed by k steps.
            targets = np.zeros_like(u)
            targets[k:] = u[:-k]

            self.fit(u, targets)
            pred = self.predict(u)
            washout = self.config.washout

            actual = targets[washout:]
            for d in range(self.n_input):
                corr = np.corrcoef(pred[:, d], actual[:, d])[0, 1]
                mc_per_delay[k - 1] += corr ** 2 / self.n_input

        total_mc = np.sum(mc_per_delay)

        return {
            "total_mc": total_mc,
            "mc_per_delay": mc_per_delay,
            "max_delay": max_delay,
        }


def build_bio_esn(network: BioNetwork,
                  n_input: int = 1,
                  n_output: int = 1,
                  spectral_radius: float = 0.9,
                  leak_rate: float = 0.3,
                  activation: str = "tanh",
                  scale_factor: int = 0,
                  input_strategy: str = "random",
                  ridge_alpha: float = 1e-6,
                  seed: int = 42,
                  washout: int = 100) -> EchoStateNetwork:
    """Return an ESN whose reservoir is the adjacency matrix of `network`."""
    config = ReservoirConfig(
        reservoir_size=network.n_nodes,
        spectral_radius=spectral_radius,
        leak_rate=leak_rate,
        activation=activation,
        ridge_alpha=ridge_alpha,
        seed=seed,
        washout=washout,
    )
    esn = EchoStateNetwork(config)
    esn.initialize_from_bionetwork(
        n_input=n_input,
        n_output=n_output,
        network=network,
        scale_factor=scale_factor,
        input_strategy=input_strategy,
    )
    return esn


def build_random_esn(reservoir_size: int = 100,
                     n_input: int = 1,
                     n_output: int = 1,
                     spectral_radius: float = 0.9,
                     leak_rate: float = 0.3,
                     activation: str = "tanh",
                     ridge_alpha: float = 1e-6,
                     seed: int = 42,
                     washout: int = 100) -> EchoStateNetwork:
    """Return a standard random-reservoir ESN, the size-matched baseline for CCI."""
    config = ReservoirConfig(
        reservoir_size=reservoir_size,
        spectral_radius=spectral_radius,
        leak_rate=leak_rate,
        activation=activation,
        ridge_alpha=ridge_alpha,
        seed=seed,
        washout=washout,
    )
    esn = EchoStateNetwork(config)
    esn.initialize_random(n_input, n_output)
    return esn
