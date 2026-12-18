"""Echo state property test: does a driven reservoir forget its initial state?

Two copies of a reservoir start from different random states and receive the same input.
The property holds in practice when their distance decays towards zero, because the state
then depends on the input history alone (Jaeger 2001). A spectral radius below one does not
guarantee this for a nonlinear network, so it is measured directly.
"""
import numpy as np

CONVERGED = 1e-6     # final distance relative to the starting distance
WASHOUT = 100        # steps discarded before a readout is fitted


def esp_test(W, Win, u, leak=1.0, bias=0.0, rng=None):
    """W scaled, Win (n, k), u (T, k) already scaled. Returns the relative distance at the
    washout and at the end, whether the copies converged, and the first converged step."""
    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(W)
    a, b = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    d0 = np.linalg.norm(a - b)
    drive = u @ Win.T + bias
    d_wash, t_conv = None, None
    for t in range(len(u)):
        a = (1 - leak) * a + leak * np.tanh(drive[t] + W @ a)
        b = (1 - leak) * b + leak * np.tanh(drive[t] + W @ b)
        rel = np.linalg.norm(a - b) / d0
        if t + 1 == WASHOUT:
            d_wash = float(rel)
        if t_conv is None and rel < CONVERGED:
            t_conv = t + 1
    return {"d_washout": d_wash, "d_end": float(rel), "converged": bool(rel < CONVERGED), "t_conv": t_conv}
