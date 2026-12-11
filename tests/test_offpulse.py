"""Cov(n) from off-pulse data (noise.offpulse_covariance) and its use with dm_uncertainty for noise
correlated between samples (Sec. 5.3)."""
import numpy as np
from scipy.signal import lfilter

from shrine2 import choose_kc, dm_uncertainty
from shrine2.noise import offpulse_covariance

from test_estimate import I0, N, dedisperse, dt_nu, n_chan

RHO = 0.6  # lag-1 correlation of the AR(1) noise


def ar1(rng, shape, sigma):
    """AR(1) noise with lag-1 correlation RHO and standard deviation sigma along the last axis,
    started in its stationary state."""
    white = rng.normal(0, sigma * np.sqrt(1 - RHO**2), shape)
    white[..., 0] /= np.sqrt(1 - RHO**2)
    return lfilter([1.0], [1.0, -RHO], white, axis=-1)


def test_offpulse_covariance_recovers_ar1():
    rng = np.random.default_rng(5)
    x = ar1(rng, (20, 4096), 2.0)
    M = 40
    C = offpulse_covariance(x, 128, max_lag=M)
    assert C.shape == (128, 128)
    assert np.allclose(C, C.T)
    assert np.linalg.eigvalsh(C).min() > -1e-9          # a valid covariance
    assert abs(C[0, 0] / 4.0 - 1) < 0.03                 # the variance
    taper = 1 - 1 / (M + 1)
    assert abs(C[0, 1] / C[0, 0] - RHO * taper) < 0.02   # lag-1 correlation, tapered
    assert np.all(C[0, M + 1:] == 0)                     # zero beyond max_lag


def test_offpulse_covariance_rejects_bad_lag():
    x = np.random.default_rng(0).normal(size=100)
    for bad in (-1, 100, 200):
        try:
            offpulse_covariance(x, 64, max_lag=bad)
        except ValueError:
            continue
        raise AssertionError(f"max_lag = {bad} accepted")


def test_offpulse_sigma_DM_matches_scatter_for_correlated_noise():
    """With AR(1) noise in every channel, the white-noise sigma_DM is too small; with Cov(n) from
    off-pulse data it matches the scatter of d_fit."""
    rng = np.random.default_rng(11)
    d = np.linspace(-0.12, 0.12, 121)
    P0 = dedisperse(I0, d)
    sig_chan = 0.08

    # Off-pulse data: frequency-summed noise alone, with the same channels.
    off = ar1(rng, (n_chan, 40 * N), sig_chan).sum(axis=0)
    cov_n = offpulse_covariance(off.reshape(40, N), N)

    kc = choose_kc(P0 + dedisperse(ar1(rng, I0.shape, sig_chan), d))
    d_fit, sig_white, sig_off = [], [], []
    for _ in range(150):
        P = P0 + dedisperse(ar1(rng, I0.shape, sig_chan), d)
        white = dm_uncertainty(P, d, kc, dt_nu)
        offp = dm_uncertainty(P, d, kc, dt_nu, cov_n=cov_n)
        if white["ok"] and offp["ok"]:
            d_fit.append(offp["d_fit"])
            sig_white.append(white["sig_DM"])
            sig_off.append(offp["sig_DM"])
    assert len(d_fit) > 140
    scatter = np.std(d_fit)
    assert 0.8 < np.median(sig_off) / scatter < 1.2, np.median(sig_off) / scatter
    assert np.median(sig_white) / scatter < 0.8, np.median(sig_white) / scatter
