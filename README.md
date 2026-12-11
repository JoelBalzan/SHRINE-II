# SHRINE-II

Structure maximisation of High-time Resolution Intensity profiles with No-nonsense Errors, revisited.

SHRINE ([Sutinjo et al. 2023](https://ui.adsabs.harvard.edu/abs/2023ApJ...954...37S/abstract), "S23") finds the DM of an
FRB from its CRAFT voltages. SHRINE-II takes the same inputs and flags, and has SHRINE's two modes:

- **Structure maximisation**: the DM that maximises the structure of the profile, with S23's uncertainties replaced by
  the 1-sigma uncertainties of Balzan et al. (in prep.), "the paper" below:
  - sigma_S, the uncertainty of the structure parameter (paper Section 3.1);
  - sigma_DM, the uncertainty of the structure-maximising DM, from one parabola fit with the noise propagated through
    it (paper Section 3.3).
- **S/N maximisation**: the DM that maximises the boxcar S/N, as SHRINE's `maximise_sn.py` (with its bugs fixed). It
  runs on its own, and is the mode to use for very low S/N bursts, where structure maximisation does not work well.

The code is written to be read next to the paper: names follow the paper's symbols, and comments give the equation
or section each line evaluates.

## Install

```bash
pip install -e .            # or run the scripts in python/ directly from a checkout
python -m pytest            # optional: the tests in tests/
```
### Requirements

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib
```

## Use

The scripts in `python/` take SHRINE's flags and file names, so they slot into SHRINE's pipeline.

```bash
# I(DM, t) from CRAFT X/Y voltages, for either mode (as SHRINE's generate_profiles.py)
python python/generate_profiles.py -l <label> -d <DM> -L -1 -H 1 --dDM 0.01 -t 25 -f <f0 MHz> -I <I file>

# Structure maximisation: the delta DM and its 1-sigma uncertainty (as SHRINE's maximise_structure.py)
python python/maximise_structure.py -l <label> -t 25 -d <DM> -f <f0 MHz> -s

# S/N maximisation, on its own (as SHRINE's maximise_sn.py)
python python/maximise_sn.py -l <label> -t 25 -s
```

Or in one go from the voltages with `optimise_dm.py`:

```bash
# Structure maximisation: generate_profiles.py and maximise_structure.py in one go
python python/optimise_dm.py -l <label> -d <DM> -L -1 -H 1 --dDM_auto -t 25 -f <f0 MHz> -I <I file> -s

# ... with the S/N-maximising DM too (as SHRINE's --do_sn)
python python/optimise_dm.py -l <label> -d <DM> -L -1 -H 1 --dDM_auto -t 25 -f <f0 MHz> -I <I file> --do_sn -s

# S/N maximisation only, on the trial DMs given (for very low S/N bursts)
python python/optimise_dm.py -l <label> -d <DM> -L -1 -H 1 --dDM 0.01 -t 25 -f <f0 MHz> -I <I file> --sn_only -s
```

| Script | Reads | Writes |
|---|---|---|
| `generate_profiles.py` | `{label}_X_t_{DM}.npy`, `{label}_Y_t_{DM}.npy`, the `-I` file (for the crop) | `{label}_DMs.npy/.dat`, `{label}_I_{dt}us.npy/.dat`, `{label}_zap.txt` (the zapped channels), `{label}_profile_summaryfile.txt` |
| `maximise_structure.py` | `{label}_DMs.npy`, `{label}_I_{dt}us.npy` | `{label}_structure_summaryfile.txt`, `{label}_SPs.dat`, `{label}_I_smooth_{dt}us.npy`; with `-s`, `DM.txt` and the plots below |
| `maximise_sn.py` | `{label}_DMs.npy`, `{label}_I_{dt}us.npy` | `{label}_SN_summaryfile.txt`, `{label}_SN_DMs.dat`, `{label}_SN.png`, `{label}_Max_SN_window.png`, `{label}_{dt}us_I_SN_max.png`; with `-s`, `{label}_I_smooth.npy` and `DM.txt` |
| `optimise_dm.py` | as `generate_profiles.py` | as `generate_profiles.py` (except its summary file) and `maximise_structure.py`; with `--do_sn`, as `maximise_sn.py` too; with `--sn_only`, as `generate_profiles.py` and `maximise_sn.py` only |

With `-s`, `maximise_structure.py` (and `optimise_dm.py`) write SHRINE's plots, `{label}_{dt}us_*.png`:

| Plot | Shows |
|---|---|
| `_structure_parameter.png` | S(d) with ±σ_S, the fit window, the parabola and d_fit ± σ_DM (as the paper's Figure 6) |
| `_DCT_v_k_index.png` | \|DCT coefficients\| of every profile against mode, with the k_c search (App. 1): the running mean M̄(k), the noise floor M_n and M_n + 4σ_M̄, S23's k_c, the extended search's k_c if it moved, and a `-kc` k_c; the k_c used is marked |
| `_I_max.png` | the profile and S x at the trial DM nearest d_fit |
| `_I_DM_t.png`, `_I_DM_t_smoothed.png` | I(DM, t) and S x over DM and t |
| `_detrended_noise.png` | the residual I − S x over DM and t (S23's residual; the paper argues it is not the noise) |
| `_noise_max.png` | the noise σ_t² is taken from: the profile at d_max reconstructed from its DCT modes k > k_min, rescaled to the full noise variance, with ±σ_t (paper Section 3.3.2) |

SHRINE's plots of S23's uncertainties (`_uncertainty`, `_relative_uncertainty`, `_relative_detrended_noise`,
`_adjusted_SP`) are not made, since those uncertainties are not computed, and nor is `_DM_index` (a straight line
for the uniformly spaced trial DMs every script makes).

Flags are SHRINE's, with these additions and changes:

- `--zap` and `--zap_edges`, in `generate_profiles.py`, `optimise_dm.py` and `maximise_structure.py`: coarse channels to
  leave out of the profiles. `--zap` takes indices and inclusive ranges (`--zap 0 100-110 335`); `--zap_edges N`
  leaves out the first and last N indices (`--zap_edges 1` removes channels 0 and 335). Channel c is centred on
  f_max − c MHz, so channels 1, 2, … run down from the top of the band and 335, 334, … up from the bottom, while
  channel 0 straddles both edges, half at each; so `--zap_edges N` trims N − ½ MHz from the top and N + ½ MHz from
  the bottom. Nothing is zapped by default; SHRINE
  always left out channel 335, so `--zap 335` gives SHRINE's profiles exactly. `generate_profiles.py` writes the
  zapped channels to `{label}_zap.txt`, and `maximise_structure.py` reads them from there unless given `--zap` or
  `--zap_edges` itself, since the channel delays in sigma_DM must describe the channels actually summed.

- `--dDM_auto`, in `generate_profiles.py` and `optimise_dm.py`: the delta-DM step becomes the
  one-sample DM step, the DM change that moves the bottom of the band by one output sample (`-t`) relative to the top,
  from `-f` and `-b` (`profiles.one_sample_dm_step`). It replaces `--dDM`/`--cDM`; `-L`/`-H` still set the range.
  For CRAFT's 336 MHz at 1271.5 MHz it is 0.00071 pc cm^-3 per us of `-t` (0.0071 at 10 us).
  Finer steps still change the profile, by fractions of a sample; when sigma_DM is smaller than this step, the
  summary suggests a finer `--dDM`.
- `--do_sn`, in `optimise_dm.py`: also find the S/N-maximising DM, as SHRINE's `--do_sn`.
- `--sn_only`, in `optimise_dm.py`: find only the S/N-maximising DM, with no structure maximisation (the standalone
  S/N mode).
- `-f/--f0` is required in `generate_profiles.py`, `maximise_structure.py` and `optimise_dm.py`: the profiles need it,
  and sigma_DM needs each channel's dispersion delay (with `-b/--bw` and `--nchan`).
- `-d/--DM` is read as text and `-b/--bw` as a number in every script, so the summary's `Initial DM:` is exactly what
  was given.
- `maximise_structure.py` warns if it has neither `--zap`/`--zap_edges` nor `{label}_zap.txt`. Profiles made by SHRINE's
  own `generate_profiles.py` have no zap file and always leave out channel 335, so give them `--zap 335`.
- `--s23_kc`, in `maximise_structure.py`, `maximise_sn.py` and `optimise_dm.py`: choose k_c with S23's procedure alone,
  without the paper's extended search (Appendix 1).
- `--noise {white,offpulse}`, in `maximise_structure.py` and `optimise_dm.py`: the noise model for sigma_S and
  sigma_DM. `white` (default) estimates sigma_t^2 from the profile at d_max, so it follows self-noise during a bright
  burst. `offpulse` uses the full Cov(n) of stationary noise correlated between samples (paper Sec. 5.3), estimated
  away from the burst by `noise.offpulse_covariance` (Toeplitz, from the tapered biased autocovariance, so always a
  valid covariance): give `--offpulse FILE.npy` (off-pulse frequency-summed intensity with the same channels, time
  resolution and scaling as the profiles; one segment per row if 2-D) or `--offpulse_range A B` (samples A to B-1 of
  the profile at d_max, away from the burst), and optionally `--max_lag` (default min(N - 1, segment length // 4)).
  Off-pulse data miss self-noise, so the summary file warns if the profile's noise variance at the burst exceeds the
  off-pulse variance by more than 20%. The summary file records the noise model used (`Noise model:`).

S23's own uncertainties are not computed.

The summary file keeps SHRINE's key lines (`kc:`, `Structure Maximising Delta DM:`,
`Uncertainty in Structure Maximising Delta DM: +/-...`, `Structure Parameter at Maximum: ... +/- ...`) and adds the fit
window, the relative curvature error, sqrt(<||e||^2>)/S and any warnings. If the trial DMs are too coarse, it suggests
`-L -H --dDM` for a second run of `generate_profiles.py` or `optimise_dm.py`. The trial DMs are never refined
automatically: the step is yours to set.

### S/N maximisation

`shrine2/snr.py` ports SHRINE's `maximise_sn.py`, and `python/maximise_sn.py` runs it on its own, on the output of
`generate_profiles.py` (or `optimise_dm.py --sn_only` from the voltages). It needs no structure-maximisation output.

- **When to use it.** For very low S/N bursts, where structure maximisation does not work well: the fit window or the
  parabola fails, or the summary's sqrt(<||e||^2>)/S is above ~0.3, so the expansion behind sigma_DM breaks down
  (paper Section 5.2). `maximise_structure.py` and `optimise_dm.py` then warn and point here.
- **Search.** For each trial DM, the smoothed profile S x, less a common baseline, is searched for the boxcar with the
  largest S/N = sum / (sigma sqrt(length)). Boxcars can start anywhere and run from 1 sample to 10 ms.
- **Result and range.** The S/N-maximising DM is the trial DM with the largest boxcar S/N. Its range is the trial DMs
  where the S/N stays within 1 of that maximum (SHRINE's criterion). The summary gives it as `+... -...`, and says if
  the S/N does not fall by 1 before the end of the trial DMs on a side (then that bound is a lower limit: widen
  `-L`/`-H`). Unlike sigma_DM, this range has not been calibrated against simulations. The step of the trial DMs
  should be well below the range.
- **k_c.** k_c for S x is chosen as for structure maximisation: `-kc`, or the automatic choice, with or without
  `--s23_kc`.
- **Kept from SHRINE.** sigma is the standard deviation of the residual I − S I over all trial DMs and samples, and the
  baseline is the smallest value of S I. With those choices it reproduces SHRINE's S/N exactly once the bugs below are
  put back in.
- **Fixed.**
  - SHRINE's boxcar of L samples summed L + 1 samples, divided by sqrt(L) and reported a length of L − 1. This
    inflated short-boxcar S/N by a few per cent and misreported the boxcar.
  - The range search could run past the ends of the trial DMs. It now stops there and says so.
  - The summary gave the boxcar's times in "us" when they were in ms.
  - The printed "S/N of the already denoised signal", which used the wrong slice, is dropped.

## How sigma_DM is computed

`shrine2.estimate.dm_uncertainty` runs the paper's Section 3.3 in order. Equation numbers are those of the draft of
2026-11-09; the LaTeX labels are given too, since the numbers will move.

`maximise_structure.py` and `optimise_dm.py` print each key result as it is found, labelled with its equation or
section: k_c (both steps of Appendix 1), the channel delays, Sp_max and d_max, sigma_t^2, sigma_S,
sqrt(<||e||^2>)/S, the fit window, the parabola, the correlation of the noise between trial DMs in V, std[c1],
sigma_DM and std[c2]/|c2|. In Python, pass `verbose=True` to `dm_uncertainty` and `choose_kc` for the same lines;
they are off by default so that Monte Carlo loops stay quiet.

| Step | Code | Paper |
|---|---|---|
| Sp(d_j) = \|\|D1 S x(d_j)\|\| at every trial DM | `structure.structure_parameter` | Eq. 5 (`eq:sp`), filter Eq. 4 (`eq:smooth`) |
| d_max, the trial DM with the largest Sp | `j_max = argmax(Sp)` | Sec. 2.2 |
| sigma_t^2 from the profile at d_max (or Cov(n) given as `cov_n`, for noise correlated between samples) | `noise.noise_variance` | Sec. 3.3.2 (`sec:sigt`); Sec. 5.3 (`sec:colnoise`) |
| w at d_max, w = (D1 S x)^T D1 S / Sp | `structure.coefficients` | Eq. 34 (`eq:ahat`), Eq. 24 (`eq:weights`) |
| sigma_S = sqrt(sum_t w_t^2 sigma_t^2), or sqrt(w Cov(n) w^T) with `cov_n` | `noise.sigma_S` | Eq. 26 (`eq:sigS`), Eq. 25 (`eq:sigSgen`) |
| fit window: contiguous trial DMs with Sp >= Sp_max - sigma_S | `fit.fit_window` | Sec. 3.3.3 (`sec:fit`) |
| parabola about its vertex: d_fit, c0, c1, c2, and B | `fit.fit_parabola` | Eqs. 35, 39 (`eq:parab`, `eq:lsq`) |
| w(t; d_j) at every trial DM in the window | `structure.coefficients` | Eq. 34 (`eq:ahat`) |
| V_jl = w(d_j) K_jl w(d_l)^T, with K_jl = sum_nu s_nu T_jnu Cov(n) T_lnu^T (the profile noise at d_j and d_l built from the same channel noise at d_max) | `covariance.noise_covariance` | App. 2, Eqs. 46, 49 (`eq:covprof`, `eq:cov`) |
| std[c1]^2 = sum_jl B_1j B_1l V_jl | `B[1] @ V @ B[1]` | Eq. 42 (`eq:varc1`) |
| sigma_DM = std[c1] / \|2 c2\| | `sig_DM` | Eq. 43 (`eq:final`) |
| relative curvature error std[c2]/\|c2\|, std[c2]^2 = b_2 V b_2^T | `c2_err` | Sec. 3.3.4 |
| k_c: S23's procedure and the extended search | `structure.choose_kc` | App. 1, Eqs. 44, 45 (`eq:Mk`, `eq:runmean`) |

Names used throughout:

| Code | Paper | Meaning |
|---|---|---|
| `I` | x(d_j) | profiles, one row per trial DM |
| `d` | d_j | trial (delta-)DMs |
| `kc`, `f` | k_c, f(k) | filter cutoff and response (k_c is a 0-based index used as the mode number in f(k), as in S23, SHRINE and the paper) |
| `Sp`, `Sp_max` | 𝒮(d_j), 𝒮_max | structure parameter |
| `w`, `W` | w, w(t; d_j) | coefficients (how much Sp changes per unit change in each sample), at one trial DM and at every trial DM in the window |
| `sig2` | σ_t² | profile-noise variance at each sample |
| `sig_S` | σ_𝒮 | structure parameter uncertainty |
| `win`, `n_win` | fit window | which trial DMs are fitted, and how many |
| `A`, `B`, `c` | A, B, c_0..c_2 | design matrix, least-squares matrix, fit parameters |
| `d_max`, `d_fit` | d_max, d_fit | largest-Sp trial DM, vertex of the fit |
| `dt_nu`, `share` | Δt_ν, s_ν | channel delay per unit DM (samples), channel's share of the noise |
| `V` | V_jl | covariance between trial DMs |
| `sig_DM`, `c2_err` | σ_DM, std[c₂]/\|c₂\| | DM uncertainty, curvature check |

`profiles.py` is SHRINE's `generate_profiles.py`, written out step by step, and `profiles.channel_delays` gives the
delay and noise share of each channel it sums (channel 0 straddles the band edge and enters as two halves), leaving
out the zapped ones.

## Assumptions

sigma_S and sigma_DM rest on the assumptions summarised in the paper's Section 3.4 (`sec:assump`), grouped the same way
below, with the code that relies on each and what the code reports to check it. "Reported" means the scripts print it
and write it to the summary file. The paper's Section 4 tests them on simulated bursts.

| Group | Assumption | Where the code relies on it | How to check it |
|---|---|---|---|
| Perturbative approximation | The filtered noise is small compared with the structure vector, \|\|e\|\| << \|\|a\|\| (`eq:small`). This justifies the first-order expansion, neglecting \|\|e_perp\|\|^2/(2 \|\|a\|\|), taking a_hat from the measured structure vector, and treating c2 as fixed | Everything after Sp; `structure.coefficients`; sigma_DM = std[c1] / \|2 c2\| | `e_ratio` = sqrt(<\|\|e\|\|^2>)/Sp (`noise.filtered_noise_ratio`: <\|\|e\|\|^2> for white noise of the mean sigma_t^2, with the measured Sp in place of \|\|a\|\|), warning above 0.3; `c2_err` = std[c2]/\|c2\|, warning above 0.5. Both reported |
| Local shape of the structure curve | \|\|a(d)\|\| is smooth and approximately parabolic over the fit window (a local requirement: Sp(d) may have other maxima outside the window) | `fit.fit_window`, `fit.fit_parabola` | `c2_err` near 1 flags a flat or split peak; the plot of Sp(d) with the fit (`plots.plot_structure_parameter`) |
| Noise model | The profile noise is uncorrelated between samples, with a variance sigma_t^2 that may change with t, estimated from the DCT modes above k_min = max(N/4, 2 k_c) (assumed free of burst power) over 15 samples | `noise.noise_variance`, `noise.sigma_S`, V with `cov_n = sig2` | The DCT spectrum (`plots.plot_dct_spectrum`) and the noise at d_max (`plots.plot_noise_at_d_max`); a warning when a forced k_c is below the automatic one. For noise correlated between samples, measure Cov(n) away from the burst and pass it as `dm_uncertainty(..., cov_n=...)` (N x N): it replaces sigma_t^2 in sigma_S, V and `e_ratio` (paper Sec. 5.3; with sigma_t^2 from the profile, sigma_DM was up to 3 times too small in its simulations) |
| Noise model | The channels' noise is independent, each channel carries a fixed share s_nu of the profile-noise variance, and a change of trial DM only shifts the channels (for coherent dedispersion, the change of dispersion within each channel is neglected) | `covariance.noise_covariance` (`share`), `covariance.shift_rows` | `profiles.channel_delays` gives the shares of the channels SHRINE sums; zap dead or RFI channels |
| Statistical interpretation | Gaussian noise makes d_fit +- sigma_DM a 68% interval; sigma_DM itself, a standard deviation, does not need it | — | — |
| Statistical interpretation | sigma_DM is conditional on k_c and on the fit window, both held fixed when the noise is propagated through the fit | `dm_uncertainty(I, d, kc, ...)`; `B[1] @ V @ B[1]` | The paper's Section 4 tests choosing k_c from each data set (and the extended search, `choose_kc`) |

sigma_DM (Eq. `eq:final`) does not assume that e_par(d) is linear across the fit window; only the derivative form
(`eq:sdm`) does. sigma_DM is the statistical uncertainty about d_0, the structure-maximising DM of the noiseless burst,
not about the dispersive DM: the two differ when the burst changes across the band (paper Sec. 5.1).

## Checks

- **Same fit as the paper's earlier code.** On the FIRES bursts and noise realisations behind the paper's Section 4
  (one component at S/N 15, 40 and 200, two components at S/N 40), `dm_uncertainty` returns the same d_fit, sigma_S
  and fit window as the code first used for the paper's simulations, to rounding (within 4 × 10⁻¹³). sigma_DM differs, because that code
  used the earlier form of V, which averaged sigma_t^2 over the two trial DMs' frames (see Other notes in
  `REVIEW_NOTES.md`): individual values differ by ±5–8% (16th–84th percentiles), but over 400 realisations per case
  the median quoted sigma_DM changes by at most 0.5%, and its ratio to the scatter of d_fit is 0.94–1.04 with either
  form.
- **V against a Monte Carlo.** `checks/mc_covariance.py` draws white noise in every channel of a dynamic spectrum,
  dedisperses it at 41 trial DMs as the data are, and compares the covariance of e_par between trial DMs with
  `noise_covariance`. With 10,000 realisations, std[c1] predicted / Monte Carlo is 0.996 ± 0.007 (equal channels) and
  0.998 ± 0.007 (noise variance 5 times higher at the burst's peak, unequal channels, unevenly spaced trial DMs), and the
  correlations between trial DMs agree within their sampling errors. The paper's Appendix B.1 repeats this check on its FIRES burst (`paper/appB_cov`).
- **Same profiles as SHRINE.** `generate_profiles.py --zap 335` reproduces SHRINE's I(DM, t) from the same voltages,
  to single-precision rounding.
- **End to end on voltages.** For 160 noise realisations of a synthetic burst in CRAFT-like X/Y voltages (with self-noise),
  run through `generate_profiles` and Section 3.3 with SHRINE's channel model, the median quoted sigma_DM is
  1.07 ± 0.06 times the scatter of d_fit (1.04 ± 0.06 with the earlier form of V), and d_fit is unbiased. With the
  first and last 40 channels zapped (`--zap_edges 40`) it is 1.10 ± 0.07 in 110 realisations (1.09 ± 0.07 and
  1.07 ± 0.07 in two sets with the earlier V); leaving the zapped channels in the channel model instead would raise
  sigma_DM by about 28%. The channel delays were checked against
  the shift that the dedispersion actually applies to each channel.
- **S/N maximisation.** On profiles from the synthetic voltages, `maximise_sn` picks the same trial DM and range as
  SHRINE's `maximise_sn.py`, and with SHRINE's boxcar off-by-one put back it gives the same maximum S/N to rounding
  (14 significant figures).
- The scripts for these are in `checks/`.
- `tests/`: Sp and w against the explicit matrices (w is dSp/dx_t), V against its definition and a
  Monte Carlo, the parabola fit, the k_c search, a toy-burst calibration, the boxcar search against brute force,
  the one-sample DM step and the crop.

## Paper scripts

`paper/` holds the scripts behind every figure and number of the paper, with the noiseless FIRES bursts and the
results of the paper's runs (see `paper/README.md`). They use `shrine2` throughout, so the paper's numbers come from
this code.

## Using it on real data

- **Trial-DM step.** The paper's simulations use a step of sigma_DM/6, with trial DMs out to ~15 sigma_DM. You don't
  know sigma_DM before the first run; the scripts warn if the step is coarser than sigma_DM/3 and suggest a grid for a
  rerun. A coarser step still gives d_fit, with sigma_DM from fewer trial DMs in the fit window; at least three are
  needed.
- **Uniform trial DMs.** The covariance V does not need uniformly spaced trial DMs, but `check_trial_dms` and the
  printed output take the step as d[1] − d[0]. If you make I(DM, t) yourself, keep the step constant.
- **The crop.** The burst is found as the brightest 1-ms bin of the `-I` file (assumed to be at 1 µs), summed over all
  channels, unless `--force_peak` is given. A crop that would run off either end of the voltages stops with an error.
- **Forcing k_c.** sigma_t^2 uses the DCT modes above k_min = max(N/4, 2 k_c), assumed to hold no burst power. A forced
  k_c well below the automatic one can break that and overestimate sigma_S and sigma_DM; a warning is written if the
  forced k_c is below the automatic one.
- **Channel noise.** V assumes each channel carries its share of the noise. `generate_profiles` normalises every channel
  to unit standard deviation over the crop, including the burst, so very bright channels are slightly down-weighted.
  Dead or RFI-flagged channels should be zapped (`--zap`): a channel of zeros would divide by zero there.
- **Self-noise.** V attaches sigma_t^2 to the samples of the dynamic spectrum at d_max, where it is measured, and
  shifts them with their channels at the other trial DMs (paper App. 2), so a noise level that changes during the
  burst is followed. sigma_t^2 is still a local average from one profile, so with strong self-noise it varies from one
  trial DM to the next, and sigma_DM for a given burst can change by tens of per cent when the trial DMs change. In the
  voltage check above it was still unbiased on average.
- **Low S/N.** For very faint bursts use S/N maximisation (see above); the structure-maximisation scripts warn when
  sqrt(<||e||^2>)/S > 0.3 or std[c2]/|c2| > 0.5.
- **Validity.** sigma_DM is a first-order result. The summary reports sqrt(<||e||^2>)/S (paper Section 5.2; the
  simulations span ~0.07-0.3) and std[c2]/|c2| (unreliable as it approaches 1; Section 3.3.4). sigma_DM is the
  statistical uncertainty about the structure-maximising DM, which can differ from the dispersive DM when the burst
  changes across the band (Section 5.1).

## Credits

**Paper.** SHRINE is described by [Sutinjo et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023ApJ...954...37S/abstract):
Adrian T. Sutinjo, Danica R. Scott, Clancy W. James, Marcin Glowacki, Keith W. Bannister, Hyerin Cho (조혜린),
Cherie K. Day, Adam T. Deller, Timothy P. Perrett and Ryan M. Shannon.

**Original SHRINE code** (via Marcin Glowacki). Primary code by Timothy P. Perrott, based on earlier code by Adrian Sutinjo
and a script originally by Danica Scott, with some additions by Apurba Bera and Marcin Glowacki.

The profile generation and k_c procedure here follow SHRINE's. Uncertainties: Balzan et al. (in prep.).
