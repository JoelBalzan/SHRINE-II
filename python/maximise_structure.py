#!/usr/bin/env python3
"""The structure-maximising delta DM of an FRB and its 1-sigma uncertainty, from I(DM, t).

Same flags, inputs and main outputs as SHRINE's maximise_structure.py, with the uncertainties of
the paper (Section 3.3) in place of S23's.

Inputs  (from generate_profiles.py, in the working directory)
    {label}_DMs.npy, {label}_I_{dt}us.npy
    {label}_zap.txt (if present)         the zapped channels, unless --zap/--zap_edges are given
    with --noise offpulse --offpulse FILE: off-pulse frequency-summed intensity (.npy)
Outputs
    {label}_structure_summaryfile.txt    k_c, d_fit +- sigma_DM, Sp_max +- sigma_S, diagnostics and
                                         warnings
    {label}_SPs.dat                      the structure parameter at each trial delta-DM
    {label}_I_smooth_{dt}us.npy          the smoothed profiles S x (as SHRINE)
    with -s: DM.txt and plots ({label}_{dt}us_*.png)
"""
import sys
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import numpy as np

# Run from a checkout without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrine2 import check_trial_dms, choose_kc, dm_uncertainty
from shrine2.noise import high_mode_noise, noise_variance, offpulse_covariance
from shrine2.profiles import channel_delays, parse_zapped_channels
from shrine2.structure import smooth, structure_parameter
from shrine2.summary import write_structure_summary


def choose_kc_from_flags(I, args, verbose=False):
    """The filter cutoff k_c: -kc if given, otherwise the automatic choice (choose_kc), with a note
    on how it was chosen and a warning if a forced k_c is below the automatic one.

    Args:
        I: I(d_j, t), shape (n_d, N).
        args: the parsed flags; uses -kc and --s23_kc.
        verbose: print how k_c was found.
    Returns:
        kc: the filter cutoff k_c.
        note: str, how k_c was chosen.
        warnings: list of str, warnings about k_c.
    """
    # The automatic k_c. If it cannot be found, that only matters when no k_c was forced.
    try:
        kc_auto = choose_kc(I, extend=not args.s23_kc, verbose=verbose)
    except RuntimeError:
        if args.force_kc is None:
            raise
        kc_auto = None

    if args.force_kc is None:
        if args.s23_kc:
            note = "S23's procedure"
        else:
            note = "S23's procedure, with the extended search (paper Appendix 1)"
        return kc_auto, note, []

    kc = args.force_kc
    note = f"forced (-kc); the automatic choice is {kc_auto}"
    warnings = []
    if verbose:
        print(f"  k_c forced to {kc} (-kc); the automatic choice is {kc_auto}")

    # sigma_t^2 uses modes k > k_min = max(N/4, 2 k_c) (Sec. 3.3.2), assumed to lie above the
    # burst's power. A k_c below the automatic one can put burst power in those modes, inflating
    # sigma_S and sigma_DM.
    if kc_auto is not None and kc < kc_auto:
        warnings.append(f"forced k_c = {kc} is below the automatic {kc_auto}: sigma_t^2 may "
                        "include burst power, which overestimates sigma_S and sigma_DM")
    return kc, note, warnings


def noise_covariance_from_flags(I, kc, args, verbose=False):
    """Cov(n) for dm_uncertainty from --noise: None for white noise (sigma_t^2 estimated from the
    profile, the default), or, with --noise offpulse, the full Cov(n) of stationary noise correlated
    between samples, estimated away from the burst (noise.offpulse_covariance; paper Sec. 5.3).

    The off-pulse data are either --offpulse FILE (frequency-summed intensity, same channels, time
    resolution and scaling as the profiles; one segment per row if 2-D) or --offpulse_range A B,
    samples A to B-1 of the profile at d_max, which must lie away from the burst.

    Args:
        I: I(d_j, t), shape (n_d, N).
        kc: filter cutoff k_c.
        args: the parsed flags; uses --noise, --offpulse, --offpulse_range and --max_lag.
        verbose: print what was used.
    Returns:
        cov_n: None, or Cov(n), shape (N, N).
        note: str, the noise model, for the summary file.
        warnings: list of str.
    """
    if args.noise == "white":
        return None, "white (sigma_t^2 from the profile at d_max, Sec. 3.3.2)", []

    N = I.shape[1]
    j_max = int(np.argmax(structure_parameter(I, kc)))
    if args.offpulse is not None:
        x = np.load(args.offpulse)
        source = args.offpulse
    elif args.offpulse_range is not None:
        a, b = args.offpulse_range
        if not 0 <= a < b <= N:
            raise SystemExit(f"--offpulse_range {a} {b} must lie within 0..{N}")
        x = I[j_max, a:b]
        source = f"samples {a}-{b - 1} of the profile at d_max"
    else:
        raise SystemExit("--noise offpulse needs --offpulse FILE or --offpulse_range A B")

    cov_n = offpulse_covariance(x, N, args.max_lag)
    var_off = cov_n[0, 0]
    rho1 = cov_n[0, 1] / var_off
    note = (f"off-pulse, correlated between samples (Sec. 5.3): Cov(n) from {source}; "
            f"variance {var_off:.4g}, lag-1 correlation {rho1:.3f}")
    if verbose:
        print(f"  Cov(n) (--noise offpulse): from {source}, variance {var_off:.4g}, "
              f"lag-1 correlation {rho1:.3f}")

    # Off-pulse data miss self-noise. Compare with sigma_t^2 at the burst's peak, from the profile.
    warnings = []
    sig2_peak = noise_variance(I[j_max], kc).max()
    if sig2_peak > 1.2 * var_off:
        warnings.append(f"the profile's noise variance at the burst ({sig2_peak:.4g}) exceeds the "
                        f"off-pulse variance ({var_off:.4g}) by {sig2_peak / var_off:.2f}x, perhaps "
                        "self-noise, which the off-pulse Cov(n) leaves out: sigma_S and sigma_DM "
                        "may be underestimated")
    return cov_n, note, warnings


def save_plots(res, I, Sx, args):
    """Write DM.txt and the diagnostic plots ({label}_{dt}us_*.png), as SHRINE does with -s.

    Args:
        res: the dict returned by estimate.dm_uncertainty.
        I: I(d_j, t), shape (n_d, N).
        Sx: the smoothed profiles S x, shape (n_d, N).
        args: the parsed flags; uses -l and -t.
    """
    # Imported here so that matplotlib is only loaded when plots are wanted.
    from shrine2 import plots

    tag = f"{args.label}_{args.dt}us"

    # The profile plotted: the trial DM nearest d_fit, or d_max if there was no fit.
    if res["ok"]:
        j = int(np.argmin(np.abs(res["d"] - res["d_fit"])))
    else:
        j = res["j_max"]

    # As SHRINE: DM.txt holds the row of I(DM, t) with the largest structure parameter.
    with open("DM.txt", "w") as out:
        out.write(f"{res['j_max']}")

    plots.plot_structure_parameter(res, f"{tag}_structure_parameter.png")
    plots.plot_dct_spectrum(I, res["kc"], f"{tag}_DCT_v_k_index.png")
    plots.plot_profile_and_smoothed(I[j], res["kc"], args.dt, f"{tag}_I_max.png")
    plots.plot_I_DM_t(I, res["d"], args.dt, f"{tag}_I_DM_t.png")
    plots.plot_I_DM_t(Sx, res["d"], args.dt, f"{tag}_I_DM_t_smoothed.png")
    plots.plot_I_DM_t(I - Sx, res["d"], args.dt, f"{tag}_detrended_noise.png")

    # The noise that sigma_t^2 is taken from: the profile at d_max, from its high DCT modes.
    noise_only, k_min = high_mode_noise(I[res["j_max"]], res["kc"])
    plots.plot_noise_at_d_max(noise_only, res["sig2"], k_min, res["d_max"], args.dt,
                              f"{tag}_noise_max.png")


def run_structure_maximisation(I, d, args, zap, extra_warnings=()):
    """Run structure maximisation on I(d_j, t) from start to finish: choose k_c, find the DM and
    sigma_DM, check the trial DMs, write the outputs and print the key results.

    Args:
        I: I(d_j, t), shape (n_d, N).
        d: the trial DMs, shape (n_d,), uniformly spaced, pc cm^-3.
        args: the parsed flags.
        zap: the channels left out of the profiles.
        extra_warnings: warnings to put first in the summary file (e.g. about the zapped channels).
    Returns:
        the dict returned by estimate.dm_uncertainty.
    """
    print(f"Structure maximisation (paper Section 3.3): {d.size} trial DMs, "
          f"step {d[1] - d[0]:.3g}, {I.shape[1]} samples of {args.dt} us")
    kc, kc_note, kc_warnings = choose_kc_from_flags(I, args, verbose=True)

    # Each summed channel's dispersion delay (us per pc cm^-3) and share of the noise, which
    # sigma_DM needs (from -f, -b, --nchan and the zapped channels); dt_nu is the delay in samples.
    tau, share = channel_delays(args.f0, args.bw, args.nchan, zap)
    dt_nu = tau / args.dt
    print(f"  channel delays (App. 2, Eq. epchan): {share.sum():.0f} channels summed "
          f"({len(zap)} zapped), dt_nu from {dt_nu.min():.4g} to {dt_nu.max():.4g} samples "
          f"per pc cm^-3")

    # Cov(n): white (default) or estimated off-pulse (--noise offpulse).
    cov_n, noise_note, noise_warnings = noise_covariance_from_flags(I, kc, args, verbose=True)

    # The structure-maximising DM and sigma_DM (Section 3.3).
    res = dm_uncertainty(I, d, kc, dt_nu, share, cov_n=cov_n, verbose=True)

    # Warnings, in the order they go in the summary file: the zapped channels, k_c, the noise
    # model, the trial DMs.
    grid_warnings, grid = check_trial_dms(res)
    warnings = list(extra_warnings) + kc_warnings + noise_warnings + grid_warnings

    # A burst too faint for structure maximisation: the filtered noise is not small compared with
    # the structure (sqrt(<||e||^2>)/Sp > 0.3, Secs. 3.4, 5.2), or the curvature is poorly determined
    # (std[c2]/|c2| > 0.5). Point to S/N maximisation.
    faint = res["e_ratio"] > 0.3
    if res["ok"] and res["c2_err"] > 0.5:
        faint = True
    if faint:
        warnings.append("structure maximisation may be unreliable for this burst: compare with "
                        "the S/N-maximising DM (maximise_sn.py, or optimise_dm.py --do_sn or "
                        "--sn_only)")

    # The outputs: Sp at every trial DM, the smoothed profiles S x (as SHRINE writes them), the
    # summary file and, with -s, DM.txt and the plots.
    np.savetxt(f"{args.label}_SPs.dat", res["Sp"])
    Sx = smooth(I, res["kc"])
    np.save(f"{args.label}_I_smooth_{args.dt}us.npy", Sx)
    write_structure_summary(f"{args.label}_structure_summaryfile.txt", res, args.label, args.dt,
                            args.DM, kc_note, warnings, grid, args.save_all, zap, noise_note)
    if args.save_all:
        save_plots(res, I, Sx, args)

    if res["ok"]:
        print(f"delta DM = {res['d_fit']:.6g} +/- {res['sig_DM']:.3g} (1 sigma), k_c = {res['kc']}")
    for message in warnings:
        print("Warning:", message)
    if grid is not None:
        d_low, d_high, step = grid
        print(f"Rerun with -L {d_low:.6g} -H {d_high:.6g} --dDM {step:.3g}")
    return res


def main():
    """Read the profiles written by generate_profiles.py and run structure maximisation on them."""
    args = get_args()
    d = np.load(f"{args.label}_DMs.npy")
    I = np.load(f"{args.label}_I_{args.dt}us.npy")

    # The channels left out of the profiles, which the channel delays must match: from
    # --zap/--zap_edges if given, otherwise from {label}_zap.txt, where generate_profiles.py
    # records the channels it left out.
    zap_file = Path(f"{args.label}_zap.txt")
    zap_warnings = []
    if args.zap or args.zap_edges:
        zap = parse_zapped_channels(args.zap, args.zap_edges)
    elif zap_file.exists():
        zap = np.array(zap_file.read_text().split(), dtype=int)
    else:
        # No record, as for profiles from SHRINE's own generate_profiles.py, which always leaves
        # out channel 335.
        zap = np.array([], dtype=int)
        zap_warnings.append(f"no --zap, --zap_edges or {args.label}_zap.txt: assuming no channels "
                            "were zapped (profiles from SHRINE's own generate_profiles.py need "
                            "--zap 335)")

    run_structure_maximisation(I, d, args, zap, zap_warnings)


def add_noise_flags(parser):
    """The flags that choose Cov(n): --noise, --offpulse, --offpulse_range, --max_lag. Shared with
    optimise_dm.py.

    Args:
        parser: an argparse.ArgumentParser.
    """
    parser.add_argument("--noise", choices=["white", "offpulse"], default="white",
                        help="Noise model for sigma_S and sigma_DM: white (sigma_t^2 estimated from "
                             "the profile, follows self-noise) or offpulse (full Cov(n) of "
                             "stationary noise correlated between samples, estimated away from the "
                             "burst; needs --offpulse or --offpulse_range). Paper Sec. 5.3.")
    parser.add_argument("--offpulse", type=str, default=None,
                        help="With --noise offpulse: .npy of off-pulse frequency-summed intensity "
                             "(same channels, time resolution and scaling as the profiles); 1-D, "
                             "or 2-D with one segment per row.")
    parser.add_argument("--offpulse_range", type=int, nargs=2, default=None, metavar=("A", "B"),
                        help="With --noise offpulse: use samples A to B-1 of the profile at d_max, "
                             "which must lie away from the burst.")
    parser.add_argument("--max_lag", type=int, default=None,
                        help="With --noise offpulse: largest lag of the autocovariance, in samples "
                             "(default: min(N - 1, segment length // 4)).\n"
                             "Set it to a few times the noise's correlation length. \n"
                             "For example, if the noise decorrelates within about 10 samples, --max_lag 30 is plenty.\n"
                             "Too small cuts off real correlation. Too large adds noise.")


def get_args():
    """Parse the command-line flags.

    Returns:
        the parsed flags (argparse.Namespace).
    """
    parser = ArgumentParser(
        description="Calculates structure maximising delta DM for pre-dedispersed data.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-l", "--label", type=str, help="FRB label")
    parser.add_argument("-t", "--dt", type=int, default=1, help="Time resolution of inputs in us.")
    parser.add_argument("-d", "--DM", type=str,
                        help="Dispersion measure to which the input has been dedispersed in pc/cm3")
    parser.add_argument("-s", "--save_all", action="store_true", default=False,
                        help="Save all plots.")
    parser.add_argument("-kc", "--force_kc", type=int, default=None, help="Value of kc to use.")
    parser.add_argument("-f", "--f0", type=float, required=True,
                        help="Central frequency of observation in MHz (as given to "
                             "generate_profiles.py); needed for the channel delays in sigma_DM.")
    parser.add_argument("-b", "--bw", type=float, default=336,
                        help="Bandwidth of observation in MHz (as given to generate_profiles.py).")
    parser.add_argument("--nchan", type=int, default=336,
                        help="Number of coarse channels formed by generate_profiles.py.")
    parser.add_argument("--s23_kc", action="store_true", default=False,
                        help="Choose kc with S23's procedure only, without the extended search of "
                             "the paper's Appendix 1.")
    parser.add_argument("--zap", nargs="+", default=[],
                        help="Coarse channels to leave out: indices and inclusive ranges, e.g. "
                             "--zap 0 100-110 335 (default: those in {label}_zap.txt from "
                             "generate_profiles.py)")
    parser.add_argument("--zap_edges", type=int, default=0,
                        help="Leave out the first and last N channel indices "
                             "(1 = channels 0 and 335)")
    add_noise_flags(parser)
    return parser.parse_args()


if __name__ == "__main__":
    main()
