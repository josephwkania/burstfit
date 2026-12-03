"""Synthetic bursts with known parameters, for BurstFit accuracy and equivalence tests.

usage:
  python inject.py plan --setup NAME --n N [--seed S] [--noise noise.csv] [--start I0] > truth.jsonl
  python inject.py make truth.jsonl --out DIR [--ids A-B]   -> DIR/inj_<setup>_<i>.fil and DIR/batch.csv
  python inject.py setups                                   -> list the receiver setups

plan draws the burst parameters; it is cheap, and its output (truth.jsonl) is the record of what was injected.
make writes one 8-bit filterbank per burst. The file holds the noise (a segment of a real observation from
noise.csv, or simulated noise when no noise file is given) plus the burst, and enough data on both sides for
a full dispersion sweep. make also writes the batch CSV that run_batch.py reads (fil,t,dm,width,snr,on,fdecim).

Bursts:
  - 1 component (70%), 2 (20%) or 3 (10%), all at one DM, a few widths apart;
  - each component a Gaussian in time (sigma) convolved with a one-sided exponential (tau, scaling as nu^-4;
    40% unscattered), smeared within each channel by intra-channel dispersion;
  - each component's spectrum a Gaussian in frequency (70%) or flat (30%);
  - total strength set by the detection S/N: the noise-free burst dedispersed at its DM, summed over the band,
    with a 2 s running mean removed, and searched with boxcars of 1, 2, 4, ... 1024 samples, against the noise
    of the same series measured in the burst's own noise: for each boxcar, the robust sd of its running sums
    over the dedispersed, baseline-subtracted noise (as Heimdall measures it since 7987077). Boxcars that fit
    fewer than 32 times into the noise are not used. Channels are not assumed independent or white: in real
    GREENBURST data, and in simulated noise with intermittent RFI and impulses, they are neither, and the noise
    of a 32-sample boxcar is up to 5 times what independent white channels would give. made.jsonl records the
    measured noise (sigma_box) and the S/N the burst would have under that white-noise assumption (snr_white),
    which is how the first full run (before this change) labelled its bursts.
The candidate passed to the fitter looks like a detection: the DM rounded to a search grid, the best boxcar
width, the S/N, and a time within half a boxcar of the burst. The width column is Heimdall's: the log2 of the
boxcar in samples, which the GREENBURST batch files carry and fit_one.py passes on unchanged as a width in
samples (made.jsonl has the boxcar itself, width_box).

Truth conventions (match the fitter's outputs):
  - times are arrival times at the first channel's frequency (fch1), which is your's dedispersion reference;
  - tau is given at 1 GHz; equivalence.py converts it to the fit's reference frequency (tau_ref_mhz).

noise.csv columns: fil,t_start,t_stop (seconds from file start): stretches of real data without known sources.
Every file must have the setup's channels and sampling time. The setup is still needed for the DM range and the
channel decimation.

Generation runs once, in one environment; the fits being compared then read the same files.
"""
import argparse
import csv
import json
import math
import os
import struct
import sys
import zlib

import numpy as np
from scipy import special
from scipy.ndimage import uniform_filter1d

KDM = 4148.808  # dispersion constant, s MHz^2 cm^3 / pc
SQRT2 = math.sqrt(2.0)
WIDTHS = 2 ** np.arange(11)  # boxcars searched, in samples
BASELINE_S = 2.0  # running mean removed from the dedispersed series: Heimdall's default -baseline_length
MIN_BOXCARS = 32  # a boxcar's noise is measured only where the series is at least this many boxcars long

# Common receiver setups: fch1 (MHz, the first channel's centre), foff (MHz), nchans, tsamp (s); the DM range to
# draw from (sweeps kept to tens of seconds) and the channel decimation the fit uses (about 512 fitted channels).
SETUPS = {
    "greenburst_L": dict(desc="GBT L-band, GREENBURST: 960-1920 MHz, 4096 ch, 256 us",
                         fch1=1919.8828125, foff=-0.234375, nchans=4096, tsamp=256e-6, dm=(30, 2000), k=8),
    "gbt_350": dict(desc="GBT 350 MHz (GBNCC-like): 300-400 MHz, 4096 ch, 81.92 us",
                    fch1=399.98779296875, foff=-0.0244140625, nchans=4096, tsamp=81.92e-6, dm=(10, 400), k=8),
    "gbt_820": dict(desc="GBT 820 MHz: 720-920 MHz, 2048 ch, 81.92 us",
                    fch1=919.951171875, foff=-0.09765625, nchans=2048, tsamp=81.92e-6, dm=(10, 1000), k=4),
    "chime_like": dict(desc="CHIME-like: 400-800 MHz, 16384 ch, 983.04 us",
                       fch1=799.98779296875, foff=-0.0244140625, nchans=16384, tsamp=983.04e-6, dm=(30, 1000), k=32),
    "parkes_mb": dict(desc="Parkes multibeam-like: 1182-1582 MHz, 1024 ch, 64 us",
                      fch1=1581.8046875, foff=-0.390625, nchans=1024, tsamp=64e-6, dm=(30, 2000), k=2),
    "fast_L": dict(desc="FAST/Arecibo-like L-band: 1000-1500 MHz, 4096 ch, 98.304 us",
                   fch1=1499.93896484375, foff=-0.1220703125, nchans=4096, tsamp=98.304e-6, dm=(30, 2000), k=8),
    "meerkat_L": dict(desc="MeerKAT L-band-like: 856-1712 MHz, 1024 ch, 306.24 us",
                      fch1=1711.58203125, foff=-0.8359375, nchans=1024, tsamp=306.24e-6, dm=(30, 2000), k=2),
    "askap_like": dict(desc="ASKAP-like: 1152-1488 MHz, 336 ch, 1.265625 ms",
                       fch1=1487.5, foff=-1.0, nchans=336, tsamp=1.265625e-3, dm=(30, 2000), k=1),
    "gbt_C": dict(desc="GBT C-band: 4000-8000 MHz, 2048 ch, 64 us",
                  fch1=7999.0234375, foff=-1.953125, nchans=2048, tsamp=64e-6, dm=(30, 2000), k=4),
    "ugmrt_b4_asc": dict(desc="uGMRT band 4-like, ascending channel order: 550-750 MHz, 2048 ch, 81.92 us",
                         fch1=550.048828125, foff=0.09765625, nchans=2048, tsamp=81.92e-6, dm=(10, 500), k=4),
}


def chan_freqs(s):
    return s["fch1"] + s["foff"] * np.arange(s["nchans"])


def sweep_s(s, dm):
    f = chan_freqs(s)
    return KDM * dm * abs(1 / f.min() ** 2 - 1 / f.max() ** 2)


def loguniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


# ----------------------------------------------------------------------------------------------- plan


def read_noise(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append((r["fil"], float(r["t_start"]), float(r["t_stop"])))
    return rows


def plan_one(i, setup_name, seed, noise):
    s = SETUPS[setup_name]
    sid = zlib.crc32(setup_name.encode())  # independent draws for each setup
    rng = np.random.default_rng([seed, sid, i])
    f = chan_freqs(s)
    fmin, fmax, bw = f.min(), f.max(), abs(s["foff"]) * s["nchans"]
    tsamp_ms = s["tsamp"] * 1e3
    dm = loguniform(rng, *s["dm"])
    ncomp = int(rng.choice([1, 2, 3], p=[0.7, 0.2, 0.1]))
    # Scattering at 1 GHz; at most 20 ms at the bottom of the band, so the burst stays in the fit's 100 ms window.
    tau_cap = min(0.3, 20.0 * (fmin / 1000.0) ** 4)
    tau_1ghz = 0.0 if rng.uniform() < 0.4 else loguniform(rng, min(1e-3, tau_cap / 10), tau_cap)
    comps, t = [], 0.0
    for c in range(ncomp):
        sig = loguniform(rng, max(0.05, 0.5 * tsamp_ms), 4.0)
        if c:
            t += rng.uniform(2.5, 6.0) * max(sig, comps[-1]["sigma_ms"], tsamp_ms)
            if t > 30.0:  # keep the burst well inside the window
                break
        if rng.uniform() < 0.3:
            spec = dict(spec_peak_mhz=None, spec_sigma_mhz=None)
        else:
            spec = dict(spec_peak_mhz=float(rng.uniform(fmin - 0.1 * bw, fmax + 0.1 * bw)),
                        spec_sigma_mhz=loguniform(rng, 0.1 * bw, bw))
        comps.append(dict(t_ms=t, sigma_ms=sig, rel_fluence=1.0 if c == 0 else float(rng.uniform(0.3, 1.0)), **spec))
    snr = loguniform(rng, 8.0, 80.0)
    rec = dict(i=i, setup=setup_name, seed=seed, dm=dm, tau_1ghz_ms=tau_1ghz, snr=snr, ncomp=len(comps),
               components=comps)
    seg = 2 * sweep_s(s, dm) + 1.2
    if noise:
        ok = [n for n in noise if n[2] - n[1] >= seg]
        if not ok:
            raise SystemExit(f"no noise stretch is {seg:.1f} s long (burst {i}, DM {dm:.0f})")
        fil, a, b = ok[int(rng.integers(len(ok)))]
        rec["noise"] = dict(fil=fil, t_start=float(rng.uniform(a, b - seg)))
    else:
        rec["noise"] = dict(fil=None, seed=[seed, sid, i, 1])
    # what a search would report: DM on a grid, a jittered time (filled in at make time, in samples)
    step = max(0.1, 0.01 * dm)
    rec["dm_in"] = round(dm / step) * step if rng.uniform() < 0.5 else (math.floor(dm / step) + rng.uniform()) * step
    rec["t_jitter_frac"] = float(rng.uniform(-0.5, 0.5))
    rec["dither_seed"] = [seed, sid, i, 2]
    return rec


# ----------------------------------------------------------------------------------------------- make


def exgauss_cdf(t, sig, tau):
    """CDF of a Gaussian (sigma sig) convolved with a one-sided exponential (tau), in a form that does not
    overflow for tau << sig or for tau >> sig. t, sig, tau broadcast; tau = 0 is treated as tau = sig/1000."""
    tau = np.maximum(tau, sig * 1e-3)
    z = t / sig
    r = sig / tau
    x = (r - z) / SQRT2
    g = np.exp(-0.5 * z * z)
    with np.errstate(over="ignore", invalid="ignore"):
        pos = 0.5 * g * special.erfcx(np.maximum(x, 0))
        neg = np.exp(r * (0.5 * r - z)) - 0.5 * g * special.erfcx(np.maximum(-x, 0))
    return special.ndtr(z) - np.where(x >= 0, pos, neg)


def channel_profiles(f, fch1, tsamp, t_arr, sig, tau, smear, oversample=8, block=1024):
    """Per-channel sampled profiles, each with unit area (sum over samples = 1). Sample j covers
    [j, j+1) * tsamp from the file start.
    Returns the first sample index of each channel's profile and an (nchan, L) array."""
    nch = len(f)
    pre = 6 * sig + smear.max() / 2 + 2 * tsamp
    post = 6 * sig + 10 * tau.max() + smear.max() / 2 + 2 * tsamp
    L = int(math.ceil((pre + post) / tsamp)) + 1
    j0 = np.floor((t_arr - pre) / tsamp).astype(np.int64)
    m = (np.arange(oversample) + 0.5) / oversample
    out = np.empty((nch, L))
    for a in range(0, nch, block):
        b = min(nch, a + block)
        tt = ((j0[a:b, None, None] + np.arange(L)[None, :, None] + m[None, None, :]) * tsamp
              - t_arr[a:b, None, None])
        w = np.maximum(smear[a:b], tsamp / oversample)[:, None, None]
        ta = tau[a:b, None, None]
        # intra-channel smearing: a boxcar centred on the channel-centre arrival time
        pdf = (exgauss_cdf(tt + w / 2, sig, ta) - exgauss_cdf(tt - w / 2, sig, ta)) / w
        out[a:b] = pdf.mean(-1) * tsamp
    return j0, out


def sigproc_header(s, source="INJECTION", tstart=60000.0, nbits=8):
    def kw(k):
        return struct.pack("<i", len(k)) + k.encode()

    h = kw("HEADER_START")
    for k, v in (("source_name", source),):
        h += kw(k) + kw(v)
    for k, v in (("telescope_id", 0), ("machine_id", 0), ("data_type", 1), ("nchans", s["nchans"]),
                 ("nbits", nbits), ("nifs", 1), ("nbeams", 1), ("ibeam", 1)):
        h += kw(k) + struct.pack("<i", v)
    for k, v in (("fch1", s["fch1"]), ("foff", s["foff"]), ("tsamp", s["tsamp"]), ("tstart", tstart),
                 ("src_raj", 0.0), ("src_dej", 0.0), ("az_start", 0.0), ("za_start", 0.0)):
        h += kw(k) + struct.pack("<d", v)
    return h + kw("HEADER_END")


def header_bytes(path):
    with open(path, "rb") as fh:
        head = fh.read(65536)
    k = head.find(b"HEADER_END")
    if k < 0:
        raise SystemExit(f"{path}: no sigproc header")
    return head[: k + len("HEADER_END")]


def synth_noise(s, nsamp, seed, block=2048):
    """8-bit noise with a bandpass, dead edge channels, narrowband RFI channels and broadband impulses."""
    rng = np.random.default_rng(seed)
    nch = s["nchans"]
    x = (np.arange(nch) + 0.5) / nch
    mu = 30 + 70 * np.sin(np.pi * np.clip(x * 1.04 - 0.02, 0, 1)) ** 0.5
    mu *= 1 + 0.05 * np.convolve(rng.standard_normal(nch + 63), np.ones(64) / 8, "valid")[:nch]
    sd = mu / 5
    dead = (x < 0.02) | (x > 0.98)
    rfi = rng.uniform(size=nch) < 0.03
    sd[rfi] *= rng.uniform(3, 10, rfi.sum())
    inter = rng.uniform(size=nch) < 0.01
    data = np.empty((nsamp, nch), np.uint8)
    t_imp = np.flatnonzero(rng.uniform(size=nsamp) < 0.3 * s["tsamp"])  # 0.3 broadband impulses per second
    for a in range(0, nsamp, block):
        b = min(nsamp, a + block)
        d = rng.standard_normal((b - a, nch), dtype=np.float32) * sd + mu
        on = rng.uniform(size=nch) < 0.5
        d[:, inter & on] += 4 * sd[inter & on]
        for j in t_imp[(t_imp >= a) & (t_imp < b)]:
            d[j - a: j - a + 3] += rng.uniform(2, 8) * sd
        d[:, dead] = 0
        data[a:b] = np.clip(np.rint(d), 0, 255)
    return data


def dedisperse(data, med, good, shift):
    """Sum over the good channels of data - med, channel i read from sample k + shift[i] (shift >= 0)."""
    n = data.shape[0] - int(shift[good].max())
    ts = np.zeros(n)
    for i in np.flatnonzero(good):
        ts += data[shift[i]:shift[i] + n, i] - med[i]
    return ts


def detrend(ts, tsamp):
    """Remove a running mean of BASELINE_S, as a search does."""
    return ts - uniform_filter1d(ts, max(1, int(round(BASELINE_S / tsamp))), mode="nearest")


def boxcar_noise(ts):
    """Robust sd (1.4826 MAD) of the w-sample running sums of a noise series, for each of WIDTHS; nan for a
    boxcar that fits fewer than MIN_BOXCARS times into the series."""
    cs = np.concatenate([[0.0], np.cumsum(ts)])
    out = np.full(len(WIDTHS), np.nan)
    for k, w in enumerate(WIDTHS):
        if w * MIN_BOXCARS <= len(ts):
            b = cs[w:] - cs[:-w]
            v = 1.4826 * np.median(np.abs(b - np.median(b)))
            out[k] = v if v > 0 else np.nan
    return out


def make_one(rec, outdir, model_dir=None, model_chans=128):
    """Write one injected burst; return its batch.csv row and made.jsonl record.

    With model_dir, also write the burst alone, exactly as added to the data (before the 8-bit dithering)
    and without noise, as a 32-bit filterbank of every m-th channel (at most model_chans channels) covering
    samples lo..hi of the injected file: for checking the injection with independent software. The injected
    file does not change."""
    s = SETUPS[rec["setup"]]
    f = chan_freqs(s)
    fch1, tsamp, nch, dm = s["fch1"], s["tsamp"], s["nchans"], rec["dm"]
    sweep = sweep_s(s, dm)
    nsamp = int(math.ceil((2 * sweep + 1.2) / tsamp))
    t_ref = sweep + 0.6  # first component's arrival at fch1, seconds from the file start

    if rec["noise"]["fil"]:
        src = rec["noise"]["fil"]
        hdr = header_bytes(src)
        n0 = int(round(rec["noise"]["t_start"] / tsamp))
        mm = np.memmap(src, np.uint8, "r", offset=len(hdr))
        if mm.size // nch < n0 + nsamp:
            raise SystemExit(f"{src}: too short for burst {rec['i']}")
        noise = np.array(mm[n0 * nch:(n0 + nsamp) * nch]).reshape(nsamp, nch)
        del mm
    else:
        hdr = sigproc_header(s)
        noise = synth_noise(s, nsamp, rec["noise"]["seed"])

    # per-channel noise level from a subsample of rows
    rows = noise[:: max(1, nsamp // 4000)].astype(np.float32)
    med = np.median(rows, 0)
    sd = 1.4826 * np.median(np.abs(rows - med), 0)
    good = sd > 0

    delay = KDM * dm * (1 / f ** 2 - 1 / fch1 ** 2)  # relative to fch1, as your dedisperses
    smear = 2 * KDM * dm * abs(s["foff"]) / f ** 3
    tau = rec["tau_1ghz_ms"] * 1e-3 * (f / 1000.0) ** -4
    sig_parts = []
    for c in rec["components"]:
        if c["spec_peak_mhz"] is None:
            spec = np.ones(nch)
        else:
            spec = np.exp(-0.5 * ((f - c["spec_peak_mhz"]) / c["spec_sigma_mhz"]) ** 2)
        j0, prof = channel_profiles(f, fch1, tsamp, t_ref + c["t_ms"] * 1e-3 + delay, c["sigma_ms"] * 1e-3, tau,
                                    smear)
        sig_parts.append((j0, prof * (c["rel_fluence"] * spec)[:, None]))

    # the noise of each boxcar, measured in this noise, dedispersed at the burst's DM
    shift = np.rint(delay / tsamp).astype(np.int64)
    m0 = int(shift[good].min())  # ascending channel order gives negative delays relative to fch1
    sigma_box = boxcar_noise(detrend(dedisperse(noise, med, good, shift - m0), tsamp))

    # detection S/N of the noise-free burst at unit amplitude
    ts = np.zeros(nsamp + 64)
    for j0, prof in sig_parts:
        L = prof.shape[1]
        for i in np.flatnonzero(good):
            a = j0[i] - shift[i]
            if 0 <= a and a + L <= len(ts):
                ts[a:a + L] += prof[i]
    cs = np.concatenate([[0.0], np.cumsum(detrend(ts, tsamp))])
    noise_sum = math.sqrt(float((sd[good] ** 2).sum()))  # independent white channels: the old definition
    best, best_w, best_white = 0.0, 0, 0.0
    for k, w in enumerate(WIDTHS):
        peak = (cs[w:] - cs[:-w]).max()
        best_white = max(best_white, peak / (noise_sum * math.sqrt(w)))
        if np.isfinite(sigma_box[k]) and peak / sigma_box[k] > best:
            best, best_w = peak / sigma_box[k], int(w)
    if not best_w:
        raise SystemExit(f"burst {rec['i']}: no boxcar noise could be measured")
    amp = rec["snr"] / best

    # add the burst, with dithered rounding so weak signals are not lost to the 8-bit quantisation
    rng = np.random.default_rng(rec["dither_seed"])
    data = noise.astype(np.int16)
    lo = min(int(j0.min()) for j0, _ in sig_parts)
    hi = max(int(j0.max()) + p.shape[1] for j0, p in sig_parts)
    if lo < 0 or hi > nsamp:
        raise SystemExit(f"burst {rec['i']} does not fit in its segment")
    acc = np.zeros((hi - lo, nch))
    for j0, prof in sig_parts:
        L = prof.shape[1]
        for i in range(nch):
            acc[j0[i] - lo: j0[i] - lo + L, i] += prof[i]
    acc *= amp
    data[lo:hi] += np.floor(acc + rng.uniform(size=acc.shape)).astype(np.int16)
    model = None
    if model_dir:
        stride = max(1, math.ceil(nch / model_chans))
        sub_s = dict(s, fch1=float(f[0]), foff=s["foff"] * stride, nchans=len(f[::stride]))
        model_name = f"model_{rec['setup']}_{rec['i']:05d}.fil"
        with open(os.path.join(model_dir, model_name), "wb") as fh:
            fh.write(sigproc_header(sub_s, nbits=32))
            fh.write(acc[:, ::stride].astype(np.float32).tobytes())
        model = dict(fil=model_name, first_sample=lo, chan_stride=stride)
    data[:, ~good] = noise[:, ~good]  # leave dead channels as they were
    np.clip(data, 0, 255, out=data)

    # the S/N the burst reached in this noise: same boxcar, dedispersed at the true DM, at the burst's position
    series = detrend(dedisperse(data, med, good, shift - m0), tsamp)
    k_ref = int(t_ref / tsamp) + m0  # the burst's first sample at fch1, in the dedispersed series
    a0 = max(0, k_ref - 2 * best_w - 64)
    a1 = min(len(series), k_ref + 2 * best_w + 64 + int(30e-3 / tsamp))
    cs2 = np.concatenate([[0.0], np.cumsum(series[a0:a1])])
    snr_measured = float((cs2[best_w:] - cs2[:-best_w]).max() / sigma_box[int(math.log2(best_w))])

    name = f"inj_{rec['setup']}_{rec['i']:05d}.fil"
    path = os.path.join(outdir, name)
    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(data.astype(np.uint8).tobytes())
    tcand = t_ref + rec["t_jitter_frac"] * best_w * tsamp
    row = dict(fil=path, t=f"{tcand:.6f}", dm=f"{rec['dm_in']:.3f}", width=int(round(math.log2(best_w))), snr=f"{rec['snr']:.2f}", on=1,
               fdecim=s["k"])
    made = dict(i=rec["i"], fil=name, t_ref=t_ref, amp=amp, width_box=best_w, snr_measured=snr_measured,
                snr_white=float(amp * best_white), noise_sd_median=float(np.median(sd)),
                sigma_box=[float(v) if np.isfinite(v) else None for v in sigma_box])
    if model:
        made["model"] = model
    return row, made


# ----------------------------------------------------------------------------------------------- main


def parse_ids(spec, n):
    if not spec:
        return range(n)
    a, _, b = spec.partition("-")
    return range(int(a), min(n, int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--setup", required=True, choices=sorted(SETUPS))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--start", type=int, default=0, help="first burst number (to extend a plan)")
    p.add_argument("--noise")
    m = sub.add_parser("make")
    m.add_argument("truth")
    m.add_argument("--out", required=True)
    m.add_argument("--ids", help="A-B: line numbers in truth.jsonl (0-based, inclusive)")
    sub.add_parser("setups")
    a = ap.parse_args()

    if a.cmd == "setups":
        for k, s in SETUPS.items():
            print(f"{k:14s} {s['desc']}; DM {s['dm'][0]}-{s['dm'][1]}, fit decimation {s['k']}")
    elif a.cmd == "plan":
        noise = read_noise(a.noise) if a.noise else None
        for i in range(a.start, a.start + a.n):
            print(json.dumps(plan_one(i, a.setup, a.seed, noise)))
    else:
        recs = [json.loads(line) for line in open(a.truth) if line.strip()]
        ids = parse_ids(a.ids, len(recs))
        os.makedirs(a.out, exist_ok=True)
        new = not os.path.exists(os.path.join(a.out, "batch.csv"))
        with open(os.path.join(a.out, "batch.csv"), "a", newline="") as fb, \
                open(os.path.join(a.out, "made.jsonl"), "a") as fm:
            w = csv.DictWriter(fb, ["fil", "t", "dm", "width", "snr", "on", "fdecim"])
            if new:
                w.writeheader()
            for k in ids:
                row, made = make_one(recs[k], a.out)
                w.writerow(row)
                fm.write(json.dumps(made) + "\n")
                fb.flush()
                fm.flush()
                print(f"made {made['fil']}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
