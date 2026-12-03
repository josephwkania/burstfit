"""Check injected bursts with software that shares no code with inject.py.

usage:
  python crosscheck.py run truth.jsonl --ids A-B --tmp DIR --out part.jsonl [--heimdall CMD...]
  python crosscheck.py report results.jsonl [more.jsonl ...] [--out report.md]

run makes each burst with inject.py (the injected 8-bit file, and the same burst alone, noise-free, as a 32-bit
filterbank of every m-th channel), checks it, writes one JSON line per burst and deletes the files:

1. Format, read with sigpyproc (independent of inject.py and of `your`): header fields against the receiver
   setup, and a block of data against the bytes on disk.
2. Dispersion, on the noise-free burst read with sigpyproc: each channel's centroid against the truth
   (arrival at fch1, component offsets weighted by their spectra, the dispersion delay, and the mean of the
   scattering tail), in samples; and a fit of centroid = a + b * nu**alpha, giving the dispersion index and DM.
3. Detection, with Heimdall (--heimdall: the command that runs it, e.g. a container wrapper and the binary)
   on the injected file, as GREENBURST runs it: the brightest candidate within 50 ms of the burst, its S/N, DM,
   time and boxcar, against the truth and the S/N inject.py measured.

Needs numpy, scipy and sigpyproc (>= 2.0, Python >= 3.12). report summarises results by receiver setup.
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from sigpyproc.readers import FilReader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import inject  # noqa: E402  (validation/equivalence/inject.py)

HEIMDALL_FLAGS = ["-nsamps_gulp", "524288", "-boxcar_max", "4096", "-cand_sep_dm_trial", "200",
                  "-rfi_no_broad", "-rfi_no_narrow"]  # as GREENBURST's stage_1.py


# ------------------------------------------------------------------------------------------- 1. format


def check_format(path, s):
    reader = FilReader(path)
    h = reader.header
    got = {"fch1": h.fch1, "foff": h.foff, "nchans": h.nchans, "tsamp": h.tsamp, "nbits": h.nbits}
    want = {"fch1": s["fch1"], "foff": s["foff"], "nchans": s["nchans"], "tsamp": s["tsamp"], "nbits": 8}
    bad = {k: [got[k], want[k]] for k in want if not math.isclose(got[k], want[k], rel_tol=1e-9)}
    # a block from the middle of the file, through sigpyproc and straight from the bytes
    start, n = int(h.nsamples) // 2, 16
    block = np.asarray(reader.read_block(start, n).data)
    offset = len(inject.header_bytes(path)) + start * h.nchans
    raw = np.fromfile(path, np.uint8, count=n * h.nchans, offset=offset).reshape(n, h.nchans).T
    return {"header_ok": not bad, "header_bad": bad, "data_ok": bool(np.array_equal(block, raw)),
            "nsamples": int(h.nsamples)}


# ------------------------------------------------------------------------------------------- 2. dispersion


def check_dispersion(model_path, rec, made, s):
    reader = FilReader(model_path)
    h = reader.header
    data = np.asarray(reader.read_block(0, int(h.nsamples)).data, dtype=float)  # (channels, samples)
    f = np.asarray(h.chan_freqs, dtype=float)
    tsamp, fch1, dm = s["tsamp"], s["fch1"], rec["dm"]
    flux = data.sum(axis=1)
    keep = flux > 1e-6 * flux.max()
    # sample j of the injected file covers [j, j + 1) * tsamp; the model starts at its first_sample
    times = (made["model"]["first_sample"] + np.arange(data.shape[1]) + 0.5) * tsamp
    centroid = (data * times).sum(axis=1)[keep] / flux[keep]
    f = f[keep]

    # expected: components weighted by their spectra (each profile has unit area), then the delay and the
    # mean of the scattering tail (the mean of a Gaussian convolved with an exponential is mu + tau)
    weights, offsets = [], []
    for c in rec["components"]:
        spec = (np.ones_like(f) if c["spec_peak_mhz"] is None
                else np.exp(-0.5 * ((f - c["spec_peak_mhz"]) / c["spec_sigma_mhz"]) ** 2))
        weights.append(c["rel_fluence"] * spec)
        offsets.append(c["t_ms"] * 1e-3)
    weights = np.array(weights)
    component_mean = (weights * np.array(offsets)[:, None]).sum(0) / weights.sum(0)
    tau = rec["tau_1ghz_ms"] * 1e-3 * (f / 1000.0) ** -4
    delay = inject.KDM * dm * (f**-2 - fch1**-2)
    expected = made["t_ref"] + component_mean + delay + tau
    residual = (centroid - expected) / tsamp

    out = {"disp_nchan": int(keep.sum()), "disp_max_abs_samples": float(np.abs(residual).max()),
           "disp_rms_samples": float(np.sqrt(np.mean(residual**2)))}
    # fits to the arrival at fch1 alone: index fixed at -2 (gives DM), and free
    arrival = centroid - component_mean - tau
    if keep.sum() >= 3:
        x = f**-2 - fch1**-2
        design = np.vstack([np.ones_like(x), x]).T
        (a, b), *_ = np.linalg.lstsq(design, arrival, rcond=None)
        out["disp_dm_fit_rel_err"] = float(b / inject.KDM / dm - 1)
        ghz = f / 1000.0
        best = None
        for alpha in np.linspace(-2.02, -1.98, 401):
            xx = ghz**alpha - (fch1 / 1000.0) ** alpha
            d2 = np.vstack([np.ones_like(xx), xx]).T
            coef, res, *_ = np.linalg.lstsq(d2, arrival, rcond=None)
            r = float(np.sum((d2 @ coef - arrival) ** 2))
            if best is None or r < best[0]:
                best = (r, alpha)
        out["disp_alpha_fit"] = float(best[1])
    return out


# ------------------------------------------------------------------------------------------- 3. detection


def read_cands(folder):
    rows = []
    for path in glob.glob(os.path.join(folder, "*.cand")):
        for line in open(path):
            parts = line.split()
            if len(parts) >= 9:
                rows.append({"snr": float(parts[0]), "sample": int(parts[1]), "time": float(parts[2]),
                             "filter": int(parts[3]), "dm_trial": int(parts[4]), "dm": float(parts[5]),
                             "members": int(parts[6])})
    return rows


def check_heimdall(path, rec, made, s, cmd, workdir):
    out_dir = os.path.join(workdir, f"hd_{rec['setup']}_{rec['i']:05d}")
    os.makedirs(out_dir, exist_ok=True)
    # an injected file holds 2 sweeps + 1.2 s, with the burst at sweep + 0.6 s at fch1. Heimdall finds a burst
    # only if its sweep fits in what is left after the longest searched delay, so search up to the DM whose
    # sweep is the burst's + 0.5 s (a few % above the true DM for long sweeps), from 0
    sweep = inject.sweep_s(s, rec["dm"])
    dm_hi = min(1.2 * s["dm"][1], rec["dm"] * (1 + 0.5 / sweep))
    # GREENBURST's boxcars go up to 4096 samples, longer than what is left of a short file after dedispersion
    # (Heimdall then reads out of bounds on the GPU); cap them at a quarter of it, a power of two
    left = made["nsamples"] - inject.sweep_s(s, dm_hi) / s["tsamp"]
    boxcar_max = int(min(4096, 2 ** math.floor(math.log2(max(left / 4, 1)))))
    flags = [x if x != "4096" else str(boxcar_max) for x in HEIMDALL_FLAGS]
    args = cmd + ["-f", path, "-dm", "0", f"{dm_hi:g}", "-output_dir", out_dir] + flags
    t0 = time.time()
    proc = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    res = {"hd_seconds": round(time.time() - t0, 1), "hd_returncode": proc.returncode, "hd_dm_hi": dm_hi,
           "hd_boxcar_max": boxcar_max}
    if proc.returncode != 0:
        res["hd_error"] = (proc.stderr or proc.stdout)[-400:]
        return res
    cands = read_cands(out_dir)
    t_true = made["t_ref"]  # first component's arrival at fch1
    near = [c for c in cands if abs(c["time"] - t_true) < 0.05]
    res["hd_ncands"] = len(cands)
    res["hd_ncands_far_snr8"] = sum(1 for c in cands if abs(c["time"] - t_true) >= 0.05 and c["snr"] >= 8)
    if not near:
        res["hd_found"] = False
        return res
    best = max(near, key=lambda c: c["snr"])
    res.update({"hd_found": True, "hd_snr": best["snr"], "hd_dm": best["dm"], "hd_filter": best["filter"],
                "hd_dt_samples": (best["time"] - t_true) / s["tsamp"],
                "hd_snr_ratio": best["snr"] / made["snr_measured"],
                "hd_dm_err": best["dm"] - rec["dm"],
                "hd_filter_minus_truth": best["filter"] - int(round(math.log2(made["width_box"])))})
    shutil.rmtree(out_dir, ignore_errors=True)
    return res


# ------------------------------------------------------------------------------------------- run, report


def run(a):
    recs = [json.loads(line) for line in open(a.truth) if line.strip()]
    os.makedirs(a.tmp, exist_ok=True)
    with open(a.out, "a") as fh:
        for k in inject.parse_ids(a.ids, len(recs)):
            rec = recs[k]
            s = inject.SETUPS[rec["setup"]]
            res = {"setup": rec["setup"], "i": rec["i"], "snr": rec["snr"], "dm": rec["dm"],
                   "ncomp": rec["ncomp"]}
            try:
                row, made = inject.make_one(rec, a.tmp, model_dir=a.tmp)
                res.update(snr_measured=made["snr_measured"], width_box=made["width_box"])
                res.update(check_format(row["fil"], s))
                res.update(check_dispersion(os.path.join(a.tmp, made["model"]["fil"]), rec, made, s))
                if a.heimdall:
                    made["nsamples"] = res["nsamples"]
                    res.update(check_heimdall(row["fil"], rec, made, s, a.heimdall.split(), a.tmp))
                for name in (row["fil"], os.path.join(a.tmp, made["model"]["fil"])):
                    os.remove(name)
            except Exception as e:  # record and go on
                res["error"] = f"{type(e).__name__}: {e}"[:400]
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"{rec['setup']} {rec['i']}: {'error' if 'error' in res else 'ok'}", flush=True)


def pct(x, q):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return float(np.percentile(x, q)) if len(x) else float("nan")


def report(a):
    rows = [json.loads(line) for p in a.results for line in open(p) if line.strip()]
    setups = sorted({r["setup"] for r in rows})
    lines = ["# Injection cross-check\n", f"{len(rows)} bursts; {sum('error' in r for r in rows)} errors.\n",
             "\n## Format and dispersion (sigpyproc)\n\n| setup | n | header ok | data ok | max abs centroid "
             "residual (samples) | rms | DM fit rel. err (max abs) | dispersion index (min, max) |\n"
             "|---|---|---|---|---|---|---|---|\n"]
    for s in setups:
        g = [r for r in rows if r["setup"] == s and "error" not in r]
        if not g:
            continue
        lines.append(f"| {s} | {len(g)} | {sum(r['header_ok'] for r in g)} | {sum(r['data_ok'] for r in g)} | "
                     f"{max(r['disp_max_abs_samples'] for r in g):.2e} | "
                     f"{pct([r['disp_rms_samples'] for r in g], 50):.1e} (median) | "
                     f"{max(abs(r.get('disp_dm_fit_rel_err', 0)) for r in g):.1e} | "
                     f"{min(r.get('disp_alpha_fit', -2) for r in g):.4f}, "
                     f"{max(r.get('disp_alpha_fit', -2) for r in g):.4f} |\n")
    lines.append("\n## Detection (Heimdall)\n\nFound: a candidate within 50 ms of the burst. S/N ratio: "
                 "Heimdall / inject.py's measured S/N. dt: Heimdall time minus the arrival at fch1, in samples. "
                 "Filter: Heimdall's log2 boxcar minus inject.py's.\n\n| setup | n | found (S/N >= 10) | found "
                 "(< 10) | S/N ratio median [10%, 90%] | median abs DM err | median abs dt | filter diff "
                 "median [min, max] | far candidates S/N >= 8 |\n|---|---|---|---|---|---|---|---|---|\n")
    for s in setups:
        g = [r for r in rows if r["setup"] == s and "hd_returncode" in r]
        if not g:
            continue
        hi = [r for r in g if r["snr_measured"] >= 10]
        lo = [r for r in g if r["snr_measured"] < 10]
        f = [r for r in g if r.get("hd_found")]
        fail = sum(r["hd_returncode"] != 0 for r in g)
        lines.append(
            f"| {s} | {len(g)}{f' ({fail} failed)' if fail else ''} | "
            f"{sum(bool(r.get('hd_found')) for r in hi)}/{len(hi)} | {sum(bool(r.get('hd_found')) for r in lo)}/{len(lo)} | "
            f"{pct([r['hd_snr_ratio'] for r in f], 50):.2f} [{pct([r['hd_snr_ratio'] for r in f], 10):.2f}, "
            f"{pct([r['hd_snr_ratio'] for r in f], 90):.2f}] | {pct([abs(r['hd_dm_err']) for r in f], 50):.2f} | "
            f"{pct([abs(r['hd_dt_samples']) for r in f], 50):.1f} | "
            f"{pct([r['hd_filter_minus_truth'] for r in f], 50):+.0f} "
            f"[{pct([r['hd_filter_minus_truth'] for r in f], 0):+.0f}, {pct([r['hd_filter_minus_truth'] for r in f], 100):+.0f}] | "
            f"{sum(r.get('hd_ncands_far_snr8', 0) for r in g)} |\n")
    errs = [r for r in rows if "error" in r or r.get("hd_returncode", 0) != 0]
    if errs:
        lines.append("\n## Errors\n\n" + "".join(
            f"- {r['setup']} {r['i']}: {r.get('error') or r.get('hd_error', '')[:200]}\n" for r in errs[:30]))
    text = "".join(lines)
    if a.out:
        open(a.out, "w").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("truth")
    r.add_argument("--ids")
    r.add_argument("--tmp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--heimdall", help="command that runs Heimdall, e.g. 'wrapper.sh /path/heimdall'")
    p = sub.add_parser("report")
    p.add_argument("results", nargs="+")
    p.add_argument("--out")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
