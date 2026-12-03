"""Statistical equivalence of BurstFit versions: real pulses (new vs old, against a noise floor) and injected
bursts (each version vs the truth).

usage:
  python equivalence.py real --ref OLD --new NEW [--floor FLOOR] [--block-s 30] [--margins m.json] [--out r.md]
  python equivalence.py inj  --truth T.jsonl.. --made M.jsonl.. --ref OLD.. --new NEW.. [--floor FLOOR..] ...
OLD, NEW and FLOOR are run_batch.py outputs: .jsonl files, or directories of part_*.jsonl files. For
injections each may be given several times (one per set), so that one report covers every set.

FLOOR is the old version run again with only floating-point noise changed (production env with AVX-512 off).
It shows how far fits move for no real reason. A perturbation of a chaotic fit moves some fits to worse
optima and others to better ones, and in small samples that can look like a loss of accuracy; the floor
measures how much. Every test is also applied to the floor itself (calibration): a test the floor fails is
too strict for the sample, and its margin needs to change.

Injections, the decision. Each version is scored against the known parameters: fit success, component count,
and the median errors in DM, arrival time (samples), width and scattering (|ln(fit/true)|). For each, how much
worse than old a run is: for rates, old - run; for errors, run/old - 1. The new version passes when its
excess over old is at most the floor's excess plus the margin, at 95% (paired bootstrap over all bursts of all
sets together). Without a floor run, the excess itself must be within the margin.
Information, not tested:
  - the same by set (receiver setup, with real or simulated noise). Each set has a few hundred bursts, too
    few for a test with these margins; a set whose 95% bound exceeds the margin is marked, for a closer look.
  - paired by burst: for each error, how many bursts got worse and how many better than old, with an exact
    sign test, for new, for the floor, and new against the floor directly. This has much more power than
    comparing medians and shows whether a difference in one set is real. The same for component counts.
  - the bias and the fitter's error bars (pulls). BurstFit's errors are often far too small (a fit at a bound
    reports an error of 0), in old and new alike.

Real pulses. The decision is the shift tests: statistics that should be about 0 (a change in failure rate, in
the fractions of 1-, 2- and 3-component fits, a median shift). A test passes when its 90% confidence interval
lies inside +-margin (two one-sided tests at 5%). The scatter statistics (median |shift|, the fraction of
pulses that moved by more than 3 sigma or a factor of 2, the fraction that changed component count) measure
how much a version moves the fits, not whether it is accurate: they are reported for new and the floor, with
new/floor and its 95% interval. Confidence intervals come from a block bootstrap: pulses are grouped by file
and --block-s seconds, since neighbouring pulses share RFI and conditions.

Pulse status: error (the fit raised), nan (non-finite reduced chi-squared), degenerate (brightest component's
DM more than max(5, 10%) from the candidate DM), else ok. Shifts are for the brightest component (largest
fluence): DM in units of the old fit's DM error, scattering and width as ln(new/old), since their fitted errors
are often far too small to be a scale.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MARGINS = {
    # real pulses, shift tests (+-margin)
    "fail_rate": 0.01, "degenerate_rate": 0.01, "ncomp_frac": 0.03, "median_log_chi2_ratio": 0.01,
    "median_z_dm": 0.1, "median_log_tau_ratio": 0.05, "median_log_width_ratio": 0.05,
    # injections, beyond the floor: rates ((ref - new) - (ref - floor) <= margin) and median errors
    # ((new - floor) / ref <= margin)
    "inj_success": 0.01, "inj_ncomp_correct": 0.03, "inj_error_ratio": 0.1,
}
STATUS = ("ok", "error", "nan", "degenerate")


# ------------------------------------------------------------------------------------------- loading


def load(paths):
    """Rows of one run, keyed by (file name, candidate time), from .jsonl files or directories of them."""
    files = []
    for path in [paths] if isinstance(paths, str) else paths:
        found = sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else [path]
        if not found:
            raise SystemExit(f"no .jsonl in {path}")
        files += found
    out = {}
    for f in files:
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[(os.path.basename(r["fil"]), round(r["tcand"], 4))] = r
    return out


def bright(r):
    return max(r["components"], key=lambda c: c["fluence_au"])


def status(r):
    if "error" in r:
        return "error"
    if not (isinstance(r.get("redchisq"), float) and math.isfinite(r["redchisq"])):
        return "nan"
    dm_in = r["dm_in"]
    if abs(bright(r)["dm"] - dm_in) > max(5.0, 0.1 * dm_in):
        return "degenerate"
    return "ok"


def lratio(a, b):
    return math.log(a / b) if a > 0 and b > 0 else np.nan


def z(new, ref, key, err):
    e = ref[err]
    if not (e and math.isfinite(e) and e > 0):
        return np.nan
    return (new[key] - ref[key]) / e


# ------------------------------------------------------------------------------------------- statistics


def block_index(keys, block_s):
    ids = {}
    return np.array([ids.setdefault((k[0], math.floor(k[1] / block_s)), len(ids)) for k in keys])


def bootstrap(blocks, nboot, seed):
    """Yield row-index arrays: blocks resampled with replacement."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(blocks == b) for b in range(blocks.max() + 1)]
    for _ in range(nboot):
        pick = rng.integers(len(members), size=len(members))
        yield np.concatenate([members[b] for b in pick])


def nanmedian(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def nanfrac(x, cond):
    x = x[np.isfinite(x)]
    return float(np.mean(cond(x))) if len(x) else np.nan


def pct(v, p):
    v = np.asarray(v, float)
    return float(np.nanpercentile(v, p)) if np.isfinite(v).any() else np.nan


def sign_test(k, n):
    """Two-sided exact binomial (sign) test of k successes in n trials at p = 1/2."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(a, b):
    """Compare per-burst errors b against a where both are defined: (n, unchanged, worse, better, p, median
    change of the bursts that changed). Changes below 1e-9 relative count as unchanged."""
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = b - a
    tol = 1e-9 * (np.abs(a) + np.abs(b))
    worse, better = int(np.sum(d > tol)), int(np.sum(d < -tol))
    changed = np.abs(d) > tol
    return (int(m.sum()), int(m.sum()) - worse - better, worse, better, sign_test(worse, worse + better),
            float(np.median(d[changed])) if changed.any() else np.nan)


def paths(p):
    return " ".join(f"`{x}`" for x in p) if p else "none"


def yesno(ok):
    return "" if ok is None else ("yes" if ok else "**no**")


def fnum(v, spec):
    return "–" if v is None or not math.isfinite(v) else format(v, spec)


# ------------------------------------------------------------------------------------------- real pulses


def real_columns(ref, run, keys):
    """Per-pulse arrays comparing run with ref, over keys."""
    col = {k: [] for k in ("st_ref", "st_run", "nc_ref", "nc_run", "lchi", "zdm", "ltau", "lwid")}
    for k in keys:
        a, b = ref[k], run[k]
        sa, sb = status(a), status(b)
        col["st_ref"].append(sa)
        col["st_run"].append(sb)
        col["nc_ref"].append(a.get("ncomp", 0) if sa == "ok" else 0)
        col["nc_run"].append(b.get("ncomp", 0) if sb == "ok" else 0)
        if sa == sb == "ok":
            ba, bb = bright(a), bright(b)
            col["lchi"].append(math.log(b["redchisq"] / a["redchisq"]) if a["redchisq"] > 0 < b["redchisq"] else np.nan)
            col["zdm"].append(z(bb, ba, "dm", "dm_err"))
            col["ltau"].append(lratio(bb["tau_ms"], ba["tau_ms"]))
            col["lwid"].append(lratio(bb["width_ms"], ba["width_ms"]))
        else:
            for c in ("lchi", "zdm", "ltau", "lwid"):
                col[c].append(np.nan)
    return {k: np.array(v, dtype=object if k.startswith("st") else float) for k, v in col.items()}


def real_stats(c, idx=None):
    if idx is not None:
        c = {k: v[idx] for k, v in c.items()}
    st_ref, st_run = c["st_ref"], c["st_run"]
    fail_ref, fail_run = np.isin(st_ref, ("error", "nan")), np.isin(st_run, ("error", "nan"))
    ok_both = (st_ref == "ok") & (st_run == "ok")
    s = {
        "fail_rate": fail_run.mean() - fail_ref.mean(),
        "degenerate_rate": (st_run == "degenerate").mean() - (st_ref == "degenerate").mean(),
        "median_log_chi2_ratio": nanmedian(c["lchi"]),
        "median_z_dm": nanmedian(c["zdm"]), "median_log_tau_ratio": nanmedian(c["ltau"]),
        "median_log_width_ratio": nanmedian(c["lwid"]),
        "ncomp_changed": float(np.mean(c["nc_ref"][ok_both] != c["nc_run"][ok_both])) if ok_both.any() else np.nan,
        "median_abs_log_chi2_ratio": nanmedian(np.abs(c["lchi"])),
        "median_abs_z_dm": nanmedian(np.abs(c["zdm"])), "frac_abs_z_dm_gt3": nanfrac(c["zdm"], lambda x: abs(x) > 3),
        "median_abs_log_tau_ratio": nanmedian(np.abs(c["ltau"])),
        "frac_tau_factor2": nanfrac(c["ltau"], lambda x: abs(x) > math.log(2)),
        "median_abs_log_width_ratio": nanmedian(np.abs(c["lwid"])),
        "frac_width_factor2": nanfrac(c["lwid"], lambda x: abs(x) > math.log(2)),
    }
    for n in (1, 2, 3):
        okr, okn = st_ref == "ok", st_run == "ok"
        fr = np.mean(c["nc_ref"][okr] == n) if okr.any() else np.nan
        fn = np.mean(c["nc_run"][okn] == n) if okn.any() else np.nan
        s[f"ncomp_frac_{n}"] = fn - fr
    return s


SHIFT = ["fail_rate", "degenerate_rate", "ncomp_frac_1", "ncomp_frac_2", "ncomp_frac_3", "median_log_chi2_ratio",
         "median_z_dm", "median_log_tau_ratio", "median_log_width_ratio"]
SCATTER = ["median_abs_log_chi2_ratio", "median_abs_z_dm", "frac_abs_z_dm_gt3", "median_abs_log_tau_ratio",
           "frac_tau_factor2", "median_abs_log_width_ratio", "frac_width_factor2", "ncomp_changed"]


def margin_for(name, m):
    return m["ncomp_frac"] if name.startswith("ncomp_frac_") else m[name]


def run_real(a, m):
    ref, new = load(a.ref), load(a.new)
    floor = load(a.floor) if a.floor else None
    keys = sorted(set(ref) & set(new) & (set(floor) if floor else set(ref)))
    missing = {n: len(set(ref) - set(d)) for n, d in (("new", new), ("floor", floor or ref))}
    cols = {"new": real_columns(ref, new, keys)}
    if floor:
        cols["floor"] = real_columns(ref, floor, keys)
    blocks = block_index(keys, a.block_s)
    point = {k: real_stats(c) for k, c in cols.items()}
    boots = {k: {s: [] for s in point["new"]} for k in cols}
    for idx in bootstrap(blocks, a.nboot, a.seed):
        for k, c in cols.items():
            for s, v in real_stats(c, idx).items():
                boots[k][s].append(v)
    boots = {k: {s: np.array(v, float) for s, v in d.items()} for k, d in boots.items()}

    shift, allpass, floor_fails = [], True, []
    for s in SHIFT:
        mg = margin_for(s, m)
        row = [s, mg]
        for k in ("new", "floor"):
            if k not in cols:
                row += [np.nan, np.nan, np.nan, None]
                continue
            lo, hi = pct(boots[k][s], 5), pct(boots[k][s], 95)
            ok = -mg <= lo and hi <= mg
            row += [point[k][s], lo, hi, ok]
            if k == "new":
                allpass &= ok
            elif not ok:
                floor_fails.append(s)
        shift.append(row)
    scatter = []
    for s in SCATTER:
        if "floor" in cols:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(boots["floor"][s] > 0, boots["new"][s] / boots["floor"][s], np.nan)
            pf = point["floor"][s]
            scatter.append((s, point["new"][s], pf, point["new"][s] / pf if pf > 0 else np.nan,
                            pct(ratio, 2.5), pct(ratio, 97.5)))
        else:
            scatter.append((s, point["new"][s], np.nan, np.nan, np.nan, np.nan))

    nst = lambda c, col: {st: int(np.sum(c[col] == st)) for st in STATUS}
    calib = ("" if "floor" not in cols else
             f"\nCalibration: the floor passes {len(SHIFT) - len(floor_fails)} of {len(SHIFT)} shift tests"
             + (f" (fails {', '.join(floor_fails)}: those margins are too strict for this sample)" if floor_fails else "")
             + ".\n")
    lines = ["# Equivalence, real pulses\n",
             f"- ref {paths(a.ref)}\n- new {paths(a.new)}\n- floor {paths(a.floor)}\n",
             f"- pulses compared: {len(keys)}; missing from new {missing['new']}, from floor {missing['floor']}; "
             f"{blocks.max() + 1} blocks of {a.block_s} s; {a.nboot} bootstrap resamples"
             + (" (**too few blocks for the bootstrap: the intervals are not meaningful**)" if blocks.max() < 19 else "")
             + "\n",
             f"- status counts: ref {nst(cols['new'], 'st_ref')}, new {nst(cols['new'], 'st_run')}"
             + (f", floor {nst(cols['floor'], 'st_run')}" if "floor" in cols else "") + "\n",
             f"\n**Overall (shift tests): {'PASS' if allpass else 'FAIL'}**\n", calib,
             "\n## Shift tests\n\nPass when the 90% interval lies inside ±margin. The floor columns apply the same "
             "test to the floor run, as a calibration.\n\n| statistic | margin | new vs ref | 90% interval | pass | "
             "floor vs ref | 90% interval | floor passes |\n|---|---|---|---|---|---|---|---|\n"]
    for s, mg, vn, lon, hin, okn, vf, lof, hif, okf in shift:
        lines.append(f"| {s} | ±{mg} | {vn:+.4f} | [{lon:+.4f}, {hin:+.4f}] | {yesno(okn)} | {fnum(vf, '+.4f')} | "
                     + (f"[{lof:+.4f}, {hif:+.4f}]" if okf is not None else "–") + f" | {yesno(okf)} |\n")
    lines.append("\n## How far fits move (information)\n\nNew and the floor against ref, and new/floor with its 95% "
                 "interval. A ratio above 1 means new moves fits more than floating-point noise alone does. "
                 "This is not a measure of accuracy, which the injections test: a version that changes both the "
                 "libraries and the algorithm stacks two perturbations, and moves chaotic fits (multi-component, "
                 "scattering at a bound) further even where it is as accurate. DM shifts are in units of the old "
                 "fit's error, which is several times too small.\n\n| statistic | new | floor | new/floor | 95% "
                 "interval |\n|---|---|---|---|---|\n")
    for s, vn, vf, r, lo, hi in scatter:
        lines.append(f"| {s} | {vn:.4f} | {fnum(vf, '.4f')} | {fnum(r, '.2f')} | "
                     f"[{fnum(lo, '.2f')}, {fnum(hi, '.2f')}] |\n")
    summary = {"pass": bool(allpass), "floor_fails": floor_fails,
               "shift": [(r[0], r[2], r[5], r[3:5], r[7:9], r[9]) for r in shift], "scatter": scatter}
    return "".join(lines), summary


# ------------------------------------------------------------------------------------------- injections


def inj_truth(truth_paths, made_paths):
    truth = {}
    for p in truth_paths:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                truth[(r["setup"], r["i"])] = r
    out = {}
    for p in made_paths:
        for line in open(p):
            if line.strip():
                m = json.loads(line)
                setup = m["fil"][4:].rsplit("_", 1)[0]
                out[m["fil"]] = dict(truth[(setup, m["i"])], **m)
    return out


def group_of(t):
    return t["setup"] + (" (real noise)" if t.get("noise", {}).get("fil") else "")


def score(t, r):
    """One burst: status, component count right, errors against the truth (nan where not defined).
    Errors are for the brightest fitted component, matched to the nearest true component in time."""
    st = status(r) if r is not None else "error"
    keys = ("dm_err", "t_err", "wid_lerr", "tau_lerr", "dm_rel", "wid_rel", "tau_rel", "pdm", "pt", "pwid", "ptau")
    res = dict({"status": st, "ncomp_ok": False}, **{k: np.nan for k in keys})
    if st != "ok":
        return res
    s_ms = t["tsamp_ms"]
    res["ncomp_ok"] = r["ncomp"] == t["ncomp"]
    b = bright(r)
    res["dm_err"] = abs(b["dm"] - t["dm"])
    res["dm_rel"] = (b["dm"] - t["dm"]) / t["dm"]
    if b["dm_err"] > 0:
        res["pdm"] = (b["dm"] - t["dm"]) / b["dm_err"]
    tt = [t["t_ref"] + c["t_ms"] * 1e-3 for c in t["components"]]
    j = min(range(len(tt)), key=lambda j: abs(tt[j] - b["t_s"]))
    tc = t["components"][j]
    dt_ms = (b["t_s"] - tt[j]) * 1e3
    res["t_err"] = abs(dt_ms) / s_ms
    if b["t_err_ms"] > 0:
        res["pt"] = dt_ms / b["t_err_ms"]
    if b["width_ms"] > 0:
        res["wid_lerr"] = abs(math.log(b["width_ms"] / tc["sigma_ms"]))
    res["wid_rel"] = b["width_ms"] / tc["sigma_ms"] - 1
    if b["width_err_ms"] > 0:
        res["pwid"] = (b["width_ms"] - tc["sigma_ms"]) / b["width_err_ms"]
    tau_true = t["tau_1ghz_ms"] * (b["tau_ref_mhz"] / 1000.0) ** -4
    if tau_true >= 0.5 * s_ms:  # scattering the data can resolve
        if b["tau_ms"] > 0:
            res["tau_lerr"] = abs(math.log(b["tau_ms"] / tau_true))
        res["tau_rel"] = b["tau_ms"] / tau_true - 1
        if b["tau_err_ms"] > 0:
            res["ptau"] = (b["tau_ms"] - tau_true) / b["tau_err_ms"]
    return res


ERRS = [("dm_err", "median |DM error| (pc cm^-3)"), ("t_err", "median |time error| (samples)"),
        ("wid_lerr", "median |ln(width fit/true)|"), ("tau_lerr", "median |ln(tau fit/true)|, resolvable tau")]
TESTS = [("success", "rate", "inj_success"), ("ncomp_correct", "rate", "inj_ncomp_correct")] + \
        [(k, "error", "inj_error_ratio") for k, _ in ERRS]
SHORT = {"success": "success", "ncomp_correct": "ncomp right", "dm_err": "DM err", "t_err": "t err",
         "wid_lerr": "width err", "tau_lerr": "tau err"}


def test_stats(S, idx=None):
    """The tested statistics of one run, over the bursts idx."""
    pick = (lambda v: v) if idx is None else (lambda v: v[idx])
    out = {"success": float(np.mean(pick(S["status"]) == "ok")), "ncomp_correct": float(np.mean(pick(S["ncomp_ok"])))}
    for k, _ in ERRS:
        out[k] = nanmedian(pick(S[k]))
    return out


def inj_stats(S, idx=None):
    if idx is not None:
        S = {k: v[idx] for k, v in S.items()}
    rs = lambda x: 1.4826 * nanmedian(np.abs(x - nanmedian(x)))
    out = test_stats(S)
    for k in ("dm_rel", "wid_rel", "tau_rel"):
        out["median_" + k] = nanmedian(S[k])
    for p in ("dm", "t", "wid", "tau"):
        out[f"median_pull_{p}"] = nanmedian(S["p" + p])
        out[f"pull_spread_{p}"] = rs(S["p" + p])
        out[f"within3_{p}"] = nanfrac(S["p" + p], lambda x: abs(x) < 3)
    return out


def worse_by(kind, ref, run):
    """How much worse run is than ref: for rates the drop, for errors run/ref - 1."""
    if kind == "rate":
        return ref - run
    return run / ref - 1 if ref > 0 else np.nan


def excess(cols, rows, nboot, seed):
    """Point estimates and paired-bootstrap samples, over the bursts rows, of how much worse each run is than
    ref: {run: {test: (point, samples)}}."""
    runs = [k for k in cols if k != "ref"]
    pr = test_stats(cols["ref"], rows)
    out = {k: {t: [worse_by(kind, pr[t], test_stats(cols[k], rows)[t]), []] for t, kind, _ in TESTS} for k in runs}
    for idx in bootstrap(np.arange(len(rows)), nboot, seed):
        sel = rows[idx]
        sr = test_stats(cols["ref"], sel)
        for k in runs:
            sk = test_stats(cols[k], sel)
            for t, kind, _ in TESTS:
                out[k][t][1].append(worse_by(kind, sr[t], sk[t]))
    return {k: {t: (p, np.array(v, float)) for t, (p, v) in d.items()} for k, d in out.items()}


def fexcess(kind, v):
    return fnum(100 * v, "+.1f") + ("%" if math.isfinite(v) else "") if kind == "error" else fnum(v, "+.3f")


def fmargin(kind, mg):
    return f"{100 * mg:g}%" if kind == "error" else f"{mg}"


def run_inj(a, m):
    from inject import SETUPS  # the truth file names the setup; its sampling time is needed
    truth = inj_truth(a.truth, a.made)
    for t in truth.values():
        t["tsamp_ms"] = SETUPS[t["setup"]]["tsamp"] * 1e3
    runs = {"ref": a.ref, "new": a.new}
    if a.floor:
        runs["floor"] = a.floor
    loaded = {k: {key[0]: r for key, r in load(p).items()} for k, p in runs.items()}
    names = sorted(n for n in truth if all(n in d for d in loaded.values()))
    cols = {k: columns(truth, d, names) for k, d in loaded.items()}
    point = {k: inj_stats(c) for k, c in cols.items()}
    has_floor = "floor" in cols
    everything = np.arange(len(names))
    ex = excess(cols, everything, a.nboot, a.seed)

    allpass, rows, floor_fails = True, [], []
    for t, kind, mk in TESTS:
        mg = m[mk]
        pn, bn = ex["new"][t]
        hn = pct(bn, 95)
        if has_floor:
            pf, bf = ex["floor"][t]
            hf, hd = pct(bf, 95), pct(bn - bf, 95)
            ok = hd <= mg if math.isfinite(hd) else None
            if not (hf <= mg):
                floor_fails.append(t)
        else:
            pf = hf = hd = np.nan
            ok = hn <= mg if math.isfinite(hn) else None
        allpass &= bool(ok)
        rows.append((t, kind, mg, point["ref"][t], point["new"][t], point.get("floor", {}).get(t, np.nan),
                     pn, hn, pf, hf, hd, ok))

    nmiss = len(truth) - len(names)
    groups = np.array([group_of(truth[n]) for n in names])
    gnames = sorted(set(groups))
    test = "new's excess over the floor's" if has_floor else "new's excess (no floor run)"
    lines = ["# Accuracy on injected bursts\n",
             f"- truth {paths(a.truth)}: {len(truth)} bursts in {len(gnames)} sets, "
             f"{len(names)} with results from every run ({nmiss} missing)\n",
             f"- ref {paths(a.ref)}\n- new {paths(a.new)}\n- floor {paths(a.floor)}\n",
             "\nA failed fit counts as a wrong component count. Errors are medians over successful fits, for the "
             "brightest fitted component against the nearest true component. *Worse by*: for rates, how much lower "
             "than ref; for errors, run/ref - 1. The test: the 95% bound (paired bootstrap over all bursts) of "
             f"{test}, against the margin.\n",
             f"\n**Overall (new not worse than ref{' beyond the floor' if has_floor else ''}): "
             f"{'PASS' if allpass else 'FAIL'}**\n"]
    if has_floor:
        lines.append(f"\nCalibration: the floor itself is within the margins (95% bound of its own excess over ref) "
                     f"on {len(TESTS) - len(floor_fails)} of {len(TESTS)} statistics"
                     + (f"; not on {', '.join(floor_fails)}" if floor_fails else "") + ".\n")
    lines.append("\n| statistic | ref | new | floor | new worse by | 95% bound | floor worse by | 95% bound | "
                 "new − floor, 95% bound | margin | pass |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for t, kind, mg, r, n, f, pn, hn, pf, hf, hd, ok in rows:
        lines.append(f"| {t} | {r:.4g} | {n:.4g} | {fnum(f, '.4g')} | {fexcess(kind, pn)} | {fexcess(kind, hn)} | "
                     f"{fexcess(kind, pf)} | {fexcess(kind, hf)} | {fexcess(kind, hd)} | {fmargin(kind, mg)} | "
                     f"{yesno(ok)} |\n")

    # by set
    lines.append("\n## By set (information)\n\nHow much worse than ref, new / floor. Each set has a few hundred "
                 "bursts, too few for a test at these margins. † marks a 95% bound of new − floor (or of new alone, "
                 "without a floor) above the margin: worth a closer look with the paired table below, not a "
                 "failure.\n\n| set | n | " + " | ".join(SHORT[t] for t, _, _ in TESTS) + " |\n|---|---|"
                 + "---|" * len(TESTS) + "\n")
    by_set = {}
    for gi, g in enumerate(gnames):
        sel = np.flatnonzero(groups == g)
        eg = excess(cols, sel, a.nboot, a.seed + 1 + gi)
        cells = []
        for t, kind, mk in TESTS:
            pn, bn = eg["new"][t]
            if has_floor:
                pf, bf = eg["floor"][t]
                hd = pct(bn - bf, 95)
                cell = f"{fexcess(kind, pn)} / {fexcess(kind, pf)}"
            else:
                pf, hd = np.nan, pct(bn, 95)
                cell = fexcess(kind, pn)
            flag = math.isfinite(hd) and hd > m[mk]
            cells.append(cell + (" †" if flag else ""))
            by_set.setdefault(g, {})[t] = (pn, pf, hd, flag)
        lines.append(f"| {g} | {len(sel)} | " + " | ".join(cells) + " |\n")

    # paired by burst
    comps = [("new", "ref"), ("floor", "ref"), ("new", "floor")] if has_floor else [("new", "ref")]
    lines.append("\n## Paired by burst (information)\n\nFor each error, the bursts where both runs fitted: how many "
                 "got worse and how many better, an exact sign test of the two (p), and the median change of those "
                 "that changed. A perturbation alone makes some fits worse and some better in equal numbers; the "
                 "floor row shows how far that goes. New − floor compares new with the floor directly.\n\n"
                 "| error | comparison | n | unchanged | worse | better | p | median change |\n"
                 "|---|---|---|---|---|---|---|---|\n")
    paired_all = {}
    for k, _ in ERRS:
        for x, y in comps:
            res = paired(cols[y][k], cols[x][k])
            paired_all[f"{k}:{x}-{y}"] = res
            n, same, w, b, p, med = res
            lines.append(f"| {k} | {x} vs {y} | {n} | {same} | {w} | {b} | {p:.2g} | {fnum(med, '+.3g')} |\n")
    lines.append("\nBy set: worse:better (p), new vs ref" + (" | floor vs ref" if has_floor else "")
                 + ".\n\n| set | " + " | ".join(SHORT[k] for k, _ in ERRS) + " |\n|---|" + "---|" * len(ERRS) + "\n")
    for g in gnames:
        sel = groups == g
        cells = []
        for k, _ in ERRS:
            parts = []
            for x in ["new"] + (["floor"] if has_floor else []):
                n, same, w, b, p, med = paired(cols["ref"][k][sel], cols[x][k][sel])
                parts.append(f"{w}:{b} ({p:.2g})" if n else "–")
            cells.append(" \\| ".join(parts))
        lines.append(f"| {g} | " + " | ".join(cells) + " |\n")

    lines.append("\n## Component count, paired by burst (information)\n\nBursts whose count went from right to wrong "
                 "and from wrong to right against ref, a sign test of the two (p), and bursts whose count changed at "
                 "all. The floor shows what floating-point noise alone does.\n\n| run | right → wrong | wrong → right | "
                 "p | count changed |\n|---|---|---|---|---|\n")
    nc = {k: np.array([(r.get("ncomp") if status(r) == "ok" else 0) for r in (loaded[k][n] for n in names)])
          for k in cols}
    for k in [k for k in cols if k != "ref"]:
        lost = int(np.sum(cols["ref"]["ncomp_ok"].astype(bool) & ~cols[k]["ncomp_ok"].astype(bool)))
        gain = int(np.sum(~cols["ref"]["ncomp_ok"].astype(bool) & cols[k]["ncomp_ok"].astype(bool)))
        lines.append(f"| {k} | {lost} | {gain} | {sign_test(lost, lost + gain):.2f} | "
                     f"{np.mean(nc[k] != nc['ref']):.3f} |\n")

    lines.append("\n## By setup and S/N (ref → new)\n\n| set | S/N | n | success | ncomp right | |DM err| | "
                 "|t err| (samp) | width ln-err | tau ln-err |\n|---|---|---|---|---|---|---|---|---|\n")
    snr = np.array([truth[n]["snr"] for n in names])
    for g in gnames:
        for lo, hi in ((8, 15), (15, 30), (30, 81)):
            idx = np.flatnonzero((groups == g) & (snr >= lo) & (snr < hi))
            if not len(idx):
                continue
            r, n = test_stats(cols["ref"], idx), test_stats(cols["new"], idx)
            f2 = lambda k: f"{fnum(r[k], '.3g')} → {fnum(n[k], '.3g')}"
            lines.append(f"| {g} | {lo}-{hi} | {len(idx)} | {f2('success')} | {f2('ncomp_correct')} | {f2('dm_err')} | "
                         f"{f2('t_err')} | {f2('wid_lerr')} | {f2('tau_lerr')} |\n")
    lines.append("\n## Bias and the fitter's error bars (information, not tests)\n\nMedian fit/true - 1, and pulls "
                 "(fit - true) / fitted error: median, robust spread (1 if the errors were right) and the fraction "
                 "within 3.\n\n| run | DM rel | width rel | tau rel | DM pull | DM spread | DM <3 | t pull | t spread | "
                 "t <3 | tau pull | tau spread |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for k in cols:
        p = point[k]
        lines.append(f"| {k} | {p['median_dm_rel']:+.2e} | {p['median_wid_rel']:+.3f} | {p['median_tau_rel']:+.3f} | "
                     f"{p['median_pull_dm']:+.2f} | {p['pull_spread_dm']:.2f} | {p['within3_dm']:.2f} | "
                     f"{p['median_pull_t']:+.2f} | {p['pull_spread_t']:.2f} | {p['within3_t']:.2f} | "
                     f"{p['median_pull_tau']:+.2f} | {p['pull_spread_tau']:.2f} |\n")
    summary = {"pass": bool(allpass), "floor_fails": floor_fails, "point": point,
               "tests": {r[0]: dict(zip(("new_excess", "new_bound", "floor_excess", "floor_bound", "diff_bound",
                                         "pass"), r[6:])) for r in rows},
               "by_set": by_set, "paired": paired_all}
    return "".join(lines), summary


def columns(truth, run, names):
    rows = [score(truth[n], run.get(n)) for n in names]
    return {k: np.array([r[k] for r in rows], dtype=object if k == "status" else float) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("real", "inj"))
    ap.add_argument("--ref", required=True, nargs="+")
    ap.add_argument("--new", required=True, nargs="+")
    ap.add_argument("--floor", nargs="+")
    ap.add_argument("--truth", nargs="+")
    ap.add_argument("--made", nargs="+")
    ap.add_argument("--block-s", type=float, default=30.0)
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--margins")
    ap.add_argument("--out")
    a = ap.parse_args()
    m = dict(DEFAULT_MARGINS, **(json.load(open(a.margins)) if a.margins else {}))
    if a.kind == "inj" and not (a.truth and a.made):
        ap.error("inj needs --truth and --made")
    text, summary = (run_real if a.kind == "real" else run_inj)(a, m)
    text += "\nMargins: " + json.dumps(m) + "\n"
    if a.out:
        open(a.out, "w").write(text)
        json.dump(summary, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1, default=float)
    sys.stdout.write(text)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
