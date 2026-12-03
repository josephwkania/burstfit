"""Statistical equivalence of BurstFit versions: real pulses (new vs old, against a noise floor) and injected
bursts (each version vs the truth).

usage:
  python equivalence.py real --ref OLD --new NEW [--floor FLOOR] [--block-s 30] [--margins m.json] [--out r.md]
  python equivalence.py inj  --truth truth.jsonl --made made.jsonl --ref OLD --new NEW [--floor FLOOR] ...
OLD, NEW and FLOOR are run_batch.py outputs: a .jsonl file, or a directory of part_*.jsonl files.

Real pulses. FLOOR is the old version run again with only floating-point noise changed (production env with
AVX-512 off). It shows how far fits move for no real reason; the new version should not move further than that.
Two kinds of test, each with a margin agreed in advance (DEFAULT_MARGINS, override with --margins):
  shift   - a statistic that should be about 0 (a change in failure rate, a median shift). Passes when its 90%
            confidence interval lies inside +-margin (two one-sided tests at 5%).
  scatter - a size of change that floating-point noise alone already produces (median |shift|, how many
            pulses moved by more than 3 sigma or a factor of 2). Passes when the 95% upper bound of
            (new - floor) <= margin.
How many pulses changed component count is reported, with the floor, but not tested. The choice of component
count is chaotic: any perturbation flips some pulses, and a version that changes both the libraries and the
algorithm stacks two perturbations, so it flips more pulses than the floor even when it is as accurate.
Whether the counts are right is tested on the injections, against the truth; the real pulses keep the shift
tests on the fractions of 1-, 2- and 3-component fits.
Confidence intervals come from a block bootstrap: pulses are grouped by file and --block-s seconds, since
neighbouring pulses share RFI and conditions.

Injections. Each version is scored against the known parameters: fit success, component count, and the size
of the errors in DM, arrival time (samples), width and scattering (|ln(fit/true)|). The new version passes a
test when it is not worse than the old one by more than the margin (paired bootstrap over bursts, 95% bound).
A paired table shows the bursts whose component count went from right to wrong and from wrong to right, with
an exact sign test (information).
Pulls against the fitter's own error bars are reported but not tested: BurstFit's errors are often far too
small (a fit at a bound reports an error of 0), in old and new alike. The table by setup and S/N shows where
each version does well or badly.

Pulse status: error (the fit raised), nan (non-finite reduced chi-squared), degenerate (brightest component's
DM more than max(5, 10%) from the candidate DM), else ok. Shifts are in units of the old fit's error, for the
brightest component (largest fluence): DM in units of the old fit's DM error, scattering and width as
ln(new/old), since their fitted errors are often far too small to be a scale.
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
    # real pulses, scatter tests (new - floor <= margin)
    "median_abs_log_chi2_ratio": 0.002, "median_abs_z_dm": 0.1, "frac_abs_z_dm_gt3": 0.02,
    "median_abs_log_tau_ratio": 0.05, "frac_tau_factor2": 0.02, "median_abs_log_width_ratio": 0.05,
    "frac_width_factor2": 0.02,
    # injections, not-worse tests: rates (ref - new <= margin) and median errors (new / ref - 1 <= margin)
    "inj_success": 0.01, "inj_ncomp_correct": 0.03, "inj_error_ratio": 0.1,
}
STATUS = ("ok", "error", "nan", "degenerate")


# ------------------------------------------------------------------------------------------- loading


def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else [path]
    if not files:
        raise SystemExit(f"no .jsonl in {path}")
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


# ------------------------------------------------------------------------------------------- bootstrap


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
SCATTER = ["median_abs_log_chi2_ratio", "median_abs_z_dm", "frac_abs_z_dm_gt3",
           "median_abs_log_tau_ratio", "frac_tau_factor2", "median_abs_log_width_ratio", "frac_width_factor2"]
INFO = ["ncomp_changed"]  # reported with the floor and a bound, not tested (see the module docstring)


def margin_for(name, m):
    return m["ncomp_frac"] if name.startswith("ncomp_frac_") else m[name]


def run_real(a, m):
    ref, new = load(a.ref), load(a.new)
    floor = load(a.floor) if a.floor else None
    keys = sorted(set(ref) & set(new) & (set(floor) if floor else set(ref)))
    missing = {n: len(set(ref) - set(d)) for n, d in (("new", new), ("floor", floor or ref))}
    cn = real_columns(ref, new, keys)
    cf = real_columns(ref, floor, keys) if floor else None
    blocks = block_index(keys, a.block_s)
    point_n, point_f = real_stats(cn), real_stats(cf) if cf else None
    boots_n, boots_d = {k: [] for k in point_n}, {k: [] for k in SCATTER + INFO}
    for idx in bootstrap(blocks, a.nboot, a.seed):
        sn = real_stats(cn, idx)
        for k in sn:
            boots_n[k].append(sn[k])
        if cf:
            sf = real_stats(cf, idx)
            for k in SCATTER + INFO:
                boots_d[k].append(sn[k] - sf[k])
    q = lambda v, p: float(np.nanpercentile(np.array(v, float), p))
    rows, allpass = [], True
    for k in SHIFT:
        lo, hi, mg = q(boots_n[k], 5), q(boots_n[k], 95), margin_for(k, m)
        ok = -mg <= lo and hi <= mg
        allpass &= ok
        rows.append((k, "shift", point_n[k], point_f[k] if cf else np.nan, f"[{lo:+.4f}, {hi:+.4f}]", f"±{mg}", ok))
    for k in SCATTER:
        if cf:
            hi, mg = q(boots_d[k], 95), m[k]
            ok = hi <= mg
            allpass &= ok
            rows.append((k, "scatter", point_n[k], point_f[k], f"new-floor ≤ {hi:+.4f}", f"≤ {mg}", ok))
        else:
            rows.append((k, "scatter", point_n[k], np.nan, "no floor run", "", None))
    for k in INFO:
        ci = f"new-floor ≤ {q(boots_d[k], 95):+.4f}" if cf else "no floor run"
        rows.append((k, "info", point_n[k], point_f[k] if cf else np.nan, ci, "not tested", None))
    nst = lambda c, col: {s: int(np.sum(c[col] == s)) for s in STATUS}
    lines = ["# Equivalence, real pulses\n",
             f"- ref `{a.ref}`\n- new `{a.new}`\n- floor `{a.floor}`\n",
             f"- pulses compared: {len(keys)}; missing from new {missing['new']}, from floor {missing['floor']}; "
             f"{blocks.max() + 1} blocks of {a.block_s} s; {a.nboot} bootstrap resamples"
             + (" (**too few blocks for the bootstrap: the intervals are not meaningful**)" if blocks.max() < 19 else "")
             + "\n",
             f"- status counts: ref {nst(cn, 'st_ref')}, new {nst(cn, 'st_run')}"
             + (f", floor {nst(cf, 'st_run')}" if cf else "") + "\n",
             f"\n**Overall: {'PASS' if allpass else 'FAIL'}**" + ("" if cf else " (scatter tests skipped: no floor run)")
             + "\n\n| statistic | test | new vs ref | floor vs ref | bootstrap | margin | pass |\n|---|---|---|---|---|---|---|\n"]
    for k, t, vn, vf, ci, mg, ok in rows:
        lines.append(f"| {k} | {t} | {vn:+.4f} | {vf:+.4f} | {ci} | {mg} | {'' if ok is None else ('yes' if ok else '**no**')} |\n")
    return "".join(lines), {"pass": bool(allpass), "rows": [r[:3] + (r[6],) for r in rows]}


# ------------------------------------------------------------------------------------------- injections


def inj_truth(truth_path, made_path):
    truth = {}
    for line in open(truth_path):
        if line.strip():
            r = json.loads(line)
            truth[(r["setup"], r["i"])] = r
    out = {}
    for line in open(made_path):
        if line.strip():
            m = json.loads(line)
            setup = m["fil"][4:].rsplit("_", 1)[0]
            out[m["fil"]] = dict(truth[(setup, m["i"])], **m)
    return out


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


def inj_stats(S, idx=None):
    if idx is not None:
        S = {k: v[idx] for k, v in S.items()}
    rs = lambda x: 1.4826 * nanmedian(np.abs(x - nanmedian(x)))
    out = {"success": float(np.mean(S["status"] == "ok")), "ncomp_correct": float(np.mean(S["ncomp_ok"]))}
    for k, _ in ERRS:
        out[k] = nanmedian(S[k])
    for k in ("dm_rel", "wid_rel", "tau_rel"):
        out["median_" + k] = nanmedian(S[k])
    for p in ("dm", "t", "wid", "tau"):
        out[f"median_pull_{p}"] = nanmedian(S["p" + p])
        out[f"pull_spread_{p}"] = rs(S["p" + p])
        out[f"within3_{p}"] = nanfrac(S["p" + p], lambda x: abs(x) < 3)
    return out


def columns(truth, run, names):
    rows = [score(truth[n], run.get(n)) for n in names]
    return {k: np.array([r[k] for r in rows], dtype=object if k == "status" else float) for k in rows[0]}


def sign_test(k, n):
    """Two-sided exact binomial (sign) test of k successes in n trials at p = 1/2."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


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
    tests = [("success", "rate", m["inj_success"]), ("ncomp_correct", "rate", m["inj_ncomp_correct"])] + \
            [(k, "error", m["inj_error_ratio"]) for k, _ in ERRS]
    boot = {t: [] for t, _, _ in tests}
    for idx in bootstrap(np.arange(len(names)), a.nboot, a.seed):
        sr, sn = inj_stats(cols["ref"], idx), inj_stats(cols["new"], idx)
        for t, kind, _ in tests:
            # rates: how much lower new is; errors: new / ref - 1
            boot[t].append(sr[t] - sn[t] if kind == "rate" else sn[t] / sr[t] - 1 if sr[t] > 0 else np.nan)
    allpass, rows = True, []
    for t, kind, mg in tests:
        v = np.array(boot[t], float)
        hi = float(np.nanpercentile(v, 95)) if np.isfinite(v).any() else np.nan
        ok = (hi <= mg) if math.isfinite(hi) else None
        allpass &= bool(ok)
        rows.append((t, kind, point["ref"][t], point["new"][t], point.get("floor", {}).get(t, np.nan), hi, mg, ok))
    nmiss = len(truth) - len(names)
    lines = ["# Accuracy on injected bursts\n",
             f"- truth `{a.truth}`: {len(truth)} bursts, {len(names)} with results from every run ({nmiss} missing)\n",
             f"- ref `{a.ref}`\n- new `{a.new}`\n- floor `{a.floor}`\n",
             "\nA failed fit counts as a wrong component count. Errors are medians over successful fits, for the "
             "brightest fitted component against the nearest true component. Rate tests: how much lower new is "
             "than ref (95% bound). Error tests: new/ref - 1 (95% bound).\n",
             f"\n**Overall (new not worse than ref): {'PASS' if allpass else 'FAIL'}**\n\n"
             "| statistic | test | ref | new | floor | worse by (95% bound) | margin | pass |\n|---|---|---|---|---|---|---|---|\n"]
    for t, kind, r, n, f, hi, mg, ok in rows:
        lines.append(f"| {t} | {kind} | {r:.4g} | {n:.4g} | {f:.4g} | {hi:+.3f} | {mg} | "
                     f"{'' if ok is None else ('yes' if ok else '**no**')} |\n")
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
    lines.append("\n## By setup and S/N (ref → new)\n\n| setup | S/N | n | success | ncomp right | |DM err| | "
                 "|t err| (samp) | width ln-err | tau ln-err |\n|---|---|---|---|---|---|---|---|---|\n")
    setups = np.array([truth[n]["setup"] for n in names])
    snr = np.array([truth[n]["snr"] for n in names])
    for s in sorted(set(setups)):
        for lo, hi in ((8, 15), (15, 30), (30, 81)):
            idx = np.flatnonzero((setups == s) & (snr >= lo) & (snr < hi))
            if not len(idx):
                continue
            r, n = inj_stats(cols["ref"], idx), inj_stats(cols["new"], idx)
            f2 = lambda k: f"{r[k]:.3g} → {n[k]:.3g}"
            lines.append(f"| {s} | {lo}-{hi} | {len(idx)} | {f2('success')} | {f2('ncomp_correct')} | {f2('dm_err')} | "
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
    return "".join(lines), {"pass": bool(allpass), "point": point}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=("real", "inj"))
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--floor")
    ap.add_argument("--truth")
    ap.add_argument("--made")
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
