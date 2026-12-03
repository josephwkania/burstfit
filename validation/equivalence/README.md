# Statistical equivalence

From 0.2.0 on, a new BurstFit version must give fits that are statistically equivalent to the old ones
(burstfit 0.1.0 with your 0.6.7, the GREENBURST production stack), not bit-identical. This directory has the
tools and the test plan. `../VALIDATION.md` covers bit-exact reproduction (0.2.0's exact-legacy mode).

## Test sets

| Set | What it tests | Reference |
|---|---|---|
| **B0355+54, all FETCH-positive pulses** (2403 pulses, 2 observations, DM 57) | the GREENBURST population the pipeline fits | old version on the same pulses, with the noise floor |
| **Other real sources** (different DM and scattering) | real pulses outside B0355's narrow range | old version, with the noise floor |
| **Injected bursts** (`inject.py`) | accuracy against known parameters, across DM, width, scattering, S/N, 1-3 components, and ten receiver setups | the truth, old vs new |
| **Golden set** (50 B0355 pulses, `../golden.sbatch`) | quick check; bit-exactness of exact-legacy mode | production |

The noise floor is the old version rerun with only floating-point noise changed (AVX-512 code paths off in
NumPy and OpenBLAS). Multi-component fits are chaotic, so this alone changes the component count of about 16%
of B0355 pulses and moves the DM by about 0.9σ. A new version is equivalent if it does not move the fits further
than that.

### Injections

`inject.py setups` lists the receiver setups. All are 8-bit filterbanks:

| Setup | Band (MHz) | Channels | Sampling | Noise |
|---|---|---|---|---|
| greenburst_L | 960–1920 | 4096 | 256 µs | real GREENBURST data, and simulated |
| gbt_350 | 300–400 | 4096 | 81.92 µs | simulated |
| gbt_820 | 720–920 | 2048 | 81.92 µs | simulated |
| chime_like | 400–800 | 16384 | 983.04 µs | simulated |
| parkes_mb | 1182–1582 | 1024 | 64 µs | simulated |
| fast_L | 1000–1500 | 4096 | 98.304 µs | simulated |
| meerkat_L | 856–1712 | 1024 | 306.24 µs | simulated |
| askap_like | 1152–1488 | 336 | 1.27 ms | simulated |
| gbt_C | 4000–8000 | 2048 | 64 µs | simulated |
| ugmrt_b4_asc | 550–750, ascending channel order | 2048 | 81.92 µs | simulated |

Simulated noise has a bandpass, dead edge channels, narrowband RFI channels (3% persistent, 1% intermittent)
and broadband impulses. Running greenburst_L on both real and simulated noise shows how far simulated noise can
stand in for real data. Low frequencies (LOFAR-like) are left out: their dispersion sweeps last minutes and their
scattering does not fit the 100 ms fit window.

Each burst has 1–3 components at one DM, each a Gaussian convolved with a ν⁻⁴ scattering tail, smeared within
each channel by dispersion, with a Gaussian or flat spectrum. Its strength is set by its detection S/N (8–80,
log-uniform). The candidate passed to the fitter looks like a search detection: the DM on a search grid, a
time within half a boxcar, and the width as Heimdall's log2 boxcar index. The GREENBURST batch files carry
that index and `fit_one.py` passes it on unchanged as a width in samples; this round keeps that behaviour, so old
and new get the same inputs (see below).

## Tests and margins

`equivalence.py` writes a Markdown report with PASS or FAIL. Margins are in `DEFAULT_MARGINS` (override with
`--margins file.json`). **They are proposals until agreed.**

Real pulses (new against old, paired by pulse; 95% intervals from a bootstrap over 30 s blocks of each file):
- *shift* tests, passing when the 90% interval lies inside ±margin: failure rate (±1 point), degenerate fits
  (±1 point), the fraction of 1-, 2- and 3-component fits (±3 points each), median χ²ᵣ ratio (±1%), median DM
  shift (±0.1σ of the old fit's error), median scattering and width ratio (±5%);
- *scatter* tests, passing when the 95% bound of (new − floor) is within the margin: median |χ²ᵣ ratio − 1|
  (+0.2%), median |DM shift| (+0.1σ), DM shifts over 3σ (+2 points), median |ln τ ratio| and |ln width ratio|
  (+0.05), changes by a factor of 2 or more (+2 points).
- reported, not tested: how many pulses changed component count, with the floor's figure. The choice of
  component count is chaotic, so any perturbation flips some pulses, and a version that changes both the
  libraries and the algorithm stacks two perturbations: it flips more pulses than the floor (in the
  development run, 8% against 5%) even where it is as accurate. Whether the counts are right is tested on the
  injections, and the shift tests above still catch a move towards more or fewer components.

Injected bursts (new against old, each scored against the truth):
- success rate may drop by at most 1 point, and the fraction with the right component count by at most 3 points;
- the median errors in DM, arrival time (samples), width and scattering (|ln fit/true|, scattering only where
  the data resolve it) may grow by at most 10%;
- reported, not tested: a paired table of bursts whose component count went from right to wrong and from wrong
  to right, with an exact sign test, for new and for the floor.

The fitter's own error bars are reported but not tested: they are often far too small (a fit that ends at a
bound reports an error of 0) in old and new alike.

## Running

1. Configurations: copy `configs.example` and set the Python of each environment. On an AVX-512 machine the
   floor turns off AVX-512 (`NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_SKX OPENBLAS_CORETYPE=Haswell`);
   on an AVX2 machine, AVX2 (`NPY_DISABLE_CPU_FEATURES=AVX2,FMA3 OPENBLAS_CORETYPE=Sandybridge`).
2. Injections: plan once per setup, then fit. Each array task writes its bursts to node-local storage, fits
   them with every configuration and deletes them.
   ```bash
   for s in $(python inject.py setups | cut -d' ' -f1); do python inject.py plan --setup $s --n 300 --seed 1; done > truth.jsonl
   python inject.py plan --setup greenburst_L --n 2000 --seed 2 --start 10000 --noise noise.csv >> truth.jsonl
   sbatch [site options] --array=0-$(( ($(wc -l < truth.jsonl) + 99) / 100 - 1 )) \
     --export=ALL,CONFIGS=$PWD/configs.txt,OUT=$PWD/out_inj,TRUTH=$PWD/truth.jsonl equivalence.sbatch
   cat out_inj/made/*.jsonl > made.jsonl
   python equivalence.py inj --truth truth.jsonl --made made.jsonl --ref out_inj/old --new out_inj/new \
     --floor out_inj/floor --out report_inj.md
   ```
3. Real pulses: a `run_batch.py` CSV (`fil,t,dm,width,snr,on`); each task copies the files it needs to
   node-local storage.
   ```bash
   sbatch [site options] --array=0 --export=ALL,CONFIGS=$PWD/configs.txt,OUT=$PWD/out_b0355,BATCH=batch.csv,PER_TASK=2403 equivalence.sbatch
   python equivalence.py real --ref out_b0355/old --new out_b0355/new --floor out_b0355/floor --out report_b0355.md
   ```

Rows are matched by file name and candidate time, so runs can be split across tasks freely; a task can be rerun
with only some configurations (a `CONFIGS` file listing just those).

Resources. Injected files are large for long sweeps and many channels: a 15-burst task of chime_like (16384
channels) writes about 10 GB, and each of its fits needs about 10 GB of memory. Point `TMP` at a RAM disk or
large node-local storage (a RAM disk counts against the job's memory), and give chime_like tasks fewer CPUs
(one worker per CPU) or more memory. A worker killed for lack of memory marks the rest of its task as failed
(`WorkerLost`) and the task exits with an error. Ask for a time limit near what a task needs, so the scheduler
can fit it around other jobs.

## Known issue carried over from production: the width

GREENBURST batch files hold Heimdall's width as the log2 of the boxcar (mostly 2–4, meaning 4–16 samples).
`fit_one.py` passes it to BurstFit as a width in samples, so most pulses get 2–4 where 4–16 was meant. BurstFit
uses the width to bound the profile fit (σ, τ and the arrival time within ±4 × width samples), and to choose the
on- and off-pulse regions of its statistical tests. Fixing it is a fitting change, to be judged with the
injected bursts, separately from this equivalence round.
