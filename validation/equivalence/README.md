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
NumPy and OpenBLAS). Multi-component fits are chaotic, so this alone changes the component count of many B0355
pulses and moves the DM by a median 1.5σ of the old fit's error. A new version is equivalent if it is as accurate
as old on the injections, allowing for what the floor alone does, and does not shift the real fits as a whole
(more failures, more or fewer components, a median shift).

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
log-uniform), against the noise of each boxcar measured in the noise the burst goes into, dedispersed at its DM
with a 2 s running mean removed (see `inject.py`). The first full run instead predicted that noise from each
channel's MAD, assuming independent white channels. In simulated noise the real noise was 0.87 times that
prediction at one sample, a median 1.0–1.8 times at 32 samples and 2.6–3.7 times at 512; in real GREENBURST data,
1.4 times at one sample and 5 times at 32. So narrow bursts were 15% brighter than labelled in simulated noise,
and wide ones up to several times fainter. `snr_white` in made.jsonl gives the old label. On held-out noise the
new measurement is right to within a few percent at one sample; at 32 samples and more, single bursts scatter by
up to a factor of 2 either way (the noise of a short file at wide boxcars is itself uncertain), with set medians
0.7–1.25. The candidate passed to the fitter looks like a search detection: the DM on a search grid, a
time within half a boxcar, and the width as Heimdall's log2 boxcar index. The GREENBURST batch files carry
that index and `fit_one.py` passes it on unchanged as a width in samples; this round keeps that behaviour, so old
and new get the same inputs (see below).

## Tests and margins

`equivalence.py` writes a Markdown report with PASS or FAIL. Margins are in `DEFAULT_MARGINS` (override with
`--margins file.json`). **They are proposals until agreed.**

The noise floor is part of every test. A perturbation of a chaotic fit sends some fits to worse optima and
others to better ones, and in a sample of a few hundred that can look like a loss of accuracy. The first full
run showed it: the floor, which is the old version itself, was 13% worse than old on the median scattering error
over 5000 injections, and failed most per-set tests. So each test is also applied to the floor (the report's
*calibration* line), and the injection tests ask how much worse new is than the floor, not than old.

Injected bursts (each run scored against the truth; the decision is on all sets together):
- for each statistic, how much worse than old a run is: the drop in success rate and in the fraction with the
  right component count, and new/old − 1 for the median errors in DM, arrival time (samples), width and
  scattering (|ln fit/true|, scattering only where the data resolve it);
- new passes when the 95% bound (paired bootstrap over bursts) of new's excess minus the floor's is within the
  margin: 1 point for success, 3 points for the component count, 10% for the errors. Without a floor run, new's
  excess alone is tested.
- reported, not tested:
  - the same by set. A set has a few hundred bursts, too few for a test at these margins; a set whose bound
    exceeds the margin is marked for a closer look.
  - paired by burst, overall and by set: for each error, how many bursts got worse and how many better than old,
    with an exact sign test, for new, the floor, and new against the floor. This has far more power than
    comparing medians, and shows whether a difference in one set is real. The same for component counts.
  - bias, and the fitter's own error bars (pulls). The error bars are often far too small (a fit that ends at a
    bound reports an error of 0) in old and new alike: 5–8 times too small in the first full run.

Real pulses (new against old, paired by pulse; intervals from a bootstrap over 30 s blocks of each file):
- *shift* tests, the decision, passing when the 90% interval lies inside ±margin: failure rate (±1 point),
  degenerate fits (±1 point), the fraction of 1-, 2- and 3-component fits (±3 points each), median χ²ᵣ ratio
  (±1%), median DM shift (±0.1σ of the old fit's error), median scattering and width ratio (±5%). The floor gets
  the same tests, as a calibration.
- reported, not tested: how far fits move, for new and the floor, and new/floor with a 95% interval: median
  |χ²ᵣ ratio − 1|, median |DM shift| (in units of the old fit's error, itself several times too small), DM shifts
  over 3σ, median |ln τ ratio| and |ln width ratio|, changes by a factor of 2 or more, and changes of component
  count. These measure how much a version perturbs chaotic fits, not how accurate it is: a version that changes
  both the libraries and the algorithm stacks two perturbations and moves fits further than the floor (in the
  first full run, 1.5–2 times as far) even where it is as accurate. Accuracy is tested on the injections.

Margins revised after seeing results are post hoc. The run that decides should use injections planned with new
seeds after the margins are fixed.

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
   Sets run separately go into one report by giving several paths to each option:
   `--truth t1.jsonl t2.jsonl --made m1.jsonl m2.jsonl --ref out_a/old out_b/old --new ... --floor ...`.
   The report breaks the results down by set (setup, and real or simulated noise) itself.
3. Real pulses: a `run_batch.py` CSV (`fil,t,dm,width,snr,on`); each task copies the files it needs to
   node-local storage. `--array` covers ceil(rows / PER_TASK) tasks: 0-24 for the 2403 B0355 pulses.
   ```bash
   sbatch [site options] --array=0-24 --export=ALL,CONFIGS=$PWD/configs.txt,OUT=$PWD/out_b0355,BATCH=batch.csv,PER_TASK=100 equivalence.sbatch
   python equivalence.py real --ref out_b0355/old --new out_b0355/new --floor out_b0355/floor --out report_b0355.md
   ```

Rows are matched by file name and candidate time, so runs can be split across tasks freely; a task can be rerun
with only some configurations (a `CONFIGS` file listing just those).

Resources. Injected files are large for long sweeps and many channels: a 15-burst task of chime_like (16384
channels) writes about 10 GB. Memory per fit varies by version as well as setup: in the first full run,
chime_like needed 14–16 GB per fit with the old version (and the floor), and gbt_350 9–16 GB per fit with the new
one (4 CPUs and 88 GB per task worked). Point `TMP` at a RAM disk or large node-local storage (a RAM disk counts
against the job's memory), and give these setups fewer CPUs (one worker per CPU) or more memory. A worker killed for lack of memory marks the rest of its task as failed
(`WorkerLost`) and the task exits with an error. Ask for a time limit near what a task needs, so the scheduler
can fit it around other jobs.

## Known issue carried over from production: the width

GREENBURST batch files hold Heimdall's width as the log2 of the boxcar (mostly 2–4, meaning 4–16 samples).
`fit_one.py` passes it to BurstFit as a width in samples, so most pulses get 2–4 where 4–16 was meant. BurstFit
uses the width to bound the profile fit (σ, τ and the arrival time within ±4 × width samples), and to choose the
on- and off-pulse regions of its statistical tests. Fixing it is a fitting change, to be judged with the
injected bursts, separately from this equivalence round.
