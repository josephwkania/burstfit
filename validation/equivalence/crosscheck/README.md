# Cross-checking the injections

`crosscheck.py` checks bursts made by `../inject.py` with software that shares no code with it, so that
an error in the injector cannot hide by being repeated in the check:

| Check | Tool | What | Pass |
|---|---|---|---|
| 1. Format | sigpyproc | header fields against the receiver setup; a block of data against the bytes on disk | all equal |
| 2. Dispersion | sigpyproc, on the noise-free burst | each channel's centroid against the truth (arrival at fch1, component offsets weighted by their spectra, the dispersion delay, the mean of the scattering tail); a fit of the arrival times as a + b·ν^α | residuals ≪ 0.1 sample; DM within 1e-4; α = −2 within 1e-3 |
| 3. Detection | Heimdall, as GREENBURST runs it | the brightest candidate within 50 ms of the burst: found or not, S/N against the S/N inject.py measured, DM, time, boxcar | S/N ≥ 10 found; DM within a trial step; time within a boxcar; boxcar ±1; S/N ratio near 1 |

The noise-free burst comes from `inject.make_one(..., model_dir=...)`: the burst exactly as it was added to the
data, before 8-bit dithering, as a 32-bit filterbank of every m-th channel (at most 128). Writing it does not
change the injected file.

Heimdall's S/N is defined a little differently from inject.py's (its own baseline and noise estimates, and a
boxcar rescaling that changed in upstream 7987077), so the spread of the ratio matters more than its median.
Use a Heimdall that includes 7987077: earlier versions lose S/N on injected pulses (Gupta et al. 2021,
Appendix A).

Check 3 is not settled. The injected files are short: a few seconds, of which little is left after the
dispersion sweep. Heimdall's default 2 s baseline is longer than that, and builds from 182e2e7 (2021) on then
crash with an illegal memory access or report garbage candidates at DM 0 and the largest boxcar. Setting
`-baseline_length 0.3` makes them run and agree with each other; padding the files would be the alternative.
`crosscheck.py` also caps the largest boxcar at a quarter of the samples left after the sweep, since a larger
one underflows a sample count in Heimdall and crashes it.

## Running

Needs Python ≥ 3.12 with numpy, scipy and sigpyproc ≥ 2.0, and for check 3 a GPU and a Heimdall build.

```bash
sbatch [site options] --array=0-9 --export=ALL,TRUTH=$PWD/truth.jsonl,OUT=$PWD/xcheck,PY=/path/to/python,\
HEIMDALL="/path/to/container-wrapper /path/to/heimdall",PER_TASK=30 crosscheck.sbatch
python crosscheck.py report xcheck/part_*.jsonl --out report_xcheck.md
```

Without `HEIMDALL` only checks 1 and 2 run, and no GPU is needed.
