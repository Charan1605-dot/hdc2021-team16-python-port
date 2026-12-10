# HDC solution: Python port of DTU's deblurring method

Starting point for our project. Ports the two DTU repositories for the Helsinki Deblur Challenge 2021
(Team 16) from MATLAB to Python, with two changes aimed at our own contribution:
a true adjoint in the solver, and the option to use a measured kernel instead of a disk.

Sources (cloned read-only, shallow):
- https://github.com/KennethScheel/HDC_2021_team_DTU_1 (commit 95fcf7c): `main.m` holds every parameter used here.
- https://github.com/raulorteg/HDC2021_Team_DTU (commit 5010ab6): second DTU group, 1-D radius estimation.
  Its `lookup_table.csv` gives different radii (0, 5.1, 10, 15.1, ...) than group 1's `r0` table (1, 4, 12, 18, ...).

## Layout
| file | what it is |
|---|---|
| `hdc/blur.py` | disk kernel (like `fspecial('disk')`), `Blur` operator with symmetric padding and a **true adjoint** |
| `hdc/solver.py` | smoothed-TV FISTA with box constraint, optional weighting (`FISTA_TVsmooth*.m`) |
| `hdc/radius.py` | `x_update`, `r_update` (Bayesian radius update; Woodbury instead of egrss) |
| `hdc/pipeline.py` | `main.m`: parameters per step, patch loop, final deblur, `imsharpen` |
| `hdc/psf.py` | `kernel_from_psf_image`: PSF photo to kernel (background, support, centring) |
| `hdc/synth.py` | synthetic text images and Tesseract OCR score (edit-distance based) |
| `run_deblur.py` | command line: `python run_deblur.py IN OUT STEP [--psf focusStep_N_PSF.tif]` |
| `tests/` | 11 unit tests (adjoint identity, TV gradient, FISTA decrease, PSF recovery) |
| `exp_radius.py`, `exp_scan.py`, `bench_kernel.py`; `results/` | the experiments below and their raw output |

## What has and has not been verified
Verified (unit tests): the operator's adjoint identity holds for symmetric and non-symmetric kernels; the TV gradient matches
finite differences; FISTA lowers the objective and keeps pixels in [0, 1]; PSF extraction error shrinks as the PSF photo gets brighter.

**Not verified:**
- No numerical comparison against the MATLAB code (no MATLAB/Octave here). Disk weights are supersampled, not fspecial's analytic ones;
  `imbilatfilt` is mapped to OpenCV assuming `DegreeOfSmoothing` is a variance (per the MATLAB docs).
- Nothing has been run on real HDC images. Zenodo is not reachable from this sandbox. Every number below is from synthetic text.

## Findings on synthetic data (true radius 18 px, noise 0.02, 300x150 patch, DTU's settings)
1. **DTU's radius loop corrects only part of the error and is sensitive to lambda_patch.** After 10 rounds:
   `lambda_patch=0.1`: starts 16/17/19/20 end at 16.27/17.85/18.49/18.49. `lambda_patch=1` (DTU's value for steps below 10): 15.31/16.58/17.55/17.52, and from start 17 it zig-zags (16.8, 17.2, 16.6, 17.2, ...).
   delta_r shrinks along the same schedule in every run (0.285 -> 0.174), so it is not a measure of whether the radius is right.
2. **A plain misfit scan is not a reliable replacement.** Three rules over a scan of r (argmin of the objective, discrepancy principle, knee of the misfit curve), 6 random texts each.
   At r=18 the discrepancy rule was off by 0.33 px on average, but at r=12 all three failed (mean errors 5.0, 2.7 and 3.2 px; the knee rule picked 7, 7, 7, 8, 12, 12) because the fit stays good for too-small radii.
   At r=25 the errors were 0.17 / 0.50 / 1.83 px. Raw output in `results/`.
3. **Measured kernel vs best-fit disk: no measurable difference here.** Lopsided hexagonal PSF, 8 random texts: mean OCR disk 95.8 / measured 96.9 / oracle 96.9 at noise 0.02; 94.8 / 95.8 / 93.8 at noise 0.05.
   Gaps of 1-2 points are one character in one text (the oracle even scores below the measured kernel at noise 0.05), so this is a tie, not a win. The synthetic hexagon is close to a disk.
   DTU's `A^T = A` shortcut is exact for a disk (tested) and did not hurt on this mild offset either; it is still wrong in principle for lopsided kernels (tested at operator level).

## Next steps that need the real data
1. Put the HDC `.tif` images and `focusStep_N_PSF.tif` files in a folder, run `run_deblur.py`, and compare against DTU's own output images in `assets/`.
2. Look at the real PSF photos: is a disk a good model at all? Only if not does the measured kernel have room to win.
3. Re-run `exp_radius.py`-style tests on real step images (steps 9, 10, 15 to 19) to see whether the loop behaves better than in the synthetic case.
