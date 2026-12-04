"""Analysis stage: dwi.nii.gz, bvals -> adc.nii.gz (mm2/s), ivim_f / ivim_D / ivim_Dstar, flow_fraction, metrics.json

Per voxel: (1) ADC = mono-exponential fit on b >= 200 s/mm2 (insensitive to the fast, flow-driven part of the decay),
(2) segmented IVIM with bounded NLLS (S0, f, D, D*), (3) Gamma-mixed Brownian model (1 + theta b)^-k as an alternative,
BIC to choose between mono / IVIM / Gamma. D* is reported but flagged when it sits at its bound (not identifiable).
usage: python analyze.py DWI.nii.gz BVALS OUT_DIR
"""
import sys, os, json
import numpy as np, nibabel as nib
from scipy.optimize import least_squares
from multiprocessing import Pool

dwi_path, bvals_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
img = nib.load(dwi_path); d = img.get_fdata(dtype=np.float64)[:, :, :, :]
b = np.loadtxt(bvals_path).ravel(); nv = len(b)
assert d.shape[3] == nv
DSMAX = 1000.0                                                           # D* upper bound, 1e-3 mm2/s units

mono = lambda p, b: p[0] * np.exp(-b * p[1] * 1e-3)
ivim = lambda p, b: p[0] * (p[1] * np.exp(-b * p[3] * 1e-3) + (1 - p[1]) * np.exp(-b * p[2] * 1e-3))
gam = lambda p, b: p[0] * (1 + p[1] * 1e-3 * b) ** (-p[2])

def fit(y):
    s0 = max(y[0], 1e-6); out = {}
    hi = b >= 200
    # ADC on the high b-values (flow-insensitive)
    ok = y[hi] > 0
    if ok.sum() >= 2:
        c = np.polyfit(b[hi][ok], np.log(y[hi][ok]), 1); adc = max(-c[0] * 1e3, 0.0); D0 = np.clip(adc, .05, 3.5)
        f0 = np.clip(1 - np.exp(c[1]) / s0, .02, .8)
    else: adc, D0, f0 = np.nan, 1.5, .3
    out['adc'] = adc
    r = least_squares(lambda p: mono(p, b) - y, [s0, 1.5], bounds=([0, 0], [4 * s0, 6]), x_scale=[s0, 1]); out['mono_rss'] = np.sum(r.fun ** 2)
    best = None
    for Ds in (15., 80., 300.):
        p0 = np.clip([s0, f0, D0, max(Ds, D0 + 1)], [1e-9, 1e-3, .06, 3.1], [1e9, .95, 3.9, DSMAX - 1])
        r = least_squares(lambda p: ivim(p, b) - y, p0, bounds=([0, 0, .05, 3], [4 * s0, .95, 4, DSMAX]), x_scale=[s0, .3, 1, 30])
        if best is None or r.cost < best.cost: best = r
    out['ivim'] = best.x; out['ivim_rss'] = np.sum(best.fun ** 2)
    bg = None
    for k0 in (.5, 3.):
        r = least_squares(lambda p: gam(p, b) - y, [s0, 1.5 / k0, k0], bounds=([0, 0, .05], [4 * s0, 500, 200]), x_scale=[s0, 1, 1])
        if bg is None or r.cost < bg.cost: bg = r
    out['gam'] = bg.x; out['gam_rss'] = np.sum(bg.fun ** 2)
    return out

b0 = d[..., b == 0].mean(-1)
thr = 0.3 * np.percentile(b0, 99)
mask = b0 > thr
idx = np.argwhere(mask)
print(f'{mask.sum()} voxels in the mask (b=0 > 30 % of the 99th percentile)')
with Pool() as P: res = P.map(fit, [d[tuple(i)] for i in idx], chunksize=32)
maps = {k: np.full(mask.shape, np.nan, np.float32) for k in ['adc', 'f', 'D', 'Dstar', 'k', 'theta', 'best', 'dBIC_ivim_mono']}
bic = lambda rss, k: nv * np.log(max(rss, 1e-12) / nv) + k * np.log(nv)
for i, r in zip(idx, res):
    i = tuple(i)
    maps['adc'][i] = r['adc'] * 1e-3                                       # mm2/s
    maps['f'][i], maps['D'][i], maps['Dstar'][i] = r['ivim'][1], r['ivim'][2] * 1e-3, r['ivim'][3] * 1e-3
    maps['theta'][i], maps['k'][i] = r['gam'][1] * 1e-3, r['gam'][2]
    bs = [bic(r['mono_rss'], 2), bic(r['ivim_rss'], 4), bic(r['gam_rss'], 3)]
    maps['best'][i] = int(np.argmin(bs)); maps['dBIC_ivim_mono'][i] = bs[0] - bs[1]
names = {'adc': 'adc', 'f': 'ivim_f', 'D': 'ivim_D', 'Dstar': 'ivim_Dstar', 'k': 'gamma_k', 'theta': 'gamma_theta', 'best': 'best_model', 'dBIC_ivim_mono': 'dBIC_ivim_vs_mono'}
for k, n in names.items(): nib.save(nib.Nifti1Image(maps[k], img.affine), os.path.join(out_dir, n + '.nii.gz'))
m = mask
corner = np.concatenate([d[:8, :8, 0, :].ravel(), d[-8:, :8, 0, :].ravel()])
sigma = float(corner.mean() / np.sqrt(np.pi / 2))
dstar = maps['Dstar'][m] * 1e3
metrics = {'n_voxels': int(m.sum()), 'n_volumes': int(nv), 'noise_sigma': sigma, 'snr_b0': float(np.median(b0[m]) / sigma) if sigma > 0 else None,
           'adc_median_mm2s': float(np.nanmedian(maps['adc'][m])), 'ivim_f_median': float(np.nanmedian(maps['f'][m])),
           'ivim_D_median_mm2s': float(np.nanmedian(maps['D'][m])), 'ivim_Dstar_median_mm2s': float(np.nanmedian(maps['Dstar'][m])),
           'frac_voxels_Dstar_at_bound': float(np.mean(dstar >= 0.98 * DSMAX)),
           'frac_voxels_ivim_preferred_bic': float(np.mean(maps['dBIC_ivim_mono'][m] > 0)),
           'frac_best_mono': float(np.mean(maps['best'][m] == 0)), 'frac_best_ivim': float(np.mean(maps['best'][m] == 1)), 'frac_best_gamma': float(np.mean(maps['best'][m] == 2)),
           'signal_drop_b0_to_lowest_b': float(1 - np.median(d[..., 1][m] / b0[m])) if nv > 1 else None, 'lowest_nonzero_b': float(np.sort(b[b > 0])[0])}
json.dump(metrics, open(os.path.join(out_dir, 'metrics.json'), 'w'), indent=1)
print(json.dumps(metrics, indent=1))
