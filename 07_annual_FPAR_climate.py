#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce the ROI sensitivity experiments and annual driver summaries.

For each pixel, scale daily and climatological EVI2 using its minimum and
maximum over 2016-2023. Calculate DOY climatologies of raw PAR, EVI2, Tmin
and VPD before deriving the temperature and VPD constraints. All 16 masks
within a year use identical valid pixel-days. Regional statistics use pixels
with valid annual values in all years and masks, without area weighting.

Run 08 first, then 07 (annual driver table) and 09 (Shapley bootstrap).
Default input: ./indir, on the cropped 3200 x 3500 grid. EVI2 is int16
scaled by 10000. Climate raw input defaults to signed int32 SRAD and int16
Tmin/VPD, with configurable dtypes and source grid. Verify byte order and
binary types against the original data provider. For the original uncropped
files, use --setting-dir with the original Setting.py readers (preferred
when available), or specify the raw shape, crop and confirmed dtypes.
DOY is the ordinal day index of the input files, including a 366th day when
present; calendar harmonization must have been done consistently upstream.

Mask bits: PAR=1, FPAR=2, Tmin=4, VPD=8. A set bit selects year-specific
values; an unset bit selects climatological values. Mask 0 is evaluated on
the same valid days as mask 15, so annual baseline totals may differ when
available days differ between years.
"""
import argparse
import json
import os
import sys
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

NY, NX = 3200, 3500
indir = Path('./indir')
outdir = Path('./outdir')
YEARS = list(range(2016, 2024))
REGIONS = ('ChaoPhraya', 'Irrawaddy', 'Mekong', 'Java')
EPS_MAX = 0.001044
TMINFULL, TMINSTART = -8.0, 12.02
VPDSTART, VPDFULL = 650.0, 4300.0
SCALE = 1.0 / 10000.0
# Mask index = PAR 1 + FPAR 2 + Tmin 4 + VPD 8, if year-specific.
MASK_NAMES = ['base', 'onlyPAR', 'onlyFPAR', 'noEPS', 'onlyTmin',
              'PAR_Tmin', 'FPAR_Tmin', 'noVPD', 'onlyVPD', 'PAR_VPD',
              'FPAR_VPD', 'noTmin', 'onlyEPS', 'noFPAR', 'noPAR', 'all']
DRIVERS = ['FPAR', 'PAR', 'Tmin', 'VPD', 'TMINscalar', 'VPDscalar']
METHOD = 'pixel_minmax'


def ramp_up(x, x0, x1):
    return np.clip((x - x0) / (x1 - x0), 0., 1.)


def ramp_down(x, x0, x1):
    return np.clip((x1 - x) / (x1 - x0), 0., 1.)


def fpar_from_evi2(e, lo, den):
    return np.clip((e - lo) / den, 0., 1.).astype(np.float32)


def crop_to_grid(a, path, x0):
    if a.shape == (NY, NX):
        return a
    if a.ndim != 2 or a.shape[0] < NY or a.shape[1] < x0 + NX:
        raise ValueError(f'{path}: cannot crop {a.shape} to {(NY, NX)} at x0={x0}')
    return a[:NY, x0:x0+NX]


def read_mask(path, x0):
    a = np.load(path) if str(path).endswith('.npy') else tifffile.imread(path)
    return crop_to_grid(a, path, x0)


def roi_indices(roi, lcm_path, x0):
    idx = np.flatnonzero(((read_mask(roi, x0) != 0) & (read_mask(lcm_path, x0) == 10)).ravel())
    if not idx.size:
        raise ValueError('No cropland pixels in ROI')
    return idx


def open_evi2(root, year):
    path = root / f'LOESS_EVI2_{year}.flt'
    if not path.is_file():
        path = root / f'LOESS_EVI2_{year % 100}.flt'
    if not path.is_file():
        raise FileNotFoundError(path)
    days, rem = divmod(path.stat().st_size, 2 * NY * NX)
    if rem or days not in (365, 366):
        raise ValueError(f'{path}: unexpected size, inferred {days} days')
    return np.memmap(path, dtype=np.int16, mode='r', shape=(days, NY, NX))


def read_evi2(mm, day, idx):
    raw = mm[day].ravel()[idx]
    e = raw.astype(np.float32) * SCALE
    e[raw <= -9000] = np.nan
    return e


def build_bounds(blocks, idx, years, root, tag, rebuild=False):
    """Reuse the main GPP bounds if their metadata matches; otherwise compute
    exactly the same min/max over ROI pixels, including all available days.
    """
    prefix = root / f'EVI2_bounds_{years[0]}_{years[-1]}_{tag}'
    paths = [Path(str(prefix) + x) for x in ('_min.npy', '_max.npy', '_den.npy', '_meta.json')]
    if not rebuild and all(p.is_file() for p in paths):
        meta = json.loads(paths[3].read_text())
        if meta.get('years') == years and meta.get('method') == 'pixel-wise min/max across all target years':
            low, high, den = [np.load(p, mmap_mode='r') for p in paths[:3]]
            if all(a.shape == (NY, NX) for a in (low, high, den)):
                lo, hi, dd = [a.ravel()[idx].astype(np.float32) for a in (low, high, den)]
                dd[(~np.isfinite(dd)) | (dd <= 0)] = np.nan
                print('Using main GPP bounds:', prefix)
                return lo, hi, dd
    print('Building ROI pixel min/max from the original EVI2 data')
    lo = np.full(idx.size, np.inf, dtype=np.float32)
    hi = np.full(idx.size, -np.inf, dtype=np.float32)
    for year, mm in zip(years, blocks):
        for day in tqdm(range(mm.shape[0]), desc=f'Bounds {year}'):
            e = read_evi2(mm, day, idx)
            np.fmin(lo, e, out=lo)
            np.fmax(hi, e, out=hi)
    lo[~np.isfinite(lo)] = np.nan
    hi[~np.isfinite(hi)] = np.nan
    den = hi - lo
    den[(~np.isfinite(den)) | (den <= 0)] = np.nan
    return lo, hi, den


def read_climate(year, doy, idx, args):
    """Read climate using original Setting readers or configured binary format."""
    p = args.srad_dir / f'{year}{doy:03d}.srad.SE.flt'
    t = args.tmp_dir / f'{year}{doy:03d}.tmp.SE.flt'
    v = args.vpd_dir / f'{year}{doy:03d}.vpd.SE.flt'
    empty = lambda: np.full(idx.size, np.nan, dtype=np.float32)
    def read(path, variable, scale):
        if not path.is_file():
            return empty()
        if args.setting is not None:
            reader = args.setting.opendata6 if variable == 'srad' else args.setting.opendata5
            raw = reader(str(path))
        else:
            dtype = np.dtype(args.srad_dtype if variable == 'srad' else args.climate_dtype)
            shape = (args.raw_height, args.raw_width)
            expected = shape[0] * shape[1] * dtype.itemsize
            if path.stat().st_size != expected:
                raise ValueError(f'{path}: {path.stat().st_size} bytes; expected {expected} for {shape}, {dtype}. Check raw grid/dtype or use --setting-dir.')
            raw = np.memmap(path, dtype=dtype, mode='r', shape=shape)
        arr = crop_to_grid(raw, path, args.x0).astype(np.float32) / scale
        return arr.ravel()[idx]
    P = read(p, 'srad', 10000.)
    P[P < 0] = np.nan
    P *= .45
    T = read(t, 'tmin', 100.)
    T[(T < -100) | (T > 100)] = np.nan
    V = read(v, 'vpd', 100.)
    V[V < 0] = np.nan
    V *= 1000.  # kPa -> Pa
    return P, T, V


def mean_over_years(x):
    valid = np.isfinite(x)
    n = valid.sum(axis=0)
    s = np.sum(x, axis=0, where=valid, dtype=np.float64)
    result = np.full(n.shape, np.nan, dtype=np.float32)
    np.divide(s, n, out=result, where=n > 0)
    return result


def mean_sd(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    if not a.size:
        return np.nan, np.nan
    return float(a.mean(dtype=np.float64)), float(a.std(ddof=1, dtype=np.float64)) if a.size > 1 else np.nan


def annual_mean(total, count):
    result = np.full(total.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=result, where=count > 0)
    return result


def calculate(blocks, years, idx, lo, den, args):
    """Compute climatologies one DOY at a time (no huge daily climate cache).
    For each year all masks share the all-dynamic model's valid pixel-days.
    The all-dynamic annual sums therefore match the main GPP computation
    for the same pixels and input records, up to floating-point rounding.
    DOY is the ordinal index of the source products, as in GPP_calculation.
    """
    ny, npix = len(years), idx.size
    sums = np.zeros((ny, 16, npix), dtype=np.float32)
    driver_sums = np.zeros((ny, len(DRIVERS), npix), dtype=np.float32)
    counts = np.zeros((ny, npix), dtype=np.uint16)
    files_all3 = np.zeros(ny, dtype=np.int16)
    ndays = [mm.shape[0] for mm in blocks]
    for day in tqdm(range(max(ndays)), desc='16 GPP simulations + annual drivers'):
        active = [i for i, n in enumerate(ndays) if day < n]
        # Dimensions: available years x (PAR,Tmin,VPD,EVI2) x ROI pixels.
        daily = np.empty((len(active), 4, npix), dtype=np.float32)
        for j, i in enumerate(active):
            year = years[i]
            daily[j, :3] = read_climate(year, day + 1, idx, args)
            daily[j, 3] = read_evi2(blocks[i], day, idx)
            paths = [args.srad_dir / f'{year}{day+1:03d}.srad.SE.flt',
                     args.tmp_dir / f'{year}{day+1:03d}.tmp.SE.flt',
                     args.vpd_dir / f'{year}{day+1:03d}.vpd.SE.flt']
            files_all3[i] += all(p.is_file() for p in paths)
        Pc, Tmc, Vpc, Ec = mean_over_years(daily)
        Fc = fpar_from_evi2(Ec, lo, den)
        Tc = ramp_up(Tmc, TMINFULL, TMINSTART)
        Vc = ramp_down(Vpc, VPDSTART, VPDFULL)
        for j, i in enumerate(active):
            P, Tm, Vp, E = daily[j]
            F = fpar_from_evi2(E, lo, den)
            T = ramp_up(Tm, TMINFULL, TMINSTART)
            V = ramp_down(Vp, VPDSTART, VPDFULL)
            ok = np.isfinite(P) & np.isfinite(F) & np.isfinite(T) & np.isfinite(V)
            # Current finite drivers imply finite matching climatologies;
            # the explicit check also catches corrupt/nonfinite cached bounds.
            ok &= np.isfinite(Pc) & np.isfinite(Fc) & np.isfinite(Tc) & np.isfinite(Vc)
            if not ok.any():
                continue
            counts[i, ok] += 1
            for k, a in enumerate((F, P, Tm, Vp, T, V)):
                driver_sums[i, k, ok] += a[ok]
            pdyn, pfix = P[ok], Pc[ok]
            fdyn, ffix = F[ok], Fc[ok]
            tdyn, tfix = T[ok], Tc[ok]
            vdyn, vfix = V[ok], Vc[ok]
            for mask in range(16):
                par = pdyn if mask & 1 else pfix
                fpar = fdyn if mask & 2 else ffix
                t = tdyn if mask & 4 else tfix
                v = vdyn if mask & 8 else vfix
                sums[i, mask, ok] += par * fpar * (EPS_MAX * t * v) * 1000.
    # Explicitly exclude pixels with no valid GPP days in a given year.
    for i in range(ny):
        sums[i, :, counts[i] == 0] = np.nan
    common = (counts > 0).all(axis=0) & np.isfinite(sums).all(axis=(0, 1))
    if not common.any():
        raise RuntimeError('No cropland pixel valid in all years and simulations')
    return sums, driver_sums, counts, common, files_all3


def write_results(args, years, idx, lo, hi, den, sums, ds, counts, common, files_all3, ndays):
    cache = args.outdir / f'cache_{args.name}'
    vpix_dir = args.outdir
    cache.mkdir(parents=True, exist_ok=True)
    vpix_dir.mkdir(parents=True, exist_ok=True)
    # Store the ROI order used by all vpix arrays; do not reuse an old ROI cache.
    np.savez_compressed(cache / 'roi_flat_idx.npz', flat_idx=idx)
    np.savez_compressed(cache / 'bounds_pixel_minmax.npz', lo=lo, hi=hi, den=den, years=years)
    np.save(cache / 'common_valid_pixels_minmax.npy', common)
    meta = {'method': METHOD, 'years': years, 'ndays_by_year': ndays,
            'npix': int(idx.size), 'n_common': int(common.sum()),
            'aggregation': 'unweighted common pixels; matched daily validity across masks',
            'vpix_dir': str(vpix_dir)}
    (cache / 'pixel_minmax_meta.json').write_text(json.dumps(meta, indent=2))
    rows, climate_rows = [], []
    pix_dir = args.outdir / f'{args.name}_annualpix_fixed'
    if args.save_pix:
        pix_dir.mkdir(parents=True, exist_ok=True)
    for i, year in enumerate(years):
        # Keep original ROI pixel order and per-year missing pixels for Shapley.
        np.save(vpix_dir / f'{args.name}_counterfactual_GPP_{year}.npy', sums[i])
        np.save(cache / f'valid_days_{year}.npy', counts[i])
        v = sums[i][:, common]
        row = {'year': year, 'FPAR_scaling': METHOD, 'n_common_pixels': int(common.sum()),
               'n_source_days': ndays[i], 'GPP_validDays_mean': float(counts[i, common].mean())}
        for k, name in enumerate(MASK_NAMES):
            mu, sd = mean_sd(v[k])
            row[f'GPP_{name}_sum'] = mu
            row[f'GPP_{name}_ROIsd'] = sd
        row['GPP_annualSum_ROIsd'] = row['GPP_all_ROIsd']  # legacy Fig 5 name
        row['GPP_delta_ROIsd'] = mean_sd(v[15] - v[13])[1]
        rows.append(row)
        cr = {'year': year, 'FPAR_scaling': METHOD, 'n_common_pixels': int(common.sum()),
              'n_days_files_all3': int(files_all3[i]), 'n_source_days': ndays[i]}
        for k, name in enumerate(DRIVERS):
            vals = annual_mean(ds[i, k], counts[i])
            mu, sd = mean_sd(vals[common])
            suffix = '_Pa' if name == 'VPD' else ''
            cr[f'{name}_annualMean_ROImean{suffix}'] = mu
            cr[f'{name}_annualMean_ROIsd{suffix}'] = sd
            if name == 'VPD':
                cr['VPD_annualMean_ROImean_kPa'] = mu / 1000.
                cr['VPD_annualMean_ROIsd_kPa'] = sd / 1000.
            count_mu, count_sd = mean_sd(counts[i, common])
            cr[f'{name}_validDays_mean'] = count_mu
            cr[f'{name}_validDays_sd'] = count_sd
            if args.save_pix:
                np.save(pix_dir / f'{name}mean_pix_{year}.npy', vals)
        cr['FPAR_annualSum_ROImean'], cr['FPAR_annualSum_ROIsd'] = mean_sd(ds[i, 0, common])
        if args.save_pix:
            np.save(pix_dir / f'FPARsum_pix_{year}.npy', np.where(counts[i] > 0, ds[i, 0], np.nan))
            np.save(pix_dir / f'FPARvalidDays_pix_{year}.npy', counts[i])
        climate_rows.append(cr)
    gpp_path = args.outdir / f'{args.name}_pixel_counterfactual_fixed.csv'
    cv_path = args.outdir / f'{args.name}_FPAR_and_Climate_annual_fixed.csv'
    pd.DataFrame(rows).to_csv(gpp_path, index=False)
    pd.DataFrame(climate_rows).to_csv(cv_path, index=False)
    np.savez_compressed(args.outdir / f'{args.name}_counterfactual_metadata.npz',
                        flat_idx=idx, evi2_min=lo, evi2_max=hi, evi2_range=den,
                        years=np.asarray(years), common_valid=common,
                        method=METHOD, matched_pixel_days=True,
                        ndays_by_year=np.asarray(ndays))
    print('Saved:', gpp_path, cv_path, vpix_dir, sep='\n')
    print(f'Common pixels: {common.sum():,}/{idx.size:,}')
    for i, y in enumerate(years):
        print(f'{y}: {ndays[i]} source days; mean matched days = {counts[i, common].mean():.2f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('region', choices=REGIONS)
    ap.add_argument('--indir', type=Path, default=indir)
    ap.add_argument('--outdir', type=Path, default=outdir)
    ap.add_argument('--roi', type=Path, default=None)
    ap.add_argument('--evi2-dir', type=Path, default=None)
    ap.add_argument('--srad-dir', type=Path, default=None)
    ap.add_argument('--tmp-dir', type=Path, default=None)
    ap.add_argument('--vpd-dir', type=Path, default=None)
    ap.add_argument('--lcm-path', type=Path, default=None)
    ap.add_argument('--bounds-dir', type=Path, default=None)
    ap.add_argument('--tag', default='pix8yr')
    ap.add_argument('--rebuild-bounds', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--save-pix', action='store_true')
    ap.add_argument('--setting-dir', type=Path, default=None,
                    help='Directory containing original Setting.py; uses its opendata5/6 readers')
    ap.add_argument('--raw-height', type=int, default=NY)
    ap.add_argument('--raw-width', type=int, default=NX)
    ap.add_argument('--x0', type=int, default=200,
                    help='Crop offset for uncropped grids; already cropped grids are unchanged')
    ap.add_argument('--srad-dtype', default='<i4', help='Confirm SRAD type with source data')
    ap.add_argument('--climate-dtype', default='<i2', help='Confirm Tmin/VPD type with source data')
    args = ap.parse_args()
    args.name = args.region
    args.roi = args.roi or args.indir / f'{args.region}_mask.tif'
    for name in ('evi2_dir', 'srad_dir', 'tmp_dir', 'vpd_dir'):
        setattr(args, name, getattr(args, name) or args.indir)
    args.lcm_path = args.lcm_path or args.indir / 'SE.tif'
    args.setting = None
    if args.setting_dir is not None:
        if not (args.setting_dir / 'Setting.py').is_file():
            raise FileNotFoundError(args.setting_dir / 'Setting.py')
        sys.path.insert(0, str(args.setting_dir.resolve()))
        args.setting = importlib.import_module('Setting')
    else:
        print('Raw climate input:', args.raw_height, args.raw_width,
              'SRAD dtype:', args.srad_dtype, 'Tmin/VPD dtype:', args.climate_dtype)
    years = YEARS
    existing = [args.outdir / f'{args.name}_pixel_counterfactual_fixed.csv',
                args.outdir / f'{args.name}_FPAR_and_Climate_annual_fixed.csv',
                args.outdir / f'{args.name}_counterfactual_metadata.npz',
                *[args.outdir / f'{args.name}_counterfactual_GPP_{y}.npy' for y in years]]
    if not args.force and any(p.exists() for p in existing):
        raise FileExistsError('Existing output found. Use a new --outdir or --force to replace it.')
    args.outdir.mkdir(parents=True, exist_ok=True)
    idx = roi_indices(args.roi, args.lcm_path, args.x0)
    blocks = [open_evi2(args.evi2_dir, year) for year in years]
    lo, hi, den = build_bounds(blocks, idx, years, args.bounds_dir or args.evi2_dir,
                               args.tag, args.rebuild_bounds)
    sums, ds, counts, common, files = calculate(blocks, years, idx, lo, den, args)
    write_results(args, years, idx, lo, hi, den, sums, ds, counts, common, files,
                  [b.shape[0] for b in blocks])


if __name__ == '__main__':
    main()
