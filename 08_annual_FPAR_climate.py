#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export annual regional driver statistics from script 08.

Run 08_GPP_counterfactual.py first. Its annual summaries use the same
pixel-wise 2016-2023 EVI2 min/max, matched valid pixel-days and common
cropland pixels as the 16 GPP simulations. Temperature and VPD constraints
are calculated daily per pixel before averaging. No raw data are reread.

Input: <region>_FPAR_and_Climate_annual_fixed.csv (from 08)
Output: <region>_annual_drivers.csv (original 07 column convention, plus
        constraint summaries and provenance). Spatial SD uses ddof=1.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

indir = Path('./indir')
outdir = Path('./outdir')
YEARS = list(range(2016, 2024))
REGIONS = ('ChaoPhraya', 'Irrawaddy', 'Mekong', 'Java')


def process_region(region, input_dir, output_dir):
    path = input_dir / f'{region}_FPAR_and_Climate_annual_fixed.csv'
    df = pd.read_csv(path).sort_values('year').reset_index(drop=True)
    if df['year'].tolist() != YEARS:
        raise ValueError(f'{path}: expected one row for each of 2016-2023')
    if not df['FPAR_scaling'].eq('pixel_minmax').all():
        raise ValueError(f'{path}: run the revised script 08 first')
    if df['n_common_pixels'].nunique() != 1 or (df['n_common_pixels'] <= 0).any():
        raise ValueError(f'{path}: inconsistent common pixel count')
    result = pd.DataFrame({'Region': region, 'Year': df['year'],
                           'FPAR_scaling': df['FPAR_scaling'],
                           'n_common_pixels': df['n_common_pixels'],
                           'n_source_days': df['n_source_days']})
    for name in ('FPAR', 'PAR', 'Tmin', 'VPD', 'TMINscalar', 'VPDscalar'):
        unit = '_Pa' if name == 'VPD' else ''
        for suffix, col in (('mean', 'ROImean'), ('sd', 'ROIsd')):
            result[f'{name}_{suffix}{unit}'] = df[f'{name}_annualMean_{col}{unit}']
        result[f'{name}_validDays_mean'] = df[f'{name}_validDays_mean']
    if not np.isfinite(result.filter(regex=r'_mean(?:_Pa)?$').to_numpy()).all():
        raise ValueError(f'{path}: non-finite annual driver mean')
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f'{region}_annual_drivers.csv'
    result.to_csv(dest, index=False)
    print('Saved:', dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('region', choices=REGIONS)
    ap.add_argument('--indir', type=Path, default=indir, help='Output directory of script 08')
    ap.add_argument('--outdir', type=Path, default=outdir)
    args = ap.parse_args()
    process_region(args.region, args.indir, args.outdir)


if __name__ == '__main__':
    main()
