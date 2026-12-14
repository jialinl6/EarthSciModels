#!/usr/bin/env python3
"""The two monthly climatologies of the column photolysis component (FJColumn) as data files, one file per calendar
month, AT THEIR SOURCE RESOLUTION (no model grid in them), read by the loader ../../../earthsci_data/fjclim.esm:

  ../../../earthsci_data/fjclim/fjclim.m<MM>.nc        MM = 01 .. 12
      UVALB[time 1, lat 91, lon 144]   UV surface albedo (fraction) on GEOS-Chem's 2 x 2.5 global grid: the values
                                       of HEMCO/UVALBEDO/v2019-06/uvalbedo.geos.2x25.nc (variable UVALBD), month MM
      O3CLIM[time 1, band 18, lev 51]  Fast-J ozone climatology profile (ppm) by latitude band: the values of
                                       CHEM_INPUTS/FastJ_201204/fastj.jv_atms_dat.nc (variable O3[month, band, lev])
      lat, lon, lat_edge, lon_edge     the albedo grid, for the reader; the component carries the same edges

The component averages the albedo over each model cell and picks each row's ozone band itself, so these twelve files
serve every model grid. GEOS-FP carries neither field (it has the total ozone, which the component reads hourly, and
a visible-light albedo that GEOS-Chem does not use for photolysis). The run's month picks the file (reseact.esm,
`reseact_forcing`).

  python make_fjclim_files.py --uvalbedo <uvalbedo.geos.2x25.nc> --o3clim <fastj.jv_atms_dat.nc> [--out DIR]

Needs numpy and netCDF4. Small reads.
"""
import argparse
import os

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--uvalbedo", required=True, help="GEOS-Chem HEMCO/UVALBEDO/v2019-06/uvalbedo.geos.2x25.nc")
ap.add_argument("--o3clim", required=True, help="GEOS-Chem CHEM_INPUTS/FastJ_201204/fastj.jv_atms_dat.nc")
ap.add_argument("--out", default=os.path.abspath(HERE + "/../../../earthsci_data/fjclim"),
                help="folder for the files (default: earthsci_data/fjclim)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

with nc.Dataset(a.uvalbedo) as ds:
    ds.set_auto_maskandscale(False)
    alb = np.asarray(ds.variables["UVALBD"][:], dtype="<f8")                            # [month, lat, lon]
    slat = np.asarray(ds.variables["lat"][:], dtype="<f8")
    slon = np.asarray(ds.variables["lon"][:], dtype="<f8")
with nc.Dataset(a.o3clim) as ds:
    ds.set_auto_maskandscale(False)
    o3 = np.asarray(ds.variables["O3"][:], dtype="<f8")                                 # [month, band, lev]
assert alb.shape == (12, 91, 144) and o3.shape == (12, 18, 51), (alb.shape, o3.shape)
if not (0.0 <= alb.min() and alb.max() <= 1.0):
    raise SystemExit("UVALBD is outside 0..1 (min %g max %g): not a fraction" % (alb.min(), alb.max()))
# the albedo grid: GEOS 2 x 2.5, half-height polar rows; the edges the component (gen_fjreal.py) carries
lat_edge = np.array([-90.0] + [-89.0 + 2.0 * r for r in range(90)] + [90.0])
lon_edge = np.array([-181.25 + 2.5 * c for c in range(145)])
assert np.array_equal(slat, np.concatenate([[-89.5], 0.5 * (lat_edge[1:-2] + lat_edge[2:-1]), [89.5]])), "albedo rows are not the GEOS 2 x 2.5 rows"
assert np.array_equal(slon, 0.5 * (lon_edge[:-1] + lon_edge[1:])), "albedo columns are not the GEOS 2 x 2.5 columns"

for month in range(1, 13):
    path = "%s/fjclim.m%02d.nc" % (a.out, month)
    tmp = path + ".tmp"
    with nc.Dataset(tmp, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("lat", 91)
        ds.createDimension("lon", 144)
        ds.createDimension("lat_e", 92)
        ds.createDimension("lon_e", 145)
        ds.createDimension("band", 18)
        ds.createDimension("lev", 51)
        ds.title = "Monthly climatologies of the column photolysis component (FJColumn), month %02d, source resolution" % month
        ds.month = np.int32(month)
        ds.sources = ("UVALB: GEOS-Chem HEMCO/UVALBEDO/v2019-06/uvalbedo.geos.2x25.nc (UVALBD); "
                      "O3CLIM: GEOS-Chem CHEM_INPUTS/FastJ_201204/fastj.jv_atms_dat.nc (O3)")
        ds.made_by = "EarthSciModels components/gaschem/fastjx/column/make_fjclim_files.py"
        # the label must not read "<unit> since <date>": readers parse that as a date and warn when it is none
        v = ds.createVariable("time", "f8", ("time",)); v.units = "months"; v[:] = [month - 1.0]
        v.long_name = "months from the start of the calendar year (January = 0); a climatology, no year"
        v = ds.createVariable("lat", "f8", ("lat",)); v.units = "degrees_north"; v[:] = slat
        v = ds.createVariable("lon", "f8", ("lon",)); v.units = "degrees_east"; v[:] = slon
        v = ds.createVariable("lat_edge", "f8", ("lat_e",)); v.units = "degrees_north"; v[:] = lat_edge
        v = ds.createVariable("lon_edge", "f8", ("lon_e",)); v.units = "degrees_east"; v[:] = lon_edge
        v = ds.createVariable("UVALB", "f8", ("time", "lat", "lon")); v.units = "1"
        v.long_name = "UV surface albedo, monthly climatology, 2 x 2.5 global grid"; v[0, :, :] = alb[month - 1]
        v = ds.createVariable("O3CLIM", "f8", ("time", "band", "lev")); v.units = "ppm"
        v.long_name = "Fast-J ozone climatology profile by latitude band (18 bands of 10 degrees), 51 levels"; v[0, :, :] = o3[month - 1]
    with nc.Dataset(tmp) as ds:      # read back: what a reader gets must be the source's values
        ds.set_auto_maskandscale(False)
        ra = np.asarray(ds.variables["UVALB"][0], dtype="<f8"); ro = np.asarray(ds.variables["O3CLIM"][0], dtype="<f8")
    assert np.array_equal(ra, alb[month - 1]) and np.array_equal(ro, o3[month - 1]), "read-back differs"
    os.replace(tmp, path)
    print("month %02d: %s  albedo %.4f..%.4f (mean %.4f), ozone %.3e..%.3e ppm" %
          (month, os.path.basename(path), alb[month - 1].min(), alb[month - 1].max(), alb[month - 1].mean(),
           o3[month - 1].min(), o3[month - 1].max()))
print("written:", a.out)
