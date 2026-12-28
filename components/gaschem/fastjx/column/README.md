# Column Fast-JX

A second way to get the photolysis rates, beside the table Fast-JX (`../fastjx_interp_troposphere.esm`).

| | Table Fast-JX | Column Fast-JX |
|---|---|---|
| File | `../fastjx_interp_troposphere.esm` | `../fjreal_c3L30.esm` (component `FJColumn`) with `../fastjx_flux_input.esm` |
| What it computes | no radiation at run time: the 18 band fluxes are looked up in a table by pressure and sun angle (direct beam and clear-sky diffuse field of one climatological column) | the radiative transfer of each column at every step, with Cloud-J 8.0.2's physics: the column's own pressure, temperature, humidity and clouds, the total ozone of the weather data, 18 bands, scattering solved on 375 points per column |
| Inputs beside the weather | none | UV surface albedo and ozone profile shape of the model date's month (`../../../earthsci_data/fjclim.esm` and `fjclim/`) |
| Left out | clouds, the actual column | aerosols; the ozone profile shape is a climatology scaled to the weather data's total ozone (GEOS-Chem uses its own modelled ozone) |

The cross sections and the 13 photolysis rates are the same in both: the column component only replaces the 18 band
fluxes (`FJColumn.Fc_<band>` -> `FastJX.Fin_<band>`).

## License

The component `../fjreal_c3L30.esm`, its generator `gen_fjreal.py` and `constants/cloudj_constants.json` are ported from
[Cloud-J](https://github.com/geoschem/cloud-j) and are under GPL-3.0, not under this repository's MIT License. See
[LICENSE](../../../../LICENSE) and [the GPL-3.0 text](../../../../LICENSES/GPL-3.0.txt).

## Using it

Run the model file that mounts the component instead of the base model file. The generator writes both:

    python gen_fjreal.py --nlev 30 --sub 3x27,6x4,3x3 --clouds 1 --beam interp --spacing log --spelling sweep \
                         --geom loop --darkskip 1 --fuse 1 --clim input --tag c3L30

- `../fjreal_c3L30.esm`: the component (585 equations). Nothing in it depends on the horizontal grid or on the month.
- `<model repository>/reseact_fjreal_c3L30.esm`: the model repository's `reseact.esm` with `FJColumn` and the loader
  `FJClim` mounted (`--model-repo`; default: the checkout `reseact.esm` beside this repository). `--nlev` must be the
  model's level count.

What the runner needs (reseact.esm, branch `column-fastjx`):

- `RESEACT_MODEL=<...>/reseact_fjreal_c3L30.esm`, `RESEACT_FJ_COLUMN=1` (five more weather fields),
  `RESEACT_PRUNE_UNREAD=FJColumn.` (keeps the component's internal arrays out of the transport part);
- the compiler with the fast column loop: EarthSciAST fork, branch `perf/recurrence-group-sweep`, with
  `ESS_RECURRENCE_GROUP_TEMPORARIES=1 ESS_RECURRENCE_GROUP_FUSE=1` (both off by default).

## The month

The UV albedo and the ozone profile shape are monthly climatologies (GEOS-Chem's own two input files; GEOS-FP has
neither). They are time-dependent data inputs that follow the model date: the runner reads
`fjclim/fjclim.m<MM>.nc` for the month the model clock is in and holds it through that month. No setting chooses
the month. A missing file stops the run.

Bind them as time-dependent data, not as constants read once. As constants they make the averaging arrays of the
next section constants too, and the compiler copies a constant array's whole definition into every reader: the
chemistry part of reseact.esm then built in 1,310 s against 103 s (same results).

## Any model grid

The twelve files hold the two fields at their SOURCE resolution: the albedo on GEOS-Chem's 2 x 2.5 global grid, the
ozone profile by 10-degree latitude band. The component does the rest for whatever grid the model runs on:

- albedo: the average over each model cell, weights = overlap in longitude x overlap in sin(latitude) with the
  source cells (the cell is the column's centre +- half the grid spacing, from `Transport3D`);
- ozone: each row takes the band of its latitude, as GEOS-Chem does.

So there is no file per resolution. `make_fjclim_files.py` copies the two source files' values into the twelve files.

`--clim inline` writes one month's numbers on the 4 x 5 grid into the component instead (`--month`, constants for
January and July only). The runner refuses such a model file when its month is not the run's. Not for normal use.

## Files

- `gen_fjreal.py`, `esmlib.py`: the generator. Its long option list is the history of how the component was made
  fast; the command above is the version in use. `--bands` (fewer bands) is not to be used for results.
- `constants/cloudj_constants.json`: Cloud-J 8.0.2 tables; `constants/aux_constants_m01.json`, `_m07.json`: hybrid
  coefficients, and the two months' climatologies for `--clim inline`.
- `make_fjclim_files.py`: the monthly files.

## What was checked (11 December 2026)

- Component alone against a Julia port of Cloud-J's solver on the same inputs (the port matches the Fortran
  Cloud-J to 4e-13): 391,592 of 589,680 flux values bit-identical, the largest relative difference 4.4e-14. With
  the solver's own point positions (215 points): 20,578 of 20,736 bit-identical, largest 1.8e-15 (July); 16,981 of
  17,280, largest 2.2e-15 (January, the same component file). The ozone columns are exactly equal; the albedo
  average is summed in another order than the reference's.
- Against the earlier form with the two fields pre-averaged on the model grid, in the model: 4 x 5 day, 226 of
  2,601 digest numbers differ, largest 1.0e-15; 0.5 x 0.625 small box, none differ. Same cost per step.
- In the model at 4 x 5 (CONUS box 13 x 7 x 30, exclusive node; measured before the two fields became inputs):
  forward day 780 s against 746 s with the table (288 steps 150 s against 171 s; the chemistry part builds in
  112 s against 60 s).
- In the model at 0.5 x 0.625 (94 x 51 x 30, 20 threads, shared node, two-hour windows): photolysis 0.68 s (night)
  and 0.78 s (day) per step of 5.8 s and 9.3 s; the chemistry part builds in 155 s against 53 s with the table;
  peak memory 84 GB against 26-29 GB. One day on that box (another node): 3,859 s against 3,798 s with the table,
  photolysis 1.10 s per step, peak memory 81 GB against 28 GB.

## What was checked (14 and 15 December 2026)

- Against the photolysis rates GEOS-Chem saved (GEOS-Chem Classic 14.7.1, 2 July 2016, 0.5 x 0.625, 4,794 columns
  matched cell by cell, 24 hourly instants, clouds included, daylight, surface; ours / GEOS-Chem in the median,
  R2 in brackets): NO2 1.01 (0.985) against 1.27 (0.750) with the table; H2O2 1.04, CH2O 1.02, CH3OOH 1.03
  (0.990 each) against 1.43, 1.40, 1.38; O3 -> O(1D) 1.14 (0.978) against 1.66 (0.845).
- The same for a winter day, 2 November 2016: NO2 1.03 (0.958) against 1.30 (0.721) with the table; H2O2 1.09,
  CH2O 1.05, CH3OOH 1.06 (0.966 to 0.968) against 1.41, 1.38, 1.36; O3 -> O(1D) 1.42 (0.956) against 1.54 (0.903).
  O3 -> O(1D) is 31 to 42 % high at every level that day, and at 760 hPa the table is the closer one (1.21 against
  1.35).
- The difference in O3 -> O(1D) follows the ozone column. GEOS-Chem's photolysis uses its own modelled ozone; this
  component scales a climatological profile to the weather data's total ozone. GEOS-Chem's modelled column was
  2 % (2 July) and 15 % (2 November) more than the weather data's. Cell by cell, the ratio of the rates rises with
  the ratio of the columns, with the same slope on both days (a 1 % larger column, about 1.8 to 2 % in the rate);
  NO2 shows no such dependence. At equal columns the component is within about 1 % of GEOS-Chem at 227 hPa and
  6 to 9 % high at the surface (November: an extrapolation, no cell has equal columns). The 6 to 9 % at the
  surface are not explained (no aerosols here; other temperature for the cross sections).
- The gradient driver of `reseact.esm` (`run_reseact_adjoint.jl`, branch `column-fastjx`), box 6 x 6 x 30, three
  steps: finite differences agree with the backward sweep to 1.1e-9 to 1.6e-9; one process and two chemistry
  workers agree to 1e-13. The 18 layer fluxes are inputs there: no derivative is formed through the component.
- Memory at 0.5 x 0.625: the built component holds 58.5 GB, 12.2 MB per column: 38 GB of stored intermediate
  fields of the column solve and about 20 GB of integer index tables (the chemistry part holds 61.7 GB against
  2.8 GB with the table).
- Not checked yet: more than one day per season against GEOS-Chem; the gradient driver at 0.5 x 0.625.
