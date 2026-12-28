#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Ported from Cloud-J 8.0.2 (https://github.com/geoschem/cloud-j), with changes; see LICENSE at the repository root.
"""GENERATOR OF THE COLUMN FAST-JX COMPONENT (FJColumn). This file lies in
EarthSciModels/components/gaschem/fastjx/column/ and writes

  ../fjreal_<tag>.esm                               the component (model FJColumn)
  <model repository>/reseact_fjreal_<tag>.esm       the model variant: the model repository's reseact.esm with FJColumn
                                                    mounted in place of the table Fast-JX (--model-repo; default: the
                                                    checkout named reseact.esm beside EarthSciModels, the layout the
                                                    model's own references assume)
  and with --standalone NLON NLAT: <--standalone-dir>/standalone_<tag>.esm (a stateless test document)

The version in use (375 points per column, loop form, the month's climatologies as data inputs):

  python gen_fjreal.py --nlev 30 --sub 3x27,6x4,3x3 --clouds 1 --beam interp --spacing log --spelling sweep \
                       --geom loop --darkskip 1 --fuse 1 --clim input --tag c3L30

Constants: constants/cloudj_constants.json (Cloud-J 8.0.2 tables) and constants/aux_constants_m<MM>.json (the hybrid
coefficients; and, for --clim inline only, one month's albedo and ozone climatology: months 01 and 07).
The monthly files of --clim input are made by make_fjclim_files.py. The history of the options is in the text below
(written while the component was developed; the test numbers are that work's).

--- original header ---
test9: the column photolysis component FJColumn with the REAL Cloud-J 8.0.2 physics (a verified Julia port of
Cloud-J's solver, routine by routine), in the spelling test7 found working: UNROLLED (no recurrence sweep; one array per
scattering-grid level / per layer of a vertical chain) and STEP CLOCK (nothing reads `t`; the component reads the
1-element live buffer FJColumn.tclock that the runner writes each macro step), so that the compiler puts the whole
column calculation into its discrete cache.

  gen_fjreal.py --nlev 8|30 [--sub PATTERN] [--clouds 0|1] [--month 7] [--tag NAME] [--standalone NLON NLAT]

PATTERN = the FIXED number of inserted sub-layers per layer (Cloud-J's JXTRA), layers 1..73 counted from the surface:
  "0" (none), "1x34" (1 in layers 1..34), "2x20,1x14" (2 in layers 1..20, then 1 in the next 14), or 73 comma-separated
  integers.  The positions inside a layer are computed from the data exactly as OPMIE places them for that count.
--clouds 0: clear sky (Cloud-J CLDFLAG 1); 1: GEOS-Chem's cloud_scheme_flag 3 (water paths x cloud fraction^1.5,
  cloud in layers 1..34 only).

Writes, in THIS folder's copies (test9_component_real/repos/):
  EarthSciModels/components/gaschem/fastjx/fjreal_<tag>.esm      the component (model FJColumn)
  reseact.esm/reseact_fjreal_<tag>.esm                             the model variant: reseact.esm with FastJX mounted
        from fastjx_flux_input.esm (band fluxes are inputs Fin_<band>), FJColumn mounted by ref, couplings
        GEOSFP.{PS,T,QV,CLOUD,QL,QI,TAUCLW,TAUCLI,TO3} -> FJColumn.F_*, Transport3D.{t_ref,latp,lonp} -> FJColumn,
        FJColumn.Fc_<band> -> FastJX.Fin_<band>
  and with --standalone NLON NLAT: docs/standalone_<tag>.esm, the component INLINED in a stateless test document
        (one dummy state reading the 18 outputs) for the milestone checks M1/M2 (scripts/m1_check.jl).

Inputs of the column (everything the flux pipeline's FluxCommon.prepare_column! uses), each blended in time on the step
clock exactly as the model blends its weather (weight frac((t - phase)/dt)):
  I3 (phase 0, 3 h):      PS [hPa], T [K], QV [kg/kg] on all 72 native levels
  A3cld (phase 1.5 h, 3 h): CLOUD, QL, QI, TAUCLW, TAUCLI (levels 1..34 used)
  A1 (phase 0.5 h, 1 h):  TO3 [Dobson units]
Constants inline (JSON `const` arrays), not providers: the spectral and cloud tables are a few hundred numbers that
never change; the UV albedo and the ozone climatology of the month are fixed for a run (the runner already refuses a
run that crosses a month: NEI); inline constants keep the component one self-contained document and cost no reads.
"""
import argparse
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from esmlib import *  # noqa: F401,F403

COMPDIR = os.path.dirname(HERE)                                    # components/gaschem/fastjx
CONST = f"{HERE}/constants"
REPOS = os.path.dirname(os.path.abspath(f"{COMPDIR}/../../.."))    # the folder that holds the EarthSciModels checkout
FLUXIN_COMP = "../EarthSciModels/components/gaschem/fastjx/fastjx_flux_input.esm"

BANDS = ["187", "191", "193", "196", "202", "208", "211", "214", "261", "267", "277", "295",
         "303", "310", "316", "333", "380", "574"]
NB = 18
NLEG = 8
G = range(1, 5)
L1U = 73          # layers of the column: 72 GEOS-FP layers + the layer above the model top (Cloud-J's L1U)
NE = L1U + 1      # edges
NCLD = 34         # layers that may hold cloud (GEOS-Chem num_levs_with_cloud = Cloud-J LWEPAR)
NNAT = 72         # native GEOS-FP levels
NGLAT, NGLON = 46, 72

K = json.load(open(f"{CONST}/cloudj_constants.json"))
EMU = (None,) + tuple(K["EMU"])
WT = (None,) + tuple(K["WT"])
PM = [None] + [[None] + list(row) for row in K["PM"]]            # PM[i][m], Legendre polynomials at the Gauss points
LC1 = [0.0, 0.0] + [2.0 - 1.0 / float(m - 1) for m in range(3, NLEG + 1)]
LC2 = [0.0, 0.0] + [1.0 - 1.0 / float(m - 1) for m in range(3, NLEG + 1)]

# loop symbols (prefixed so that an inlined definition cannot capture a reader's index)
QI, QJ, QK, QL, QE, QW, QM, QN = "qi", "qj", "qk", "ql", "qe", "qw", "qm", "qn"
QG, QO, QS = "qg", "qo", "qs"     # test19 (--spelling sweep): scattering-grid point, odd grid point, spacing power
QY, QX, QD = "qy", "qx", "qd"     # --clim input: row and column of the albedo source grid, ozone latitude band
# The grid of the UV albedo source (GEOS-Chem's uvalbedo.geos.2x25.nc): 91 rows with half-height polar rows (centres
# -89.5, -88, -86, ..., 88, 89.5), 144 columns (centres -180, -177.5, ..., 177.5); the cell edges:
ALB_LAT_EDGES = [-90.0] + [-89.0 + 2.0 * r for r in range(90)] + [90.0]
ALB_LON_EDGES = [-181.25 + 2.5 * c for c in range(145)]
N_ALB_LAT, N_ALB_LON, N_O3_BAND = 91, 144, 18
assert len(ALB_LAT_EDGES) == N_ALB_LAT + 1 and ALB_LAT_EDGES[-2] == 89.0


def lsum(terms):
    e = terms[0]
    for t in terms[1:]:
        e = op("+", e, t)
    return e


def lsub(first, terms):
    e = first
    for t in terms:
        e = op("-", e, t)
    return e


def m2(a, b):
    return op("*", a, b)


def cst(values):
    return op("const", value=[float(v) for v in values])


def cmin(a, b):
    return op("min", a, b)


def cmax(a, b):
    return op("max", a, b)


def gt(a, b):
    return op(">", a, b)


def lt(a, b):
    return op("<", a, b)


def land(*a):
    return op("and", *a)


def lnot(a):
    return op("not", a)


def flag(c):
    """a 0/1 indicator array value"""
    return ifelse(c, 1.0, 0.0)


def on(name, *ix):
    """indicator array read as a condition"""
    return gt(idx(name, *ix), 0.5)


def clamp1(x):
    """argument of asin / acos: the compiled kernels evaluate both branches of an ifelse and Julia's asin/acos THROW
    outside [-1, 1]; for every value the solver itself uses the argument is inside, so the clamp changes nothing there"""
    return cmin(1.0, cmax(-1.0, x))


def parse_pattern(s):
    s = s.strip()
    if s in ("0", ""):
        return [0] * L1U
    if "x" in s:
        out = []
        for part in s.split(","):
            n, cnt = part.split("x")
            out += [int(n)] * int(cnt)
        assert len(out) <= L1U, "pattern longer than 73 layers"
        return out + [0] * (L1U - len(out))
    v = [int(x) for x in s.split(",")]
    assert len(v) == L1U, "a list pattern needs 73 integers"
    return v


class Col:
    def __init__(self, a):
        self.a = a
        self.NLEV = a.nlev
        self.clouds = bool(a.clouds)
        # test19: --spelling sweep writes the scattering grid and the block solve as arrays along the grid (index set
        # fjg, ND points) with recurrences and recurrence groups, instead of one array per grid point.
        self.sweep = getattr(a, "spelling", "unrolled") == "sweep"
        # test21: --pair "A|B" = TWO scattering grids (patterns A and B) solved side by side and the layer fluxes
        # extrapolated from them (see build). The two patterns must cut every cut layer in a fixed ratio of pieces.
        self.pair = [x.strip() for x in a.pair.split("|")] if getattr(a, "pair", "") else None
        if self.pair:
            assert self.sweep and len(self.pair) == 2, "--pair needs --spelling sweep and two patterns A|B"
        self.members = []
        self.gloop = getattr(a, "geom", "unrolled") == "loop"
        assert not self.gloop or self.sweep, "--geom loop needs --spelling sweep"
        # test22: --bands "12-18" = only these wavelength bands are computed (index set fjb then has that many entries);
        # the outputs of the other bands are zero. In the model's 30 levels (all below 222 hPa) bands 1-11 carry
        # nothing: test22 runs/b2_bands (largest change of a J-value the model uses, with bands 1-11 dropped: 9e-4 for
        # PAN, 4e-5 for N2O5, below 2e-5 for the others).
        bs = getattr(a, "bands", "") or "1-18"
        lo, hi = (int(x) for x in bs.split("-"))
        assert 1 <= lo <= hi <= NB, "--bands LO-HI within 1..18"
        self.bsel = list(range(lo - 1, hi))               # 0-based indices of the computed bands
        self.bpos = {b + 1: i + 1 for i, b in enumerate(self.bsel)}      # band number (1..18) -> position on fjb
        assert 18 in self.bpos, "band 18 must be computed (the spacing of the grid uses its cloud optical depth)"
        self.set_grid(self.pair[0] if self.pair else a.sub)
        self.Xc = [(QI, "lon"), (QJ, "lat")]
        self.X = [(QW, "fjb")] + self.Xc
        self.xs = [s for s, _ in self.X]
        self.xcs = [s for s, _ in self.Xc]
        self.vars = {}
        self.eqs = []
        self.n_lu = 0
        self.couple_in = []
        self.imports = []
        self.aux = json.load(open(f"{CONST}/aux_constants_m{a.month:02d}.json"))
        self.clim_input = (a.clim == "input")      # test23: the monthly tables are data inputs, not constants

    def set_grid(self, pattern):
        """OPMIE's grid bookkeeping (static for a fixed pattern)"""
        self.jx = parse_pattern(pattern)
        assert all(0 <= x <= 100 for x in self.jx)
        self.l2lev = [None, 1]
        for e in range(2, NE + 1):
            self.l2lev.append(self.l2lev[e - 1] + 1 + self.jx[e - 2])
        self.ND = 2 * L1U + 2 * sum(self.jx) + 1
        self.NO = (self.ND + 1) // 2          # odd grid points (edges and inserted points); point L = 2 o - 1
        self.lz_edge = [None] + [self.ND + 2 - 2 * self.l2lev[e] for e in range(1, NE + 1)]
        self.n_lu = 0

    # ------------------------------------------------------------------ declarations
    def par(self, name, shape=None, units="1", default=None, desc=None):
        v = {"type": "parameter", "units": units}
        if shape:
            v["shape"] = list(shape)
        if default is not None:
            v["default"] = default
        if desc:
            v["description"] = desc
        self.vars[name] = v

    def arr(self, name, axes, expr, units="1", desc=None, extra=None):
        assert name not in self.vars, name
        v = {"type": "unknown", "units": units}
        if axes:
            v["shape"] = [s for _, s in axes]
        if desc:
            v["description"] = desc
        self.vars[name] = v
        if axes:
            ranges = {s: frm(iset) for s, iset in axes}
            if extra:
                rhs = faq([s for s, _ in axes], {**ranges, **extra["ranges"]}, expr,
                          **{k: v for k, v in extra.items() if k != "ranges"})
            else:
                rhs = faq([s for s, _ in axes], ranges, expr)
        else:
            rhs = expr
        self.eqs.append({"lhs": name, "rhs": rhs})
        return name

    def C(self, name):                   # per-column value [lon, lat]
        return idx(name, QI, QJ)

    def CB(self, name):                  # per-column, per-band value [fjb, lon, lat]
        return idx(name, QW, QI, QJ)

    # ================================================================== 1. clock, weights, sun
    def clock(self):
        self.par("tclock", ["fjone"], units="s", default=0.0,
                 desc="Model time (s) at which this component evaluates: the runner writes the macro step's midpoint here "
                      "before the step (a live buffer; `t` is not read anywhere in this component).")
        self.arr("tclk", [], idx("tclock", 1), units="s")

        def frac(ref, dt):
            x = div(sub("tclk", ref), dt)
            return sub(x, op("floor", copy.deepcopy(x)))
        self.arr("wI3", [], frac(0.0, 10800.0), desc="time weight of the I3 records (phase 0, 3 h), as GEOSFP.w_time_I3")
        self.arr("wA3", [], frac(5400.0, 10800.0), desc="time weight of the A3cld records (phase 1.5 h, 3 h)")
        self.arr("wA1", [], frac(1800.0, 3600.0), desc="time weight of the A1 records (phase 0.5 h, 1 h)")
        self.own_sza("tclk")
        self.arr("cu0", self.Xc, clamp1(self.C("u0")), desc="cos(SZA) clamped to [-1, 1] (argument of acos)")
        self.arr("dark", self.Xc, flag(gt(div(op("acos", self.C("cu0")), K["PI_180"]), K["SZA_DARK"])),
                 desc="1 if the solar zenith angle exceeds 98 degrees (Cloud-J: nothing is calculated, all fluxes 0)")

    def own_sza(self, tname):
        """FastJX's solar chain (fastjx_flux_input.esm, equations t_utc ... cosSZA) with `t` -> the step clock and
        lat / long per column from Transport3D's coordinates (test7's own_sza)."""
        comp = json.load(open(f"{COMPDIR}/fastjx_flux_input.esm"))
        m = comp["models"]["FastJX"]
        self.imports = [x for x in m["expression_template_imports"] if x["ref"].endswith("calendar.esm")]
        scal = ["t_utc", "DOY", "utc_hours", "year", "yearday_temp", "gamma", "Eot", "DEC"]
        percol = ["timezone", "time_offset", "t_local", "tst", "AHR", "LAT", "cosSZA"]
        eqs = {e["lhs"]: e["rhs"] for e in m["equations"] if isinstance(e["lhs"], str)}
        self.par("t_ref", units="s", default=1451606400.0, desc="Epoch (Unix s) of model time 0; coupled from Transport3D.t_ref.")
        self.couple_in.append(("Transport3D.t_ref", "t_ref"))
        self.par("lat_in", ["lat"], units="deg", default=0.0, desc="Latitude of the columns, coupled from Transport3D.latp.")
        self.par("lon_in", ["lon"], units="deg", default=0.0, desc="Longitude of the columns, coupled from Transport3D.lonp.")
        self.couple_in.append(("Transport3D.latp", "lat_in"))
        self.couple_in.append(("Transport3D.lonp", "lon_in"))

        def ren(e, per_column):
            if isinstance(e, str):
                if e == "t":
                    return tname
                if e == "lat":
                    return idx("lat_in", QJ)
                if e == "long":
                    return idx("lon_in", QI)
                if e in scal:
                    return "sz_" + e
                if e in percol:
                    assert per_column, e
                    return idx("sz_" + e, QI, QJ)
                return e
            if isinstance(e, dict):
                d = {k: v for k, v in e.items() if k not in ("args", "bindings")}
                if "args" in e:
                    d["args"] = [ren(x, per_column) for x in e["args"]]
                if "bindings" in e:
                    d["bindings"] = {k: ren(v, per_column) for k, v in e["bindings"].items()}
                return d
            return e
        un = lambda n: m["variables"][n].get("units", "1")
        for n in scal:
            self.arr("sz_" + n, [], ren(eqs[n], False), units=un(n))
        for n in percol:
            self.arr("sz_" + n, self.Xc, ren(eqs[n], True), units=un(n))
        self.arr("u0", self.Xc, idx("sz_cosSZA", QI, QJ), desc="cosine of the solar zenith angle of the column (own copy of FastJX's chain)")

    # ================================================================== 2. the column (flux_pipeline FluxCommon.prepare_column!)
    def native(self, F, w, lev=None):
        """(1 - w) F[1, ...] + w F[2, ...] at the column's native cell (the model's blend, FluxCommon.blend)"""
        lat_i = op("+", "LAT0", QJ)
        lon_i = op("+", "LON0", QI)
        lead = [] if lev is None else [lev]
        return op("+", m2(sub(1.0, w), idx(F, 1, *lead, lat_i, lon_i)), m2(w, idx(F, 2, *lead, lat_i, lon_i)))

    def column(self):
        nat4 = ["gf_t", "gf_lev", "gf_lat", "gf_lon"]
        nat3 = ["gf_t", "gf_lat", "gf_lon"]
        ins = [("F_PS", "hPa", "GEOSFP.PS", nat3), ("F_T", "K", "GEOSFP.T", nat4), ("F_QV", "kg/kg", "GEOSFP.QV", nat4),
               ("F_TO3", "1", "GEOSFP.TO3", nat3)]
        if self.clouds:
            ins += [("F_CLOUD", "1", "GEOSFP.CLOUD", nat4), ("F_QL", "kg/kg", "GEOSFP.QL", nat4),
                    ("F_QI", "kg/kg", "GEOSFP.QI", nat4), ("F_TAUCLW", "1", "GEOSFP.TAUCLW", nat4),
                    ("F_TAUCLI", "1", "GEOSFP.TAUCLI", nat4)]
        for nm, un, src, shp in ins:
            self.par(nm, shp, units=un, default=0.0, desc=f"Native two-record field coupled from {src}" +
                     (" (Dobson units)" if nm == "F_TO3" else "") + ".")
            self.couple_in.append((src, nm))
        C, Xc = self.C, self.Xc
        lay = [(QL, "fjl")] + Xc
        edg = [(QE, "fje")] + Xc
        m72 = cmin(QL, NNAT)
        # surface pressure (Pa) and edge pressures (hPa); edge 74 = edge 73 / 10 (GEOS-Chem)
        self.arr("PSx", Xc, m2(100.0, self.native("F_PS", "wI3")), units="Pa", desc="surface pressure, the model's blend (Pa)")
        Ap = list(self.aux["Ap"]) + [self.aux["Ap"][-1]]
        Bp = list(self.aux["Bp"]) + [self.aux["Bp"][-1]]
        pe = lambda e: div(op("+", idx(cst(Ap), e), m2(idx(cst(Bp), e), C("PSx"))), 100.0)
        self.arr("ppp", edg, ifelse(le(QE, L1U), pe(QE), div(pe(L1U), 10.0)), units="hPa",
                 desc="pressure at the 74 edges (hPa): (Ap + Bp PS)/100, edge 74 = edge 73 / 10")
        PP = lambda e: idx("ppp", e, QI, QJ)
        self.arr("ttt", lay, self.native("F_T", "wI3", m72), units="K", desc="layer temperature: GEOS-FP T blended; layer 73 = layer 72")
        self.arr("qvb", lay, self.native("F_QV", "wI3", m72), units="kg/kg", desc="specific humidity blended")
        self.arr("ddd", lay, m2(sub(PP(QL), PP(op("+", QL, 1))), K["MASFAC"]), desc="air column of the layer, molecules cm^-2")
        # altitude edges (cm), a chain up the column: one array per edge
        if self.gloop:
            # test22, --geom loop: the same chain as ONE array along the edge index 1..73, a recurrence
            lm = sub(QL, 1)             # a recurrence: the branch not taken is not evaluated, the subscript stays plain
            self.arr("zz", lay, ifelse(le(QL, 1), m2(16.0e5, op("log10", div(1013.25, PP(1)))),
                                       sub(idx("zz", sub(QL, 1), QI, QJ), m2(op("log", div(PP(QL), PP(lm))),
                                                                              m2(K["BOLTZ_MASFAC"], idx("ttt", lm, QI, QJ))))),
                     desc="altitude of the edges 1..73 (cm), a chain up the column")
        else:
            self.arr("zz_1", Xc, m2(16.0e5, op("log10", div(1013.25, PP(1)))))
            for e in range(1, L1U):
                self.arr(f"zz_{e + 1}", Xc, sub(C(f"zz_{e}"), m2(op("log", div(PP(e + 1), PP(e))),
                                                                 m2(K["BOLTZ_MASFAC"], idx("ttt", e, QI, QJ)))))
        self.arr("hhh", lay, m2(m2(cmax(idx("qvb", m72, QI, QJ), 0.0), sub(PP(m72), PP(op("+", m72, 1)))), K["H2OFAC"]),
                 desc="H2O column of the layer, molecules cm^-2; layer 73 = layer 72")
        # ozone: climatology of the latitude band / month mapped by pressure weighting, scaled to TO3
        o3flat = [x for row in self.aux["O3C"] for x in row]                       # [lat 46][k 51]
        pstd = [1000.0] + list(K["PSTD_2_52"]) + [0.0]                             # index 1 dummy (data), 2..52, 53 pad
        assert len(pstd) == 53
        pk = ifelse(eq(QN, 1), cmax(PP(1), 1000.0), idx(cst(pstd), QN))
        pc = cmin(PP(QL), pk)
        pb = cmax(PP(op("+", QL, 1)), idx(cst(pstd), op("+", QN, 1)))
        if self.clim_input:
            # The month's table at its own resolution, [record 1, latitude band 18, 51 levels], as a data input; each
            # column takes the band of its latitude (GEOS-Chem: band = max(1, min(18, (int(lat) + 99) / 10)), integer
            # arithmetic, int() truncating toward zero). The band is chosen by a 0/1 weight, not by a computed
            # subscript: the sum over the bands has one term that is not zero, so the profile is the table's, exactly.
            self.par("F_O3SRC", ["fjone", "fjband", "fjk"], units="1", default=0.0,
                     desc="Fast-J ozone climatology profile (ppm) by latitude band (18) and level (51), for the month "
                          "of the run; coupled from FJClim.O3CLIM.")
            self.couple_in.append(("FJClim.O3CLIM", "F_O3SRC"))
            latv = idx("lat_in", QJ)
            trunc = ifelse(ge(latv, 0.0), op("floor", latv), neg(op("floor", neg(latv))))
            band = cmax(1.0, cmin(float(N_O3_BAND), op("floor", div(op("+", trunc, 99.0), 10.0))))
            self.arr("o3band", [(QD, "fjband"), (QJ, "lat")], flag(eq(QD, band)),
                     desc="1 for the ozone climatology's latitude band of the row, 0 for the others")
            self.arr("o3c", [(QN, "fjk"), (QJ, "lat")], m2(idx("o3band", QD, QJ), idx("F_O3SRC", 1, QD, QN)),
                     extra={"ranges": {QD: frm("fjband")}, "reduce": "+"},
                     desc="ozone climatology profile (ppm) of the row's latitude band, 51 levels")
            o3k = idx("o3c", QN, QJ)
        else:
            o3k = idx(cst(o3flat), op("+", m2(sub(op("+", "LAT0", QJ), 1), 51), QN))
        self.arr("f0", lay, ifelse(gt(pc, pb), m2(o3k, div(sub(pc, pb), sub(PP(QL), PP(op("+", QL, 1))))), 0.0),
                 extra={"ranges": {QN: frm("fjk")}, "reduce": "+"},
                 desc="climatological ozone mixing ratio of the layer (ppm), overlap-weighted over the 51 climatology layers")
        self.arr("ooo0", lay, m2(m2(idx("f0", QL, QI, QJ), 1.0e-6), idx("ddd", QL, QI, QJ)))
        self.arr("profcol", Xc, div(idx("ooo0", QL, QI, QJ), K["DU"]), extra={"ranges": {QL: frm("fjl")}, "reduce": "+"},
                 desc="total of the mapped climatology, Dobson units")
        self.arr("to3", Xc, self.native("F_TO3", "wA1"), desc="GEOS-FP total ozone blended, Dobson units")
        ooo_e = ifelse(gt(C("to3"), 0.0), m2(idx("ooo0", QL, QI, QJ), div(C("to3"), C("profcol"))), idx("ooo0", QL, QI, QJ))
        self.arr("ooo", lay, ooo_e, desc="O3 column of the layer, molecules cm^-2")
        # surface albedo of the cell (all bands and angles)
        albflat = [x for row in self.aux["ALB"] for x in row]                      # [lat 46][lon 72]
        if self.clim_input:
            # The month's map at its own resolution (2 x 2.5, global), [record 1, 91, 144], as a data input, averaged
            # here over each column's cell: weight = overlap in longitude x overlap in sin(latitude) with the source
            # cells, the conservative average GEOS-Chem's emission component makes of the same file. So the component
            # serves any horizontal grid; the cell is centre +- half the grid spacing, latitudes clipped at the poles.
            self.par("F_ALBSRC", ["fjone", "fjalat", "fjalon"], units="1", default=0.0,
                     desc="UV surface albedo (fraction) on its source grid (2 x 2.5, 91 x 144), for the month of the "
                          "run; coupled from FJClim.UVALB.")
            self.couple_in.append(("FJClim.UVALB", "F_ALBSRC"))
            self.par("dlat_in", units="deg", default=4.0, desc="Latitude spacing of the model grid, coupled from Transport3D.dlat_deg.")
            self.par("dlon_in", units="deg", default=5.0, desc="Longitude spacing of the model grid, coupled from Transport3D.dlon_deg.")
            self.couple_in.append(("Transport3D.dlat_deg", "dlat_in"))
            self.couple_in.append(("Transport3D.dlon_deg", "dlon_in"))
            latc = idx("lat_in", QJ)
            la = cmax(sub(latc, m2(0.5, "dlat_in")), -90.0)
            lb = cmin(op("+", latc, m2(0.5, "dlat_in")), 90.0)
            lo = cmax(idx(cst(ALB_LAT_EDGES), QY), la)
            hi = cmin(idx(cst(ALB_LAT_EDGES), op("+", QY, 1)), lb)
            self.arr("alb_wlat", [(QY, "fjalat"), (QJ, "lat")],
                     ifelse(gt(hi, lo), sub(op("sin", m2(hi, K["PI_180"])), op("sin", m2(lo, K["PI_180"]))), 0.0),
                     desc="weight of a source row in a model row: overlap in sin(latitude)")
            lonc = idx("lon_in", QI)
            a0 = sub(lonc, m2(0.5, "dlon_in"))
            b0 = op("+", lonc, m2(0.5, "dlon_in"))

            def lon_overlap(shift):      # the source column moved by a whole turn: a model cell may lie across the date line
                return cmax(sub(cmin(op("+", idx(cst(ALB_LON_EDGES), op("+", QX, 1)), shift), b0),
                                cmax(op("+", idx(cst(ALB_LON_EDGES), QX), shift), a0)), 0.0)
            self.arr("alb_wlon", [(QX, "fjalon"), (QI, "lon")], lsum([lon_overlap(-360.0), lon_overlap(0.0), lon_overlap(360.0)]),
                     units="deg", desc="weight of a source column in a model column: overlap in longitude (degrees)")
            self.arr("alb_slat", [(QJ, "lat")], idx("alb_wlat", QY, QJ), extra={"ranges": {QY: frm("fjalat")}, "reduce": "+"})
            self.arr("alb_slon", [(QI, "lon")], idx("alb_wlon", QX, QI), units="deg",
                     extra={"ranges": {QX: frm("fjalon")}, "reduce": "+"})
            self.arr("alb_x", [(QY, "fjalat"), (QI, "lon")], m2(idx("alb_wlon", QX, QI), idx("F_ALBSRC", 1, QY, QX)), units="deg",
                     extra={"ranges": {QX: frm("fjalon")}, "reduce": "+"},
                     desc="source albedo summed along longitude with the model column's weights")
            self.arr("alb_xy", Xc, m2(idx("alb_wlat", QY, QJ), idx("alb_x", QY, QI)), units="deg",
                     extra={"ranges": {QY: frm("fjalat")}, "reduce": "+"})
            alb_e = div(C("alb_xy"), m2(idx("alb_slat", QJ), idx("alb_slon", QI)))
        else:
            alb_e = idx(cst(albflat), op("+", m2(sub(op("+", "LAT0", QJ), 1), NGLON), op("+", "LON0", QI)))
        self.arr("alb", Xc, alb_e, desc="UV albedo climatology of the month, averaged over the model cell")
        if self.clouds:
            self.cloud_fields(lay, m72)

    def cloud_fields(self, lay, m72):
        C = self.C
        PP = lambda e: idx("ppp", e, QI, QJ)
        L = lambda n: idx(n, QL, QI, QJ)
        self.arr("cldb", lay, self.native("F_CLOUD", "wA3", m72))
        self.arr("cldf", lay, ifelse(gt(L("cldb"), 0.005), L("cldb"), 0.0), desc="cloud fraction, 0 unless > 0.005 (GEOS-Chem)")
        self.arr("tauw", lay, self.native("F_TAUCLW", "wA3", m72))
        self.arr("taui", lay, self.native("F_TAUCLI", "wA3", m72))
        self.arr("lwc", lay, self.native("F_QL", "wA3", m72), units="kg/kg")
        self.arr("iwc", lay, self.native("F_QI", "wA3", m72), units="kg/kg")
        dp = sub(PP(QL), PP(op("+", QL, 1)))
        self.arr("lwp0", lay, ifelse(gt(L("tauw"), 0.0), m2(m2(m2(1000.0, L("lwc")), dp), K["G0_100"]), 0.0),
                 desc="in-cloud liquid water path, g m^-2")
        self.arr("rel", lay, ifelse(gt(L("tauw"), 0.0), div(m2(m2(L("lwp0"), 0.75), 2.06), m2(L("tauw"), 1.0)), 0.0),
                 desc="liquid effective radius, micron")
        self.arr("iwp0", lay, ifelse(gt(L("taui"), 0.0), m2(m2(m2(1000.0, L("iwc")), dp), K["G0_100"]), 0.0))
        self.arr("rei", lay, ifelse(gt(L("taui"), 0.0), div(m2(m2(L("iwp0"), 0.75), 2.06), m2(L("taui"), 0.917)), 0.0))
        # CLOUD_JX, cloud flag 3: water paths x cloud fraction^1.5 in layers 1..34
        cfr = m2(L("cldf"), op("sqrt", cmax(L("cldf"), 0.0)))
        inc = le(QL, NCLD)
        self.arr("lwpx", lay, ifelse(inc, m2(L("lwp0"), cfr), 0.0))
        self.arr("iwpx", lay, ifelse(inc, m2(L("iwp0"), cfr), 0.0))
        self.arr("rlx", lay, ifelse(inc, L("rel"), 0.0))
        self.arr("rix", lay, ifelse(inc, L("rei"), 0.0))
        self.arr("liq", lay, flag(land(gt(L("lwpx"), 1.0e-5), gt(L("rlx"), 0.1))), desc="liquid cloud present (PHOTO_JX 303)")
        self.arr("ice", lay, flag(land(gt(L("iwpx"), 1.0e-5), gt(L("rix"), 0.1))), desc="ice cloud present (PHOTO_JX 331)")
        self.arr("warm", lay, flag(op(">=", L("ttt"), 233.15)), desc="ice type: 1 = irregular (T >= 233.15 K), 0 = hexagonal (OPTICI)")

    # ================================================================== 3. layer optics (PHOTO_JX, OPTICL, OPTICI, X_interp)
    def cloud_table_value(self, kind, ctype, reff, w, m=None):
        """CLOUD_OPTICS: table value of `kind` (qcc, scc, pcc) for cloud type ctype (1-based) at radius reff, band w
        (loop symbol), Legendre term m (loop symbol, pcc only): interval i = the largest nr in 2..5 with reff > rcc[nr]
        (else 1), fnr = min(1, max(0, (reff - r_i)/(r_{i+1} - r_i))), value = q_i + fnr (q_{i+1} - q_i)."""
        R = [None] + [K["rcc"][nr][ctype - 1] for nr in range(6)]           # R[1..6]

        def tab(i):
            if kind == "pcc":       # K["pcc"][leg][band][radius][type] -> flat over (band, leg)
                flat = [K["pcc"][mm][ww][i - 1][ctype - 1] for ww in self.bsel for mm in range(NLEG)]
                return idx(cst(flat), op("+", m2(sub(w, 1), NLEG), m))
            return idx(cst([K[kind][ww][i - 1][ctype - 1] for ww in self.bsel]), w)

        def val(i):
            fnr = cmin(1.0, cmax(0.0, div(sub(reff, R[i]), sub(R[i + 1], R[i]))))
            return op("+", tab(i), m2(fnr, sub(tab(i + 1), tab(i))))
        e = val(1)
        for i in range(2, 6):
            e = ifelse(gt(reff, R[i]), val(i), e)       # the last nr with reff > rcc[nr] wins
        return e

    def optics(self):
        C = self.C
        L = lambda n: idx(n, QL, QI, QJ)
        LB = lambda n: idx(n, QL, QW, QI, QJ)
        lb = [(QL, "fjl"), (QW, "fjb")] + self.Xc
        lmb = [(QL, "fjl"), (QM, "fjleg"), (QW, "fjb")] + self.Xc
        self.arr("odray", lb, m2(L("ddd"), idx(cst([K["qrayl"][ww] for ww in self.bsel]), QW)), desc="Rayleigh optical depth")
        if self.clouds:
            dl = K["dcc"][0]
            self.arr("qxl", lb, self.cloud_table_value("qcc", 1, L("rlx"), QW))
            self.arr("ssl", lb, self.cloud_table_value("scc", 1, L("rlx"), QW))
            self.arr("pgl", lmb, self.cloud_table_value("pcc", 1, L("rlx"), QW, QM))
            self.arr("odl", lb, ifelse(on("liq", QL, QI, QJ), div(m2(m2(L("lwpx"), 0.75), LB("qxl")), m2(L("rlx"), dl)), 0.0),
                     desc="liquid cloud optical depth")
            warm = on("warm", QL, QI, QJ)
            self.arr("qxi", lb, ifelse(warm, self.cloud_table_value("qcc", 2, L("rix"), QW), self.cloud_table_value("qcc", 3, L("rix"), QW)))
            self.arr("ssi", lb, ifelse(warm, self.cloud_table_value("scc", 2, L("rix"), QW), self.cloud_table_value("scc", 3, L("rix"), QW)))
            self.arr("pgi", lmb, ifelse(warm, self.cloud_table_value("pcc", 2, L("rix"), QW, QM),
                                        self.cloud_table_value("pcc", 3, L("rix"), QW, QM)))
            ddi = ifelse(warm, K["dcc"][1], K["dcc"][2])
            self.arr("odi", lb, ifelse(on("ice", QL, QI, QJ), div(m2(m2(L("iwpx"), 0.75), LB("qxi")), m2(L("rix"), ddi)), 0.0),
                     desc="ice cloud optical depth")

        def xint(tq, qcol):       # X_interp with 3 temperatures (LQQ = 3 for O2 and O3 in FJX_spec.dat v2025-01)
            t1, t2, t3 = tq
            x = [None] + [idx(cst([K[qcol][ww][c] for ww in self.bsel]), QW) for c in range(3)]
            T = L("ttt")
            lo = op("+", x[1], m2(cmax(0.0, cmin(1.0, div(sub(T, t1), sub(t2, t1)))), sub(x[2], x[1])))
            hi = op("+", x[2], m2(cmax(0.0, cmin(1.0, div(sub(T, t2), sub(t3, t2)))), sub(x[3], x[2])))
            return ifelse(le(T, t2), lo, hi)
        assert int(K["lqq_o2"]) == 3 and int(K["lqq_o3"]) == 3
        self.arr("xqo2", lb, xint(K["tqq_o2"], "qo2"))
        self.arr("xqo3", lb, xint(K["tqq_o3"], "qo3"))
        odabs = op("+", m2(LB("xqo3"), L("ooo")), m2(m2(LB("xqo2"), L("ddd")), K["O2_VMR"]))
        h2o = m2(idx(cst([K["qh2o"][ww] for ww in self.bsel]), QW), L("hhh"))
        acc = LB("odray")
        if self.clouds:
            acc = op("+", op("+", acc, LB("odl")), LB("odi"))
        self.arr("dtaux", lb, op("+", op("+", acc, h2o), odabs), desc="optical depth of the layer")
        base = m2(idx(cst([1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]), QM), LB("odray"))
        num = base
        if self.clouds:
            num = op("+", num, ifelse(on("liq", QL, QI, QJ), m2(m2(idx("pgl", QL, QM, QW, QI, QJ), LB("ssl")), LB("odl")), 0.0))
            num = op("+", num, ifelse(on("ice", QL, QI, QJ), m2(m2(idx("pgi", QL, QM, QW, QI, QJ), LB("ssi")), LB("odi")), 0.0))
        self.arr("pomx", lmb, div(num, LB("dtaux")), desc="single-scattering albedo x phase-function moments of the layer")

    # ================================================================== 4. SPHERE1N (air-mass factors, incl. twilight)
    def AMF(self, j, at):
        """air-mass factor of layer j (a number) for the ray arriving at edge `at`, at (QI, QJ)"""
        return idx("AMF", j, at, QI, QJ) if self.gloop else idx(f"AMF_{j}", at, QI, QJ)

    def sphere_loop(self):
        """test22, --geom loop: SPHERE1N with the operations of sphere() below, written along the layer index.
        Arrays [fjl, fje, lon, lat]: first index a layer (or, for the downward walk, the REVERSED layer position
        q = 74 - j, so that the walk from layer 73 down to 1 steps back along q), second the edge the ray arrives at.
        DSr and DAr (downward walk), US and UA (upward walk) are recurrences along their first index; TNr, DCr, Ddnr,
        UC, Uup, AMF are plain arrays. An index that is only read on the branch not taken is clamped into range."""
        C, Xc = self.C, self.Xc
        ev = [(QE, "fje")] + Xc
        lay = [(QL, "fjl")] + Xc
        le_ = [(QL, "fjl"), (QE, "fje")] + Xc
        RZ = lambda e: idx("rzs", e, QI, QJ)
        E = lambda n: idx(n, QE, QI, QJ)
        A2 = lambda n, a: idx(n, a, QE, QI, QJ)
        lp1 = op("+", QL, 1)
        self.arr("rzs", ev, ifelse(le(QE, L1U), op("+", K["RAD"], idx("zz", cmin(QE, L1U), QI, QJ)),
                                   op("+", op("+", K["RAD"], idx("zz", L1U, QI, QJ)), K["ZZHT"])),
                 desc="distance of the 74 edges from the Earth's centre (cm)")
        self.arr("divz", lay, div(1.0, sub(RZ(lp1), RZ(QL))))
        self.arr("ratz", lay, div(RZ(QL), RZ(lp1)))
        self.arr("a0", Xc, op("acos", C("cu0")))
        self.arr("sa0", Xc, op("sin", C("a0")))
        self.arr("cs0", Xc, op("cos", op("asin", clamp1(C("sa0")))), desc="cos(asin(sin(a0))): the starting cosine for u0 >= 0")
        up = op(">=", C("u0"), 0.0)
        self.arr("lit", ev, flag(land(lt(C("u0"), 0.0), op(">=", QE, 2), gt(m2(C("sa0"), E("rzs")), RZ(1)))),
                 desc="twilight: edge lit by the ray passing above the surface")
        # --- the downward walk, position q = QL (layer j = 74 - q, its upper edge j + 1 = 75 - q)
        jq = sub(NE, QL)
        jp1 = sub(NE + 1, QL)
        qm = cmax(1, sub(QL, 1))
        first = le(QL, 1)
        din = lambda head, prev: ifelse(eq(QE, jp1), head, ifelse(first, 0.0, prev))
        self.arr("DSr", le_, div(din(C("sa0"), A2("DSr", sub(QL, 1))), idx("ratz", jq, QI, QJ)),
                 desc="downward walk: sine at the lower edge of the layer at reversed position q")
        # (in a recurrence the branch not taken is not evaluated and a subscript must stay plain: q - 1; a plain array
        # evaluates both branches, so there the subscript is clamped into range: qm)
        cond_r = lt(m2(din(C("sa0"), A2("DSr", sub(QL, 1))), RZ(jp1)), RZ(jq))
        self.arr("DAr", le_, flag(land(gt(din(E("lit"), A2("DAr", sub(QL, 1))), 0.5), cond_r)),
                 desc="downward walk: the ray crosses the layer completely")
        dins = din(C("sa0"), A2("DSr", qm))
        cond = lt(m2(dins, RZ(jp1)), RZ(jq))
        self.arr("TNr", le_, flag(land(gt(din(E("lit"), A2("DAr", qm)), 0.5), lnot(cond))),
                 desc="downward walk: the ray turns inside the layer")
        self.arr("DCr", le_, neg(op("cos", op("asin", clamp1(A2("DSr", QL))))))
        dinc = din(C("u0"), A2("DCr", qm))
        cross = m2(sub(m2(RZ(jp1), A2("DCr", QL)), m2(RZ(jq), dinc)), idx("divz", jq, QI, QJ))
        turn = m2(m2(m2(-2.0, dinc), RZ(jp1)), idx("divz", jq, QI, QJ))
        self.arr("Ddnr", le_, ifelse(on("DAr", QL, QE, QI, QJ), cross, ifelse(on("TNr", QL, QE, QI, QJ), turn, 0.0)))
        # --- the upward walk, layer j = QL; layer j at reversed position 74 - j, layer j - 1 at 75 - j
        jm = cmax(1, sub(QL, 1))
        rq = sub(NE, QL)
        rqm = cmin(L1U, sub(NE + 1, QL))
        mk_start = lambda tn_at: ifelse(first, land(up, eq(QE, 1)), gt(ifelse(up, flag(eq(QE, QL)), A2("TNr", tn_at)), 0.5))
        start_r = mk_start(sub(NE + 1, QL))      # for the recurrences UA, US: plain subscript
        start = mk_start(rqm)                    # for the plain array Uup: clamped
        s0 = ifelse(first, C("sa0"), ifelse(up, C("sa0"), ifelse(eq(QE, QL), C("sa0"), A2("DSr", rq))))
        c0 = ifelse(first, C("cs0"), ifelse(up, C("cs0"), neg(ifelse(eq(QE, QL), C("u0"), A2("DCr", rq)))))
        self.arr("UA", le_, flag(ifelse(first, start_r, op("or", start_r, gt(A2("UA", sub(QL, 1)), 0.5)))))
        self.arr("US", le_, m2(ifelse(first, C("sa0"), ifelse(start_r, s0, A2("US", sub(QL, 1)))), idx("ratz", QL, QI, QJ)))
        self.arr("UC", le_, op("cos", op("asin", clamp1(A2("US", QL)))))
        inc = ifelse(first, C("cs0"), ifelse(start, c0, A2("UC", jm)))
        self.arr("Uup", le_, ifelse(on("UA", QL, QE, QI, QJ),
                                    m2(sub(m2(RZ(lp1), A2("UC", QL)), m2(RZ(QL), inc)), idx("divz", QL, QI, QJ)), 0.0))
        self.arr("AMF", le_, op("+", A2("Ddnr", rq), A2("Uup", QL)),
                 desc="air-mass factor of each layer for the ray arriving at each edge (AMF(j, l))")
        dg = op("+", *[ifelse(eq(QE, e), self.AMF(e, e), 0.0) for e in range(1, L1U + 1)])
        self.arr("dg", ev, ifelse(eq(QE, NE), 1.0, dg))
        self.arr("ll0", Xc, ifelse(le(idx("dg", QE, QI, QJ), 0.0), m2(1.0, QE), 0.0), extra={"ranges": {QE: frm("fje")}, "reduce": "max"},
                 desc="shadow height (0 = sun on the ground)")

    def sphere(self):
        if self.gloop:
            return self.sphere_loop()
        C, Xc = self.C, self.Xc
        ev = [(QE, "fje")] + Xc
        for e in range(1, L1U + 1):
            self.arr(f"rz_{e}", Xc, op("+", K["RAD"], C(f"zz_{e}")))
        self.arr(f"rz_{NE}", Xc, op("+", C(f"rz_{L1U}"), K["ZZHT"]))
        for j in range(1, L1U + 1):
            self.arr(f"divz_{j}", Xc, div(1.0, sub(C(f"rz_{j + 1}"), C(f"rz_{j}"))))
            self.arr(f"ratz_{j}", Xc, div(C(f"rz_{j}"), C(f"rz_{j + 1}")))
        self.arr("rzs", ev, op("+", *[ifelse(eq(QE, e), C(f"rz_{e}"), 0.0) for e in range(1, NE + 1)]))
        self.arr("a0", Xc, op("acos", C("cu0")))
        self.arr("sa0", Xc, op("sin", C("a0")))
        self.arr("cs0", Xc, op("cos", op("asin", clamp1(C("sa0")))), desc="cos(asin(sin(a0))): the starting cosine for u0 >= 0")
        up = op(">=", C("u0"), 0.0)
        E = lambda n: idx(n, QE, QI, QJ)
        self.arr("lit", ev, flag(land(lt(C("u0"), 0.0), op(">=", QE, 2), gt(m2(C("sa0"), E("rzs")), C("rz_1")))),
                 desc="twilight: edge lit by the ray passing above the surface")
        # --- the downward walk of a twilight ray (u0 < 0), layer j = 73 .. 1; vector over the start edge l (fje)
        def din_s(j):
            return ifelse(eq(QE, j + 1), C("sa0"), E(f"DS_{j + 1}") if j + 1 <= L1U else 0.0)

        def din_c(j):
            return ifelse(eq(QE, j + 1), C("u0"), E(f"DC_{j + 1}") if j + 1 <= L1U else 0.0)

        def din_a(j):
            return ifelse(eq(QE, j + 1), E("lit"), E(f"DA_{j + 1}") if j + 1 <= L1U else 0.0)
        for j in range(L1U, 0, -1):
            cond = lt(m2(din_s(j), C(f"rz_{j + 1}")), C(f"rz_{j}"))
            act = gt(din_a(j), 0.5)
            self.arr(f"DA_{j}", ev, flag(land(act, cond)))
            self.arr(f"TN_{j}", ev, flag(land(act, lnot(cond))))
            self.arr(f"DS_{j}", ev, div(din_s(j), C(f"ratz_{j}")))
            self.arr(f"DC_{j}", ev, neg(op("cos", op("asin", clamp1(E(f"DS_{j}"))))))
            cross = m2(sub(m2(C(f"rz_{j + 1}"), E(f"DC_{j}")), m2(C(f"rz_{j}"), din_c(j))), C(f"divz_{j}"))
            turn = m2(m2(m2(-2.0, din_c(j)), C(f"rz_{j + 1}")), C(f"divz_{j}"))
            self.arr(f"Ddn_{j}", ev, ifelse(on(f"DA_{j}", QE, QI, QJ), cross, ifelse(on(f"TN_{j}", QE, QI, QJ), turn, 0.0)))
        # --- the upward walk, layer j = 1 .. 73: from the edge itself (u0 >= 0) or from the turning point (twilight)
        for j in range(1, L1U + 1):
            if j == 1:
                start = land(up, eq(QE, 1))
                s0 = C("sa0")
                c0 = C("cs0")
                prev_a = None
            else:
                start = ifelse(up, flag(eq(QE, j)), E(f"TN_{j - 1}"))
                start = gt(start, 0.5)
                # sine / cosine at edge j where the twilight ray turned (in layer j-1): the down walk's input of layer j-1
                s0 = ifelse(up, C("sa0"), din_s(j - 1))
                c0 = ifelse(up, C("cs0"), neg(din_c(j - 1)))
                prev_a = E(f"UA_{j - 1}")
            ins = s0 if j == 1 else ifelse(start, s0, E(f"US_{j - 1}"))
            inc = c0 if j == 1 else ifelse(start, c0, E(f"UC_{j - 1}"))
            act = start if prev_a is None else op("or", start, gt(prev_a, 0.5))
            self.arr(f"UA_{j}", ev, flag(act))
            self.arr(f"US_{j}", ev, m2(ins, C(f"ratz_{j}")))
            self.arr(f"UC_{j}", ev, op("cos", op("asin", clamp1(E(f"US_{j}")))))
            self.arr(f"Uup_{j}", ev, ifelse(on(f"UA_{j}", QE, QI, QJ),
                                            m2(sub(m2(C(f"rz_{j + 1}"), E(f"UC_{j}")), m2(C(f"rz_{j}"), inc)), C(f"divz_{j}")), 0.0))
            self.arr(f"AMF_{j}", ev, op("+", E(f"Ddn_{j}"), E(f"Uup_{j}")),
                     desc=f"air-mass factor of layer {j} for the ray arriving at each edge (AMF({j}, l))")
        # shadow height LL0: the highest edge with AMF(l, l) <= 0 (edge 74: AMF = 1)
        dg = op("+", *[ifelse(eq(QE, e), idx(f"AMF_{e}", e, QI, QJ), 0.0) for e in range(1, L1U + 1)])
        self.arr("dg", ev, ifelse(eq(QE, NE), 1.0, dg))
        self.arr("ll0", Xc, ifelse(le(idx("dg", QE, QI, QJ), 0.0), m2(1.0, QE), 0.0), extra={"ranges": {QE: frm("fje")}, "reduce": "max"},
                 desc="shadow height (0 = sun on the ground)")

    # ================================================================== 5. OPMIE: beam, grid, solve, layer means
    def beam(self):
        C = self.C
        eb = [(QE, "fje"), (QW, "fjb")] + self.Xc
        terms = [m2(idx("dtaux", ii, QW, QI, QJ), self.AMF(ii, QE)) for ii in range(1, L1U + 1)]
        self.arr("xltau", eb, lsum(terms), desc="slant optical depth of the direct beam to each edge")
        xl = idx("xltau", QE, QW, QI, QJ)
        self.arr("ftau", eb, ifelse(gt(m2(1.0, QE), C("ll0")), ifelse(lt(xl, K["XLTAU_CUT"]), op("exp", neg(xl)), 0.0), 0.0),
                 desc="direct solar beam at each edge (0 in the shadow and beyond slant optical depth 82)")
        self.arr("fsbot", self.X, ifelse(lt(C("ll0"), 0.5), div(idx("ftau", 1, QW, QI, QJ), self.AMF(1, 1)), 0.0),
                 desc="direct solar flux onto the surface (FSBOT)")
        # column optical depth above each edge (a chain from the top: one array per edge)
        if self.gloop:
            # test22, --geom loop: the chain as ONE array along the reversed edge position q = 74 - e, a recurrence
            self.arr("ttr", [(QL, "fjl")] + self.X,
                     ifelse(le(QL, 1), idx("dtaux", L1U, QW, QI, QJ),
                            op("+", idx("ttr", sub(QL, 1), QW, QI, QJ), idx("dtaux", sub(NE, QL), QW, QI, QJ))),
                     desc="column optical depth above edge 74 - q (a chain from the top)")
        else:
            self.arr(f"ttau_{L1U}", self.X, idx("dtaux", L1U, QW, QI, QJ))
            for e in range(L1U - 1, 0, -1):
                self.arr(f"ttau_{e}", self.X, op("+", self.CB(f"ttau_{e + 1}"), idx("dtaux", e, QW, QI, QJ)))
        # phase function at the edges: optical-depth weighted mean of the two layers
        emb = [(QE, "fje"), (QM, "fjleg"), (QW, "fjb")] + self.Xc
        lo = cmax(1, sub(QE, 1))
        hi = cmin(L1U, QE)
        P = lambda l: idx("pomx", l, QM, QW, QI, QJ)
        D = lambda l: idx("dtaux", l, QW, QI, QJ)
        mean = div(op("+", m2(P(hi), D(hi)), m2(P(lo), D(lo))), op("+", D(hi), D(lo)))
        self.arr("pom1", emb, ifelse(eq(QE, 1), P(1), ifelse(eq(QE, NE), P(L1U), mean)))

    def tt(self, e):
        return 0.0 if e == NE else self.CB(f"ttau_{e}")

    def log_spacing(self):
        """test10's spacing L (T8Common.jl, :log branch): inserted points at equal steps in log(delta0 + cloud optical
        depth of band 18 from the cloud top). x = od600(l) / (delta0 + cloud depth above l); with n = count + 1 and
        m = n - ll the fraction from the top is ((1+x)^(m/n) - 1) / x.  Written with r = (1+x)^(1/n) as
        (1 + r + ... + r^(m-1)) / (1 + r + ... + r^(n-1)): the same number, no cancellation at small x (the format has
        no expm1 / log1p), and m/n at x = 0 without a branch.  Adds 4 arrays + one per power, all [fjl, lon, lat]."""
        lay = [(QL, "fjl")] + self.Xc
        self.arr("od600", lay, op("+", idx("odl", QL, self.bpos[18], QI, QJ), idx("odi", QL, self.bpos[18], QI, QJ)), desc="cloud optical depth of band 18")
        self.arr("cabv", lay, idx("od600", QN, QI, QJ), extra={"ranges": {QN: frm("fjl")}, "reduce": "+", "filter": gt(QN, QL)},
                 desc="cloud optical depth of band 18 above the layer")
        delta0 = 0.005 / (1.05 - 1)
        nn = idx(cst([float(j + 1) for j in self.jx]), QL)
        self.arr("xlg", lay, div(idx("od600", QL, QI, QJ), op("+", delta0, idx("cabv", QL, QI, QJ))))
        self.arr("rlg", lay, op("exp", div(op("log", op("+", 1.0, idx("xlg", QL, QI, QJ))), nn)))
        self.arr("gs_1", lay, 1.0)
        for m in range(2, max(self.jx) + 2):
            self.arr(f"gs_{m}", lay, op("+", 1.0, m2(idx("rlg", QL, QI, QJ), idx(f"gs_{m - 1}", QL, QI, QJ))))

    def sub_fraction(self, l, n, ll):
        """fraction of the layer's optical depth (from the top) of inserted point ll = 1..n of layer l"""
        if self.a.spacing == "cloudj":
            return K["sumt"][n - 1][ll - 1]
        m = n + 1 - ll
        if not self.clouds:
            return float(m) / float(n + 1)
        return div(idx(f"gs_{m}", l, QI, QJ), idx(f"gs_{n + 1}", l, QI, QJ))

    def grid(self):
        """the scattering grid, one array per point L = 1 (top) .. ND (surface): zt_gL, fz_gL [fjb, lon, lat], pm_gL [fjleg, fjb, lon, lat]"""
        ND = self.ND
        X = self.X
        XM = [(QM, "fjleg")] + X
        if self.a.spacing == "log" and self.clouds and max(self.jx) > 0:
            self.log_spacing()
        if self.sweep:
            return self.grid_sweep()
        kind = {}
        for e in range(1, NE + 1):
            L = self.lz_edge[e]
            kind[L] = ("edge", e)
            if e <= L1U and self.jx[e - 1] > 0:
                n = self.jx[e - 1]
                for ll in range(1, n + 1):
                    kind[L - 2 * ll] = ("sub", e, n, ll)
        for L in range(2, ND, 2):
            kind[L] = ("even",)
        assert sorted(kind) == list(range(1, ND + 1)), "grid map incomplete"
        FT = lambda e: idx("ftau", e, QW, QI, QJ)
        P1 = lambda e: idx("pom1", e, QM, QW, QI, QJ)
        for L in range(1, ND + 1):          # odd points first (edges, sub-layer points), then the even mid-points
            k = kind[L]
            if k[0] == "edge":
                e = k[1]
                self.arr(f"zt_g{L}", X, self.tt(e) if e < NE else 0.0)
                self.arr(f"fz_g{L}", X, FT(e))
                self.arr(f"pm_g{L}", XM, P1(e))
            elif k[0] == "sub":
                _, l, n, ll = k
                S = self.sub_fraction(l, n, ll)
                top = self.tt(l + 1)
                self.arr(f"zt_g{L}", X, op("+", top, m2(S, sub(self.tt(l), top))))
                amfl = idx(f"AMF_{l}", l, QI, QJ)
                zl = self.CB(f"zt_g{L}")
                beam = ifelse(gt(self.AMF(1, 1), 0.0),
                              m2(FT(l + 1), op("exp", m2(neg(amfl), sub(zl, top)))),
                              m2(FT(l), op("exp", m2(neg(amfl), sub(self.tt(l), zl)))))
                if self.a.beam == "interp":
                    # test10's BEAM: straight line in log between the two edges where both are lit.  The clamp at 1e-300
                    # only keeps the unselected branch finite (a lit beam is at least exp(-82) = 2.4e-36).
                    ratio = div(cmax(FT(l), 1.0e-300), cmax(FT(l + 1), 1.0e-300))
                    beam = ifelse(land(gt(FT(l + 1), 0.0), gt(FT(l), 0.0)),
                                  m2(FT(l + 1), op("exp", m2(S, op("log", ratio)))), beam)
                self.arr(f"fz_g{L}", X, beam)
                self.arr(f"pm_g{L}", XM, op("+", P1(l + 1), m2(S, sub(P1(l), P1(l + 1)))))
        for L in range(2, ND, 2):
            self.arr(f"zt_g{L}", X, m2(0.5, op("+", self.CB(f"zt_g{L - 1}"), self.CB(f"zt_g{L + 1}"))))
            self.arr(f"fz_g{L}", X, op("sqrt", cmax(0.0, m2(self.CB(f"fz_g{L - 1}"), self.CB(f"fz_g{L + 1}")))))
            self.arr(f"pm_g{L}", XM, m2(0.5, op("+", idx(f"pm_g{L - 1}", QM, *self.xs), idx(f"pm_g{L + 1}", QM, *self.xs))))

    def grid_sweep(self):
        """test19, --spelling sweep: the scattering grid as arrays along the grid. The odd points o = 1..NO (grid point
        L = 2 o - 1: the edges and the inserted points) are described by constant tables over the index set fjo; the
        arrays zto, fzo, pmo hold them, each cell the SAME expression the unrolled spelling writes for that point
        (selected by the table `issub`); zt, fz, pm [fjg, ...] then hold all ND points (an even point is the mean /
        geometric mean of its two odd neighbours, as in the unrolled spelling)."""
        ND, NO = self.ND, self.NO
        X = self.X
        log_cld = self.a.spacing == "log" and self.clouds and max(self.jx) > 0
        kind = {}
        for e in range(1, NE + 1):
            L = self.lz_edge[e]
            kind[L] = ("edge", e)
            if e <= L1U and self.jx[e - 1] > 0:
                n = self.jx[e - 1]
                for ll in range(1, n + 1):
                    kind[L - 2 * ll] = ("sub", e, n, ll)
        assert sorted(kind) == list(range(1, ND + 1, 2)), "odd grid map incomplete"
        issub, eof, lof, sc, mof, n1of = [], [], [], [], [], []
        for o in range(1, NO + 1):
            k = kind[2 * o - 1]
            if k[0] == "edge":
                e = k[1]
                issub.append(0.0); eof.append(float(e)); lof.append(float(min(e, L1U)))   # lof: any valid layer (branch not selected)
                sc.append(0.0); mof.append(1.0); n1of.append(1.0)
            else:
                _, l, n, ll = k
                issub.append(1.0); eof.append(float(l)); lof.append(float(l))
                mof.append(float(n + 1 - ll)); n1of.append(float(n + 1))
                sc.append(K["sumt"][n - 1][ll - 1] if self.a.spacing == "cloudj" else float(n + 1 - ll) / float(n + 1))
        self.sweep_tables = dict(issub=issub, eof=eof, lof=lof, sc=sc, mof=mof, n1of=n1of)
        # the per-edge chain ttau_e and the diagonal AMF_l[l] as arrays over the edge / layer index (adding exact zeros)
        if self.gloop:
            self.arr("tte", [(QE, "fje")] + X, ifelse(le(QE, L1U), idx("ttr", cmax(1, sub(NE, QE)), QW, QI, QJ), 0.0),
                     desc="column optical depth above each edge (0 at the top edge)")
        else:
            self.arr("tte", [(QE, "fje")] + X, lsum([ifelse(eq(QE, e), self.CB(f"ttau_{e}"), 0.0) for e in range(1, L1U + 1)]),
                     desc="column optical depth above each edge (0 at the top edge)")
        self.arr("amfd", [(QL, "fjl")] + self.Xc, lsum([ifelse(eq(QL, l), self.AMF(l, l), 0.0) for l in range(1, L1U + 1)]),
                 desc="air-mass factor of each layer at its own lower edge")
        odd = [(QO, "fjo")]
        SUB = gt(idx(cst(issub), QO), 0.5)
        eo = idx(cst(eof), QO)
        lo = idx(cst(lof), QO)
        lp1 = op("+", lo, 1)
        if log_cld:
            nm = max(self.jx) + 1
            self.arr("gsa", [(QS, "fjm"), (QL, "fjl")] + self.Xc,
                     lsum([ifelse(eq(QS, m), idx(f"gs_{m}", QL, QI, QJ), 0.0) for m in range(1, nm + 1)]),
                     desc="the partial sums gs_m of the log spacing, as one array over m")
            self.arr("So", odd + self.Xc, div(idx("gsa", idx(cst(mof), QO), lo, QI, QJ), idx("gsa", idx(cst(n1of), QO), lo, QI, QJ)),
                     desc="fraction of its layer's optical depth (from the top) of each inserted point")
            S = idx("So", QO, QI, QJ)
        else:
            S = idx(cst(sc), QO)
        TT = lambda e: idx("tte", e, QW, QI, QJ)
        FT = lambda e: idx("ftau", e, QW, QI, QJ)
        P1 = lambda e: idx("pom1", e, QM, QW, QI, QJ)
        top = TT(lp1)
        self.arr("zto", odd + X, ifelse(SUB, op("+", top, m2(S, sub(TT(lo), top))), TT(eo)),
                 desc="optical depth from the top at the odd grid points")
        amfl = idx("amfd", lo, QI, QJ)
        zl = idx("zto", QO, QW, QI, QJ)
        beam = ifelse(gt(self.AMF(1, 1), 0.0),
                      m2(FT(lp1), op("exp", m2(neg(amfl), sub(zl, top)))),
                      m2(FT(lo), op("exp", m2(neg(amfl), sub(TT(lo), zl)))))
        if self.a.beam == "interp":
            ratio = div(cmax(FT(lo), 1.0e-300), cmax(FT(lp1), 1.0e-300))
            beam = ifelse(land(gt(FT(lp1), 0.0), gt(FT(lo), 0.0)),
                          m2(FT(lp1), op("exp", m2(S, op("log", ratio)))), beam)
        self.arr("fzo", odd + X, ifelse(SUB, beam, FT(eo)), desc="direct beam at the odd grid points")
        self.arr("pmo", odd + [(QM, "fjleg")] + X, ifelse(SUB, op("+", P1(lp1), m2(S, sub(P1(lo), P1(lp1)))), P1(eo)),
                 desc="phase-function moments at the odd grid points")
        # all ND points: odd L = 2 o - 1 reads o = floor(L/2) + 1; even L the two odd neighbours o = L/2 and L/2 + 1
        grd = [(QG, "fjg")]
        half = op("floor", div(QG, 2))
        isodd = gt(sub(QG, m2(2, half)), 0.5)
        oa = cmax(1, half)
        ob = op("+", half, 1)
        ZO = lambda o: idx("zto", o, QW, QI, QJ)
        FO = lambda o: idx("fzo", o, QW, QI, QJ)
        PO = lambda o: idx("pmo", o, QM, QW, QI, QJ)
        self.arr("zt", grd + X, ifelse(isodd, ZO(ob), m2(0.5, op("+", ZO(oa), ZO(ob)))),
                 desc="optical depth from the top at every grid point (1 = top)")
        self.arr("fz", grd + X, ifelse(isodd, FO(ob), op("sqrt", cmax(0.0, m2(FO(oa), FO(ob))))),
                 desc="direct beam at every grid point")
        self.arr("pm", grd + [(QM, "fjleg")] + X, ifelse(isodd, PO(ob), m2(0.5, op("+", PO(oa), PO(ob)))),
                 desc="phase-function moments at every grid point")

    # ---- test7's helpers of the sweep spelling (a family along the grid is ONE array [fjg, fjb, lon, lat])
    def fam(self, name, fn):
        if self.sweep:
            e = fn(QG)
            # test22, --darkskip 1: a column in the dark (sun more than 98 degrees from the zenith) has all 18 outputs
            # zero by Cloud-J's own rule (the `dark` flag in the outputs), yet its block solve is computed like any
            # other. With --darkskip every member of the solve's recurrence groups is `ifelse(dark, 0, <as before>)`:
            # the compiler tests such a guard once per column and skips the solve there. A lit column computes the
            # same expressions as before.
            if getattr(self.a, "darkskip", 0) and name.startswith(("bm_", "lu", "dd_", "hm_", "rr_", "xr_")):
                e = ifelse(gt(self.C("dark"), 0.5), 0.0, e)
            self.arr(name, [(QG, "fjg")] + self.X, e)
            return name
        for L in range(1, self.ND + 1):
            self.arr(f"{name}_g{L}", self.X, fn(L))
        return name

    def first(self, L, a, b):
        return ifelse(le(L, 1), a(), b())

    def last(self, L, a, b):
        return ifelse(ge(L, self.ND), a(), b())

    # ---- accessors of the solve (test7's generator, inputs read per grid level)
    def R(self, n):
        return idx(n, *self.xs)

    def fr(self, name, L):
        if self.sweep:
            assert not isinstance(L, int) or 1 <= L <= self.ND, (name, L)
            return idx(name, L, *self.xs)
        assert isinstance(L, int) and 1 <= L <= self.ND, (name, L)
        return idx(f"{name}_g{L}", *self.xs)

    def ztau(self, L):
        return self.fr("zt", L)

    def fz(self, L):
        return self.fr("fz", L)

    def pom(self, L, m):
        if self.sweep:
            return idx("pm", L, m, *self.xs)
        return idx(f"pm_g{L}", m, *self.xs)

    def pm0(self, m):
        if self.sweep:
            return idx("pm0", m, *self.xcs)
        return idx(f"pm0_m{m}", *self.xcs)

    def sum0(self, parity, i, L):
        ms = (1, 3, 5, 7) if parity == "odd" else (2, 4, 6, 8)
        return lsum([m2(m2(self.pom(L, m), PM[i][m]), self.pm0(m)) for m in ms])

    def sumij(self, parity, i, j, L):
        big, small = max(i, j), min(i, j)
        ms = (1, 3, 5, 7) if parity == "odd" else (2, 4, 6, 8)
        return lsum([m2(m2(self.pom(L, m), PM[big][m]), PM[small][m]) for m in ms])

    def solve(self):
        ND = self.ND
        R = self.R
        x = neg(self.C("u0"))
        if self.sweep:
            # LEGND0 at -u0 as a recurrence along the Legendre index (test7's sweep spelling), times 1/4 (MIESCT)
            self.arr("pl0", [(QM, "fjleg")] + self.Xc, ifelse(
                le(QM, 1), 1.0, ifelse(
                    le(QM, 2), x,
                    sub(m2(m2(idx("pl0", sub(QM, 1), *self.xcs), x), idx(cst(LC1), QM)),
                        m2(idx("pl0", sub(QM, 2), *self.xcs), idx(cst(LC2), QM))))),
                desc="Legendre polynomials at -u0")
            self.arr("pm0", [(QM, "fjleg")] + self.Xc, m2(0.25, idx("pl0", QM, *self.xcs)))
        for m in range(1, NLEG + 1):
            if self.sweep:
                break
            if m == 1:
                e = 1.0
            elif m == 2:
                e = x
            else:
                e = sub(m2(m2(idx(f"pl0_m{m-1}", *self.xcs), x), LC1[m - 1]), m2(idx(f"pl0_m{m-2}", *self.xcs), LC2[m - 1]))
            self.arr(f"pl0_m{m}", self.Xc, e)
            self.arr(f"pm0_m{m}", self.Xc, m2(0.25, idx(f"pl0_m{m}", *self.xcs)))
        rfl = self.C("alb")
        zflux = self.CB("fsbot")

        def define(name, expr):
            return self.arr(name, self.X, expr)

        def boundary(tag, L1, L2):
            for i in G:
                define(f"h0{tag}_{i}", m2(0.5, op("+", m2(self.sum0("odd", i, L1), self.fz(L1)), m2(self.sum0("odd", i, L2), self.fz(L2)))))
                define(f"a0{tag}_{i}", m2(0.5, op("+", m2(self.sum0("even", i, L1), self.fz(L1)), m2(self.sum0("even", i, L2), self.fz(L2)))))
            for r in G:
                for c in G:
                    def diag(e):
                        return op("+", e, 1.0) if r == c else e
                    define(f"s{tag}_{r}{c}", diag(m2(neg(self.sumij("odd", r, c, L2)), WT[c])))
                    define(f"t{tag}_{r}{c}", diag(m2(neg(self.sumij("even", r, c, L1)), WT[c])))
                    define(f"v{tag}_{r}{c}", diag(m2(neg(self.sumij("even", r, c, L2)), WT[c])))
                    define(f"b0{tag}_{r}{c}", diag(m2(m2(-0.5, op("+", self.sumij("odd", r, c, L1), self.sumij("odd", r, c, L2))), WT[c])))
            for i in G:
                define(f"c0{tag}_{i}", lsum([div(m2(R(f"s{tag}_{i}{k}"), R(f"a0{tag}_{k}")), EMU[k]) for k in G]))
            for j in G:
                for i in G:
                    define(f"w{tag}_{j}{i}", lsum([div(m2(R(f"s{tag}_{j}{k}"), R(f"t{tag}_{k}{i}")), EMU[k]) for k in G]))
                    define(f"u{tag}_{j}{i}", lsum([div(m2(R(f"s{tag}_{j}{k}"), R(f"v{tag}_{k}{i}")), EMU[k]) for k in G]))

        boundary("t", 1, 2)
        define("dtt", sub(self.ztau(2), self.ztau(1)))
        define("d2t", m2(0.25, R("dtt")))
        for i in G:
            for j in G:
                e = op("+", R(f"b0t_{i}{j}"), m2(R("d2t"), R(f"wt_{i}{j}")))
                define(f"B1_{i}{j}", op("+", e, div(EMU[i], R("dtt"))) if i == j else e)
                e = m2(R("d2t"), R(f"ut_{i}{j}"))
                define(f"CC_{i}{j}", sub(e, div(EMU[i], R("dtt"))) if i == j else e)
            define(f"H1_{i}", op("+", R(f"h0t_{i}"), m2(m2(2.0, R("d2t")), R(f"c0t_{i}"))))
        boundary("b", ND, ND - 1)
        define("dtb", sub(self.ztau(ND), self.ztau(ND - 1)))
        define("d2b", m2(0.25, R("dtb")))
        define("sumrfl", lsum([m2(m2(rfl, EMU[j]), WT[j]) for j in G]))
        define("surfac", div(4.0, op("+", 1.0, m2(2.0, R("sumrfl")))))
        for i in G:
            define(f"sum0b_{i}", op("+", div(EMU[i], R("dtb")), m2(R("d2b"), lsum([R(f"wb_{i}{k}") for k in G]))))
        for i in G:
            d1 = div(EMU[i], R("dtb"))
            for j in G:
                e = m2(neg(R("d2b")), R(f"ub_{i}{j}"))
                define(f"AA_{i}{j}", op("+", e, d1) if i == j else e)
                e = sub(op("+", R(f"b0b_{i}{j}"), m2(R("d2b"), R(f"wb_{i}{j}"))),
                        m2(m2(m2(m2(R(f"sum0b_{i}"), R("surfac")), rfl), EMU[j]), WT[j]))
                define(f"BN_{i}{j}", op("+", e, d1) if i == j else e)
            define(f"HN_{i}", op("+", sub(R(f"h0b_{i}"), m2(m2(2.0, R("d2b")), R(f"c0b_{i}"))),
                                 m2(m2(m2(m2(R(f"sum0b_{i}"), R("surfac")), 0.25), rfl), zflux)))

        if self.sweep:
            return self.solve_sweep()

        # GEN_ID interior coefficients, written inline where BLKSLV reads them (same values as stored arrays)
        def A(i, L):
            return div(EMU[i], sub(self.ztau(L + 1), self.ztau(L - 1)))

        def Hm(i, L):
            return m2(self.fz(L), self.sum0("even" if L % 2 == 0 else "odd", i, L))

        def Bm(r, c, L):
            e = m2(neg(self.sumij("even" if L % 2 == 0 else "odd", r, c, L)), WT[c])
            return op("+", e, 1.0) if r == c else e

        E = {}
        for r in G:
            for c in G:
                def fn(L, r=r, c=c):
                    if L == 1:
                        return R(f"B1_{r}{c}")
                    if L == ND:
                        return lsum([R(f"BN_{r}{c}")] + [m2(R(f"AA_{r}{k}"), self.fr(f"dd_{k}{c}", L - 1)) for k in G])
                    return op("+", Bm(r, c, L), m2(A(r, L), self.fr(f"dd_{r}{c}", L - 1)))
                E[(r, c)] = self.fam_lazy(f"bm_{r}{c}", fn)
        self.E = E
        self.inv4(E)
        Ef = dict(E)
        for r in G:
            for c in G:
                def fn(L, r=r, c=c):
                    if L == 1:
                        return lsub(m2(neg(self.fr(Ef[(r, 1)], L)), R("CC_1%d" % c)),
                                    [m2(self.fr(Ef[(r, k)], L), R(f"CC_{k}{c}")) for k in (2, 3, 4)])
                    if L == ND:
                        return 0.0
                    return m2(neg(self.fr(Ef[(r, c)], L)), neg(A(c, L)))
                self.fam_lazy(f"dd_{r}{c}", fn)
        for j in G:
            def fn(L, j=j):
                if L == 1:
                    return R(f"H1_{j}")
                if L == ND:
                    return lsub(R(f"HN_{j}"), [m2(R(f"AA_{j}{k}"), self.fr(f"rr_{k}", L - 1)) for k in G])
                return sub(Hm(j, L), m2(A(j, L), self.fr(f"rr_{j}", L - 1)))
            self.fam_lazy(f"hm_{j}", fn)
        for j in G:
            self.fam_lazy(f"rr_{j}", lambda L, j=j: lsum([m2(self.fr(Ef[(j, k)], L), self.fr(f"hm_{k}", L)) for k in G]))
        for j in G:
            def fn(L, j=j):
                if L == 1:
                    return self.fr(f"rr_{j}", ND)
                return lsum([self.fr(f"rr_{j}", ND + 1 - L)] + [m2(self.fr(f"dd_{j}{k}", ND + 1 - L), self.fr(f"xr_{k}", L - 1)) for k in G])
            self.fam_lazy(f"xr_{j}", fn)
        self.fam_lazy("fj", lambda L: lsum([m2(m2(self.fr(f"xr_{j}", ND + 1 - L), WT[j]), EMU[j]) for j in G]) if L % 2 == 0
                      else lsum([m2(self.fr(f"xr_{j}", ND + 1 - L), WT[j]) for j in G]))
        self.flush_lazy()

    def solve_sweep(self):
        """test19, --spelling sweep (test7's sweep spelling of GEN_ID's interior and of BLKSLV, the one test6 found
        equal to the solver port bit for bit): the interior coefficients are plain arrays along the grid; the
        elimination (bm, the 40 statements of the 4 x 4 inverse, dd) is one recurrence group of 72 arrays, the
        right-hand side (hm, rr) one of 8, the back-substitution (xr, on the reversed axis) one of 4."""
        ND = self.ND
        R = self.R
        grd = [(QG, "fjg")] + self.X
        evn = eq(sub(QG, m2(2, op("floor", div(QG, 2)))), 0)
        lp = cmin(ND, op("+", QG, 1))
        lm = cmax(1, sub(QG, 1))
        P = lambda n, L: idx(n, L, *self.xs)
        lm1 = lambda L: sub(L, 1)
        rev = lambda L: sub(ND + 1, L)
        # test22, --fuse 1: the interior coefficients Hm_i and Bm_rc are each read ONCE, by the member hm_i / bm_rc at
        # the same grid point. Written as arrays they are 20 full-size arrays filled and read back at every
        # re-evaluation; with --fuse their expressions stand inside the member that reads them (the same operations in
        # the same order, so the same numbers), and only on the interior branch that uses them.
        fuse = bool(getattr(self.a, "fuse", 0))

        def Hm_e(i, L):
            return m2(self.fz(L), ifelse(evn, self.sum0("even", i, L), self.sum0("odd", i, L)))

        def Bm_e(r, c, L):
            e = ifelse(evn, m2(neg(self.sumij("even", r, c, L)), WT[c]), m2(neg(self.sumij("odd", r, c, L)), WT[c]))
            return op("+", e, 1.0) if r == c else e
        for i in G:
            self.arr(f"A_{i}", grd, div(EMU[i], sub(self.ztau(lp), self.ztau(lm))))
            if not fuse:
                self.arr(f"Hm_{i}", grd, Hm_e(i, QG))
        for r in G:
            for c in G:
                if not fuse:
                    self.arr(f"Bm_{r}{c}", grd, Bm_e(r, c, QG))
        Bm = (lambda r, c, L: Bm_e(r, c, L)) if fuse else (lambda r, c, L: P(f"Bm_{r}{c}", L))
        Hm = (lambda j, L: Hm_e(j, L)) if fuse else (lambda j, L: P(f"Hm_{j}", L))
        E = {}
        for r in G:
            for c in G:
                def fn(L, r=r, c=c):
                    return self.first(L, lambda: R(f"B1_{r}{c}"), lambda: self.last(
                        L,
                        lambda: lsum([R(f"BN_{r}{c}")] + [m2(R(f"AA_{r}{k}"), self.fr(f"dd_{k}{c}", lm1(L))) for k in G]),
                        lambda: op("+", Bm(r, c, L), m2(P(f"A_{r}", L), self.fr(f"dd_{r}{c}", lm1(L))))))
                E[(r, c)] = self.fam(f"bm_{r}{c}", fn)
        self.E = E
        self.inv4(E)
        Ef = dict(E)
        for r in G:
            for c in G:
                def fn(L, r=r, c=c):
                    return self.first(
                        L,
                        lambda: lsub(m2(neg(self.fr(Ef[(r, 1)], L)), R("CC_1%d" % c)),
                                     [m2(self.fr(Ef[(r, k)], L), R(f"CC_{k}{c}")) for k in (2, 3, 4)]),
                        lambda: self.last(L, lambda: 0.0, lambda: m2(neg(self.fr(Ef[(r, c)], L)), neg(P(f"A_{c}", L)))))
                self.fam(f"dd_{r}{c}", fn)
        for j in G:
            def fn(L, j=j):
                return self.first(L, lambda: R(f"H1_{j}"), lambda: self.last(
                    L,
                    lambda: lsub(R(f"HN_{j}"), [m2(R(f"AA_{j}{k}"), self.fr(f"rr_{k}", lm1(L))) for k in G]),
                    lambda: sub(Hm(j, L), m2(P(f"A_{j}", L), self.fr(f"rr_{j}", lm1(L))))))
            self.fam(f"hm_{j}", fn)
        for j in G:
            self.fam(f"rr_{j}", lambda L, j=j: lsum([m2(self.fr(Ef[(j, k)], L), self.fr(f"hm_{k}", L)) for k in G]))
        for j in G:
            def fn(L, j=j):
                return self.first(L, lambda: self.fr(f"rr_{j}", ND),
                                  lambda: lsum([self.fr(f"rr_{j}", rev(L))] +
                                               [m2(self.fr(f"dd_{j}{k}", rev(L)), self.fr(f"xr_{k}", lm1(L))) for k in G]))
            self.fam(f"xr_{j}", fn)
        # mean intensity (odd points) and the flux-like h (even points): BLKSLV's FJ
        self.fam("fj", lambda L: ifelse(
            evn,
            lsum([m2(m2(self.fr(f"xr_{j}", rev(L)), WT[j]), EMU[j]) for j in G]),
            lsum([m2(self.fr(f"xr_{j}", rev(L)), WT[j]) for j in G])))

    # The block solve's families are interleaved level by level (level L of every family before level L+1), so that
    # the document lists every array after the arrays it reads.
    def fam_lazy(self, name, fn):
        if not hasattr(self, "_lazy"):
            self._lazy = []
        self._lazy.append((name, fn))
        return name

    def flush_lazy(self):
        for L in range(1, self.ND + 1):
            for name, fn in self._lazy:
                self.arr(f"{name}_g{L}", self.X, fn(L))
        self._lazy = []

    def inv4(self, E):
        def setv(i, j, build):
            self.n_lu += 1
            snap = dict(E)
            name = (self.fam if self.sweep else self.fam_lazy)(
                f"lu{self.n_lu:02d}_{i}{j}", lambda L, snap=snap: build(lambda a, b: self.fr(snap[(a, b)], L)))
            E[(i, j)] = name
        s2 = lambda a, b, c: op("-", op("-", a, b), c)
        setv(2, 1, lambda e: div(e(2, 1), e(1, 1)))
        setv(2, 2, lambda e: sub(e(2, 2), m2(e(2, 1), e(1, 2))))
        setv(2, 3, lambda e: sub(e(2, 3), m2(e(2, 1), e(1, 3))))
        setv(2, 4, lambda e: sub(e(2, 4), m2(e(2, 1), e(1, 4))))
        setv(3, 1, lambda e: div(e(3, 1), e(1, 1)))
        setv(3, 2, lambda e: div(sub(e(3, 2), m2(e(3, 1), e(1, 2))), e(2, 2)))
        setv(3, 3, lambda e: s2(e(3, 3), m2(e(3, 1), e(1, 3)), m2(e(3, 2), e(2, 3))))
        setv(3, 4, lambda e: s2(e(3, 4), m2(e(3, 1), e(1, 4)), m2(e(3, 2), e(2, 4))))
        setv(4, 1, lambda e: div(e(4, 1), e(1, 1)))
        setv(4, 2, lambda e: div(sub(e(4, 2), m2(e(4, 1), e(1, 2))), e(2, 2)))
        setv(4, 3, lambda e: div(s2(e(4, 3), m2(e(4, 1), e(1, 3)), m2(e(4, 2), e(2, 3))), e(3, 3)))
        setv(4, 4, lambda e: sub(s2(e(4, 4), m2(e(4, 1), e(1, 4)), m2(e(4, 2), e(2, 4))), m2(e(4, 3), e(3, 4))))
        setv(4, 3, lambda e: neg(e(4, 3)))
        setv(4, 2, lambda e: sub(neg(e(4, 2)), m2(e(4, 3), e(3, 2))))
        setv(4, 1, lambda e: s2(neg(e(4, 1)), m2(e(4, 2), e(2, 1)), m2(e(4, 3), e(3, 1))))
        setv(3, 2, lambda e: neg(e(3, 2)))
        setv(3, 1, lambda e: sub(neg(e(3, 1)), m2(e(3, 2), e(2, 1))))
        setv(2, 1, lambda e: neg(e(2, 1)))
        setv(4, 4, lambda e: div(1.0, e(4, 4)))
        setv(3, 4, lambda e: div(m2(neg(e(3, 4)), e(4, 4)), e(3, 3)))
        setv(3, 3, lambda e: div(1.0, e(3, 3)))
        setv(2, 4, lambda e: div(neg(op("+", m2(e(2, 3), e(3, 4)), m2(e(2, 4), e(4, 4)))), e(2, 2)))
        setv(2, 3, lambda e: div(m2(neg(e(2, 3)), e(3, 3)), e(2, 2)))
        setv(2, 2, lambda e: div(1.0, e(2, 2)))
        setv(1, 4, lambda e: div(neg(lsum([m2(e(1, 2), e(2, 4)), m2(e(1, 3), e(3, 4)), m2(e(1, 4), e(4, 4))])), e(1, 1)))
        setv(1, 3, lambda e: div(neg(op("+", m2(e(1, 2), e(2, 3)), m2(e(1, 3), e(3, 3)))), e(1, 1)))
        setv(1, 2, lambda e: div(m2(neg(e(1, 2)), e(2, 2)), e(1, 1)))
        setv(1, 1, lambda e: div(1.0, e(1, 1)))
        setv(1, 1, lambda e: lsum([e(1, 1), m2(e(1, 2), e(2, 1)), m2(e(1, 3), e(3, 1)), m2(e(1, 4), e(4, 1))]))
        setv(1, 2, lambda e: lsum([e(1, 2), m2(e(1, 3), e(3, 2)), m2(e(1, 4), e(4, 2))]))
        setv(1, 3, lambda e: op("+", e(1, 3), m2(e(1, 4), e(4, 3))))
        setv(2, 1, lambda e: lsum([m2(e(2, 2), e(2, 1)), m2(e(2, 3), e(3, 1)), m2(e(2, 4), e(4, 1))]))
        setv(2, 2, lambda e: lsum([e(2, 2), m2(e(2, 3), e(3, 2)), m2(e(2, 4), e(4, 2))]))
        setv(2, 3, lambda e: op("+", e(2, 3), m2(e(2, 4), e(4, 3))))
        setv(3, 1, lambda e: op("+", m2(e(3, 3), e(3, 1)), m2(e(3, 4), e(4, 1))))
        setv(3, 2, lambda e: op("+", m2(e(3, 3), e(3, 2)), m2(e(3, 4), e(4, 2))))
        setv(3, 3, lambda e: op("+", e(3, 3), m2(e(3, 4), e(4, 3))))
        setv(4, 1, lambda e: m2(e(4, 4), e(4, 1)))
        setv(4, 2, lambda e: m2(e(4, 4), e(4, 2)))
        setv(4, 3, lambda e: m2(e(4, 4), e(4, 3)))

    # ================================================================== 6. outputs: layer-mean actinic flux, model levels
    def outputs(self):
        self.par("flux_unit", units="1/s", default=1.0, desc="Carries the unit label of the band fluxes (value 1).")
        self.outputs_layers()
        self.outputs_cells(lambda k, b: idx(f"Fl_k{k}", b, QI, QJ))

    def outputs_layers(self):
        ND, NLEV = self.ND, self.NLEV
        zt, fz, fj = (lambda L: self.fr("zt", L)), (lambda L: self.fr("fz", L)), (lambda L: self.fr("fj", L))
        PP = lambda e: idx("ppp", e, QI, QJ)
        for k in range(1, NLEV + 1):
            lz0 = ND + 2 - 2 * self.l2lev[k + 1]
            lz1 = ND + 2 - 2 * self.l2lev[k]
            sumj = op("+", m2(op("+", m2(4.0, fj(lz0)), fz(lz0)), sub(zt(lz0 + 1), zt(lz0))),
                      m2(op("+", m2(4.0, fj(lz1)), fz(lz1)), sub(zt(lz1), zt(lz1 - 1))))
            sumt = sub(op("+", sub(zt(lz0 + 1), zt(lz0)), zt(lz1)), zt(lz1 - 1))
            for lz in range(lz0 + 2, lz1 - 1, 2):
                sumj = op("+", sumj, m2(op("+", m2(4.0, fj(lz)), fz(lz)), sub(zt(lz + 1), zt(lz - 1))))
                sumt = sub(op("+", sumt, zt(lz + 1)), zt(lz - 1))
            self.arr(f"avgf_k{k}", self.X, div(sumj, sumt), desc=f"layer-mean actinic flux / solar flux, layer {k}")
            pp = PP(1) if k == 1 else m2(op("+", PP(k), PP(k + 1)), 0.5)
            fff = m2(idx(cst([K["fl"][ww] for ww in self.bsel]), QW), self.CB(f"avgf_k{k}"))
            if 11 in self.bpos:
                rule11 = land(eq(QW, self.bpos[11]), gt(pp, 100.0))     # JRATET: band 11 zero where p > 100 hPa
                fff = ifelse(rule11, 0.0, fff)
            self.arr(f"Fl_k{k}", self.X, ifelse(gt(self.C("dark"), 0.5), 0.0, fff),
                     desc=f"band actinic flux of layer {k}, photons cm^-2 s^-1 (Earth-Sun factor 1)")

    def outputs_cells(self, layer_flux):
        """the 18 outputs per cell; layer_flux(k, b) = the band-b flux of layer k at (QI, QJ)"""
        cell = [(QI, "lon"), (QJ, "lat"), (QK, "lev")]
        for b, band in enumerate(BANDS, 1):
            if b not in self.bpos:        # a band that is not computed (--bands): its output is zero
                self.arr(f"Fc_{band}", cell, m2(0.0, "flux_unit"), units="1/s",
                         desc=f"Layer actinic flux, {band} nm band: NOT COMPUTED (zero); coupled into FastJX.Fin_{band}.")
                continue
            self.arr(f"Fc_{band}", cell,
                     m2(lsum([ifelse(eq(QK, k), layer_flux(k, self.bpos[b]), 0.0) for k in range(1, self.NLEV + 1)]), "flux_unit"),
                     units="1/s", desc=f"Layer actinic flux, {band} nm band, per cell; coupled into FastJX.Fin_{band}.")

    # ================================================================== 7. test21: two grids and the extrapolation
    MEMBER_SETS = ("fjg", "fjo", "fjm")          # index sets whose size depends on the grid

    def member(self, sfx, pattern):
        """One scattering grid with its solve and its layer fluxes, every array it defines renamed <name>_<sfx> and its
        grid index sets fjg / fjo / fjm renamed likewise, so that two grids live side by side in one component."""
        self.set_grid(pattern)
        v0, e0 = set(self.vars), len(self.eqs)
        self.grid()
        self.solve()
        self.outputs_layers()
        new = [n for n in self.vars if n not in v0]
        syms = {QI, QJ, QK, QL, QE, QW, QM, QN, QG, QO, QS}
        assert not (set(new) & syms), "a member array is named like a loop symbol"
        assert not any(n.endswith(("_ma", "_mb")) for n in new), "a name already ends like a member suffix"
        vmap = {n: f"{n}_{sfx}" for n in new}
        imap = {i: f"{i}_{sfx}" for i in self.MEMBER_SETS}

        def ren(e):
            if isinstance(e, str):
                return vmap.get(e, e)
            if isinstance(e, list):
                return [ren(x) for x in e]
            if isinstance(e, dict):
                out = {}
                for k, v in e.items():
                    if k in ("op", "output_idx", "value", "reduce", "wrt"):
                        out[k] = v                                   # not names of arrays (value: an inline constant)
                    elif k == "from":
                        out[k] = imap.get(v, v)
                    elif k == "ranges":
                        out[k] = {sym: ren(r) for sym, r in v.items()}
                    else:
                        out[k] = ren(v)
                return out
            return e
        for q in self.eqs[e0:]:
            assert isinstance(q["lhs"], str) and q["lhs"] in vmap, q["lhs"]
            q["lhs"] = vmap[q["lhs"]]
            q["rhs"] = ren(q["rhs"])
        for n in new:
            v = self.vars.pop(n)
            if "shape" in v:
                v["shape"] = [imap.get(x, x) for x in v["shape"]]
            self.vars[vmap[n]] = v
        cut = sorted(set(x for x in self.jx if x > 0))
        assert len(cut) == 1, "a member of a pair must have the same number of sub-layers in every cut layer"
        self.members.append(dict(sfx=sfx, pattern=pattern, jx=list(self.jx), ND=self.ND, NO=self.NO, nm=max(self.jx) + 1,
                                 pieces=cut[0] + 1))

    def outputs_pair(self):
        """A layer with k sub-layers is cut into k + 1 pieces, and the error of the layer flux falls with the square of
        the piece size (test20: measured on 66,042 columns). For two grids with m < n pieces
            F = (n^2 F_n - m^2 F_m) / (n^2 - m^2)
        has no leading error term: F = F_n + wa (F_n - F_m), wa = m^2 / (n^2 - m^2).
        LIMITER (--pair-limit, default 0.5; 0 = none): the law holds where the two grids are close. Where a band is
        absorbed almost completely (the far ultraviolet near the ground: fluxes of 1e-30 and less) the two grids differ
        by large factors and the plain formula gives small negative fluxes (found by the stand-alone check: 3,373 of
        20,736 values). So the correction is kept within +- limit x |F_n|: the result then has the sign of F_n and
        stays within a factor (1 +- limit) of it."""
        ma, mb = self.members
        assert [x > 0 for x in ma["jx"]] == [x > 0 for x in mb["jx"]], "the two patterns must cut the same layers"
        m, n = ma["pieces"], mb["pieces"]
        assert m < n, "--pair A|B: A is the coarser grid"
        self.wa = float(m * m) / float(n * n - m * m)
        self.wb = float(n * n) / float(n * n - m * m)
        self.par("flux_unit", units="1/s", default=1.0, desc="Carries the unit label of the band fluxes (value 1).")
        lim = float(self.a.pair_limit)

        def layer_flux(k, b):
            fn = idx(f"Fl_k{k}_mb", b, QI, QJ)
            d = m2(self.wa, sub(fn, idx(f"Fl_k{k}_ma", b, QI, QJ)))
            if lim > 0.0:
                bound = m2(lim, cmax(fn, neg(fn)))
                d = cmax(neg(bound), cmin(bound, d))
            return op("+", fn, d)
        self.outputs_cells(layer_flux)

    def list_operands(self):
        """the model's convention (and what the runner's splitting rule walks): a faq lists the arrays it reads in `args`"""
        def names(e, acc):
            if isinstance(e, str):
                if e in self.vars:
                    acc.add(e)
            elif isinstance(e, dict):
                for x in e.get("args", []):
                    names(x, acc)
                for k in ("expr", "filter"):
                    if k in e:
                        names(e[k], acc)
                for v in e.get("bindings", {}).values():
                    names(v, acc)
            return acc
        # test19, sweep spelling (test7's rule): a member of a recurrence group must not name itself or a group peer whole
        # (a bare name is not a causal read, esm-spec 4.3.1.1; `validate` reports recurrence_not_wellfounded). So that the
        # dependency walk still reaches everything the group reads, every member lists the arrays the GROUP reads from
        # outside it.
        def group_of(n):
            if not self.sweep:
                return None
            sfx = n[-3:] if self.pair and n.endswith(("_ma", "_mb")) else ""
            for g, pre in (("g1", ("bm_", "lu", "dd_")), ("g2", ("hm_", "rr_")), ("g3", ("xr_",)), ("g4", ("pl0",))):
                if n.startswith(pre):
                    return g + sfx
            return None
        reads = {}
        for e in self.eqs:
            r = e["rhs"]
            if isinstance(r, dict) and r.get("op") == "faq" and isinstance(e["lhs"], str):
                reads[e["lhs"]] = names(r["expr"], names(r.get("filter"), set()))
        ext = {}
        for n, rd in reads.items():
            g = group_of(n)
            if g:
                ext.setdefault(g, set()).update(x for x in rd if group_of(x) != g)
        if self.sweep:
            for sfx in (("_ma", "_mb") if self.pair else ("",)):
                sizes = {g: sum(1 for n in reads if group_of(n) == g + sfx) for g in ("g1", "g2", "g3", "g4")}
                assert sizes == {"g1": 72, "g2": 8, "g3": 4, "g4": 1}, (sfx, sizes)
        for e in self.eqs:
            r = e["rhs"]
            if isinstance(r, dict) and r.get("op") == "faq":
                g = group_of(e["lhs"]) if isinstance(e["lhs"], str) else None
                # a recurrence that is not in a group (test22, --geom loop: zz, DSr, DAr, UA, US, ttr) reads itself at an
                # earlier position: like a group member it must not list its own name (a bare name is not a causal read)
                r["args"] = sorted(ext[g]) if g else sorted(n for n in names(r["expr"], names(r.get("filter"), set())) if n != e["lhs"])

    def build(self):
        self.clock()
        self.column()
        self.optics()
        self.sphere()
        self.beam()
        if self.pair:
            self.member("ma", self.pair[0])
            self.member("mb", self.pair[1])
            self.outputs_pair()
        else:
            self.grid()
            self.solve()
            self.outputs()
        self.list_operands()
        return self


def tag_of(a):
    if a.tag:
        return a.tag
    s = a.sub.replace(",", "_")
    return f"L{a.nlev}_c{a.clouds}_s{s}"


def dump(obj, path, indent=None):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, separators=(",", ":") if indent is None else None, ensure_ascii=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlev", type=int, default=8)
    ap.add_argument("--sub", default="0")
    ap.add_argument("--clouds", type=int, default=1)
    ap.add_argument("--beam", choices=["cloudj", "interp"], default="cloudj", help="beam inside cut layers (interp: test10)")
    ap.add_argument("--spacing", choices=["cloudj", "log"], default="cloudj", help="positions of the inserted points (log: test10's L)")
    ap.add_argument("--month", type=int, default=7)
    ap.add_argument("--spelling", choices=["unrolled", "sweep"], default="unrolled",
                    help="test19: sweep = the scattering grid and the block solve as arrays along the grid (recurrence groups)")
    ap.add_argument("--pair", default="", help="test21: 'A|B' = two sub-layer patterns (A coarser) solved side by side, "
                    "layer fluxes extrapolated from the two; needs --spelling sweep; --sub is then not used")
    ap.add_argument("--pair-limit", dest="pair_limit", type=float, default=0.5,
                    help="test21: the extrapolation's correction is kept within +- this share of the finer grid's flux (0 = no limit)")
    ap.add_argument("--bands", default="", help="test22: 'LO-HI' = only these wavelength bands (1..18) are computed, the "
                    "others' outputs are zero; default all 18. '12-18' for a model whose levels are all below 100 hPa")
    ap.add_argument("--fuse", type=int, default=0, help="test22: 1 = the interior coefficients Hm_i, Bm_rc are written inside "
                    "the members that read them instead of as 20 arrays of their own (needs --spelling sweep; same numbers)")
    ap.add_argument("--darkskip", type=int, default=0, help="test22: 1 = the members of the solve's recurrence groups are "
                    "guarded by the column's dark flag (their outputs are zero there anyway); needs --spelling sweep")
    ap.add_argument("--geom", choices=["unrolled", "loop"], default="unrolled",
                    help="test22: loop = the altitude chain, SPHERE1N and the optical-depth chain as arrays along the layer "
                         "index (recurrences) instead of one array per layer: the same operations, about 1,100 arrays fewer; "
                         "needs --spelling sweep")
    ap.add_argument("--clim", choices=["inline", "input"], default="inline",
                    help="where the two monthly climatologies (UV albedo, ozone profile) come from. input (the one "
                         "in use) = two data inputs at their SOURCE resolution, FJClim.UVALB (2 x 2.5 map) and "
                         "FJClim.O3CLIM (by latitude band), which the runner fills from the file of the RUN's month; "
                         "the component averages the map over each model cell and picks each row's band, so nothing "
                         "in it depends on the month or on the model grid. inline = the numbers of --month on the "
                         "native 4 x 5 grid written into the component (the first form; 4 x 5 and one month only)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--standalone", type=int, nargs=2, default=None, metavar=("NLON", "NLAT"))
    ap.add_argument("--model-repo", dest="model_repo", default=f"{REPOS}/reseact.esm",
                    help="the model repository: its reseact.esm is the base document, the variant is written beside it")
    ap.add_argument("--standalone-dir", dest="standalone_dir", default=f"{HERE}/standalone")
    a = ap.parse_args()
    tag = tag_of(a)
    g = Col(a).build()
    isets = {"fjl": interval(L1U), "fje": interval(NE), "fjb": interval(len(g.bsel)), "fjleg": interval(NLEG),
             "fjk": interval(51), "fjone": interval(1)}
    if a.clim == "input":
        isets.update({"fjalat": interval(N_ALB_LAT), "fjalon": interval(N_ALB_LON), "fjband": interval(N_O3_BAND)})
    if g.pair:
        for mb in g.members:
            isets.update({f"fjg_{mb['sfx']}": interval(mb["ND"]), f"fjo_{mb['sfx']}": interval(mb["NO"]),
                          f"fjm_{mb['sfx']}": interval(mb["nm"])})
    elif g.sweep:
        isets.update({"fjg": interval(g.ND), "fjo": interval(g.NO), "fjm": interval(max(g.jx) + 1)})
    model = {"variables": g.vars, "equations": g.eqs}
    if g.imports:
        model = {"expression_template_imports": g.imports, **model}
    desc = (f"Column photolysis radiative transfer (Cloud-J 8.0.2 core: spectral data FJX_spec.dat and cloud tables "
            f"FJX_scat-cld.dat v2025-01, spherical direct beam SPHERE1N, 8-stream block solve GEN_ID + BLKSLV, layer-mean "
            f"actinic flux of OPMIE) as a component INSIDE the model, {a.spelling} spelling, step clock. Column: 72 GEOS-FP "
            f"layers + 1 above; clouds={'GEOS-Chem flag 3' if g.clouds else 'none (clear sky)'}; fixed sub-layers "
            + (f"TWO GRIDS {a.pair} (beam {a.beam}, spacing {a.spacing}) of {g.members[0]['ND']} and {g.members[1]['ND']} points, the layer "
               f"fluxes extrapolated from them: finer + {g.wa!r} x (finer - coarser), the correction limited to +- {a.pair_limit} x |finer|" if g.pair else
               f"{a.sub} (beam {a.beam}, spacing {a.spacing}) -> scattering grid of {g.ND} points") +
            f"; outputs for the model's {a.nlev} levels" + (f"; ONLY BANDS {a.bands} computed, the others' outputs zero" if a.bands else "") + (". UV albedo and ozone climatology: DATA INPUTS at their source resolution for the month of the run (FJClim.UVALB, FJClim.O3CLIM), "
                                                                "averaged over the model cells here: nothing in this component depends on the month or on the horizontal grid. " if a.clim == "input" else
                                                               f". Month {a.month} (albedo and ozone climatology inline). ") +
            "Generated by components/gaschem/fastjx/column/gen_fjreal.py; "
            "do not edit by hand.")
    comp_name = f"fjreal_{tag}.esm"
    comp = {"esm": "2.1.0",
            "metadata": {"name": "FJColumn", "description": desc, "authors": ["generated by components/gaschem/fastjx/column/gen_fjreal.py"],
                         "tags": ["photolysis", "cloud-j", "fast-jx", "column"]},
            "index_sets": isets,
            "models": {"FJColumn": model}}
    comp_path = f"{COMPDIR}/{comp_name}"
    dump(comp, comp_path)
    # ---- the model variant
    d = json.load(open(f"{a.model_repo}/reseact.esm"))
    d["models"]["FastJX"] = {"ref": FLUXIN_COMP}
    d["models"]["FJColumn"] = {"ref": f"../EarthSciModels/components/gaschem/fastjx/{comp_name}"}
    if a.clim == "input":        # test23: the loader of the two monthly climatologies (the runner picks the run's month)
        d["models"]["FJClim"] = {"ref": "../EarthSciModels/components/earthsci_data/fjclim.esm"}
    Cp = d["coupling"]
    for src, dst in g.couple_in:
        Cp.append({"type": "variable_map", "from": src, "to": f"FJColumn.{dst}", "transform": "param_to_var",
                   "description": f"{src} -> the column photolysis component's input {dst}."})
    for band in BANDS:
        Cp.append({"type": "variable_map", "from": f"FJColumn.Fc_{band}", "to": f"FastJX.Fin_{band}", "transform": "param_to_var",
                   "description": f"Column photolysis component's layer actinic flux, {band} nm band -> FastJX's flux input."})
    d["metadata"]["description"] = ("VARIANT of reseact.esm with the COLUMN Fast-JX: the 18 Fast-JX band actinic fluxes come from the "
                                    f"mounted column component FJColumn ({comp_name}, Cloud-J physics). Generated by EarthSciModels "
                                    "components/gaschem/fastjx/column/gen_fjreal.py; do not edit by hand. BASE DESCRIPTION: "
                                    + d["metadata"].get("description", ""))
    doc_path = f"{a.model_repo}/reseact_fjreal_{tag}.esm"
    dump(d, doc_path, indent=1)
    nodes = sum(count_nodes(e["rhs"]) + 1 for e in g.eqs)
    npar = sum(1 for v in g.vars.values() if v["type"] == "parameter")
    print(f"{tag}: component {os.path.getsize(comp_path):,} bytes, {len(g.vars)} variables ({npar} parameters), "
          f"{len(g.eqs)} equations, {nodes} expression nodes; ND={'+'.join(str(m['ND']) for m in g.members) if g.pair else g.ND}, inserted sub-layers {sum(g.jx)}; "
          f"couplings in {len(g.couple_in)}, out 18; document {os.path.getsize(doc_path):,} bytes")
    print("  component:", comp_path)
    print("  document :", doc_path)
    if a.standalone:
        nlon, nlat = a.standalone
        sm = copy.deepcopy(model)
        V, Q = sm["variables"], sm["equations"]
        V["chk"] = {"type": "unknown", "units": "1", "default": 0.0, "shape": ["lon", "lat", "lev"]}
        R3 = {QI: frm("lon"), QJ: frm("lat"), QK: frm("lev")}
        Q.append({"lhs": faq([QI, QJ, QK], R3, op("D", idx("chk", QI, QJ, QK), wrt="t")),
                  "rhs": faq([QI, QJ, QK], R3, m2(1.0e-30, lsum([idx(f"Fc_{b}", QI, QJ, QK) for b in BANDS])),
                             args=[f"Fc_{b}" for b in BANDS])})
        sdoc = {"esm": "2.1.0",
                "metadata": {"name": "fjreal_standalone", "description": "STAND-ALONE test document of " + comp_name +
                             ": the component inlined, one dummy state reading its 18 outputs. For m1_check.jl.",
                             "authors": ["generated by components/gaschem/fastjx/column/gen_fjreal.py"]},
                "metaparameters": {"LAT0": {"type": "integer", "default": 29}, "LON0": {"type": "integer", "default": 11}},
                "index_sets": {"lon": interval(nlon), "lat": interval(nlat), "lev": interval(a.nlev),
                               "gf_t": {"kind": "interval", "size": 2, "records": True}, "gf_lev": interval(NNAT),
                               "gf_lat": interval(NGLAT), "gf_lon": interval(NGLON), **isets},
                "models": {"FJColumn": sm}}
        os.makedirs(a.standalone_dir, exist_ok=True)
        spath = f"{a.standalone_dir}/standalone_{tag}.esm"
        dump(sdoc, spath)
        print("  standalone:", spath, f"{os.path.getsize(spath):,} bytes")


if __name__ == "__main__":
    main()
