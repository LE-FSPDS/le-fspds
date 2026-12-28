# -*- coding: utf-8 -*-
"""Position-based MILP without Big-M (Section 3.2) and the ε-constraint front; scipy.optimize.milp (HiGHS).

Correspondence with Section 3
-----------------------------
  Variables ............. X_{i,k}, Y_{k,v} binary; U_v integer; C_{k,m} ≥ 0 (13)
  Constraints ........... (5)–(12); optional prefix cut (15)
  agirlikli ............. objective (1); by Proposition 1, solved on the scale G = F1 + ψU
  eps / eps_cephesi ..... (14): min F1, Σ_v U_v ≤ u; front with the filter F1*(u) < F1*(u−1)

Numerical note: the absolute gap tolerance of HiGHS (1e-6) can be coarse on the scale of Z (Z ∈ [0,1]).
The coefficient vector of objective (1) is therefore built and checked to be proportional to a·(A_v, ψ),
and the model is solved with G = F1 + ψU, on the scale of minutes; Z = a·G − b.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .cizelge import cikislar
from .ortak import EPS

MILP_TOL = 1e-6
"""Tolerance used in the verification of the solver output (feasibility tolerances of HiGHS)."""


@dataclass
class MilpSonuc:
    durum: int              # scipy: 0 optimal, 1 time/iteration limit, 2 infeasible, 3 unbounded, 4 other
    mesaj: str
    optimal: bool
    deger: float | None     # objective value of the solver (on the scale of G or F1)
    sinir: float | None     # dual bound of the solver (on the same scale)
    pi: tuple | None        # sequence read from X
    sefer: tuple | None     # v(k) read from Y, 0-based
    Uv: tuple | None        # U_v read from the solution
    F1: float | None        # Σ_k A_{v(k)} computed from Y
    U: int | None
    G: float | None
    Z: float | None         # only in the weighted model
    sure: float


class MilpModeli:
    """Matrix form of the model (5)–(13) [+ (15)]: lb ≤ A x ≤ ub, bounds, and integrality."""

    def __init__(self, ornek, onek_kesimi: bool = True):
        self.ornek = ornek
        self.onek_kesimi = onek_kesimi
        N, M, V = ornek.N, ornek.M, ornek.V
        self.oX, self.oY = 0, N * N
        self.oU = self.oY + N * V
        self.oC = self.oU + V
        self.nvar = self.oC + N * M
        X = lambda i, k: self.oX + i * N + k
        Y = lambda k, v: self.oY + k * V + v
        Uv = lambda v: self.oU + v
        C = lambda k, m: self.oC + k * M + m
        satirlar, lbs, ubs = [], [], []

        def kisit(katsayilar, lb, ub):
            satirlar.append(katsayilar)
            lbs.append(lb)
            ubs.append(ub)

        inf = math.inf
        P, fac, D, kap = ornek.P, ornek.fac, ornek.D, ornek.kappa
        for i in range(N):                                                    # (5)
            kisit({X(i, k): 1.0 for k in range(N)}, 1.0, 1.0)
        for k in range(N):                                                    # (6)
            kisit({X(i, k): 1.0 for i in range(N)}, 1.0, 1.0)
        for k in range(N):
            for m in range(M):
                isl = {X(i, k): -P[i][m] * fac[k] for i in range(N)}          # −Σ_i P_{i,m}k^α X_{i,k}
                r7 = dict(isl)                                                # (7), C_{k,0} ≡ 0
                r7[C(k, m)] = 1.0
                if m > 0:
                    r7[C(k, m - 1)] = -1.0
                kisit(r7, 0.0, inf)
                if k > 0:                                                     # (8)
                    r8 = dict(isl)
                    r8[C(k, m)] = 1.0
                    r8[C(k - 1, m)] = -1.0
                    kisit(r8, 0.0, inf)
        for k in range(N):                                                    # (9)
            kisit({Y(k, v): 1.0 for v in range(V)}, 1.0, 1.0)
        for k in range(N):                                                    # (10)
            r = {Y(k, v): -float(D[v]) for v in range(V)}
            r[C(k, M - 1)] = 1.0
            kisit(r, -inf, 0.0)
        for v in range(V):
            r11 = {Y(k, v): 1.0 for k in range(N)}                            # (11)
            r11[Uv(v)] = -float(kap)
            kisit(r11, -inf, 0.0)
            r12 = {Y(k, v): -1.0 for k in range(N)}                           # (12)
            r12[Uv(v)] = float(kap)
            kisit(r12, -inf, float(kap - 1))
        if onek_kesimi:                                                       # (15)
            for k in range(N - 1):
                for v in range(V - 1):
                    r = {}
                    for w in range(v + 1):
                        r[Y(k, w)] = r.get(Y(k, w), 0.0) + 1.0
                        r[Y(k + 1, w)] = r.get(Y(k + 1, w), 0.0) - 1.0
                    kisit(r, 0.0, inf)
        ri, ci, di = [], [], []
        for s, katsayilar in enumerate(satirlar):
            for j, a in katsayilar.items():
                ri.append(s)
                ci.append(j)
                di.append(a)
        self.satir_sayisi = len(satirlar)
        self._satirlar = satirlar
        self.A = coo_matrix((di, (ri, ci)), shape=(len(satirlar), self.nvar)).tocsr()
        self.lb = np.array(lbs, dtype=float)
        self.ub = np.array(ubs, dtype=float)
        # (13): domains
        self.integrality = np.zeros(self.nvar)
        self.lo = np.zeros(self.nvar)
        self.hi = np.full(self.nvar, np.inf)
        self.integrality[self.oX:self.oC] = 1
        self.hi[self.oX:self.oU] = 1.0
        self.hi[self.oU:self.oC] = float(N)
        self._X, self._Y, self._Uv, self._C = X, Y, Uv, C

    # ------------------------------------------------------------------
    def amac_denklem1(self, mod):
        """Linear form of objective (1): coefficients ωA_v/R1 for Y_{k,v} and
        (1−ω)c/R2 for U_v; constant −ωF̲1/R1 − (1−ω)F̲2/R2."""
        o = self.ornek
        c = np.zeros(self.nvar)
        for k in range(o.N):
            for v in range(o.V):
                c[self._Y(k, v)] = mod.omega * o.A[v] / o.R1
        for v in range(o.V):
            c[self._Uv(v)] = (1.0 - mod.omega) * o.c / o.R2
        sabit = -mod.omega * o.F1alt / o.R1 - (1.0 - mod.omega) * o.F2alt / o.R2
        return c, sabit

    def amac_G(self, psi: float):
        """G = Σ A_v Y_{k,v} + ψ Σ U_v."""
        o = self.ornek
        c = np.zeros(self.nvar)
        for k in range(o.N):
            for v in range(o.V):
                c[self._Y(k, v)] = float(o.A[v])
        for v in range(o.V):
            c[self._Uv(v)] = float(psi)
        return c

    def _coz(self, c, ek=None, zaman_siniri: float = 600.0):
        kisitlar = [LinearConstraint(self.A, self.lb, self.ub)]
        if ek is not None:
            kisitlar.append(ek)
        t0 = time.perf_counter()
        res = milp(c=c, integrality=self.integrality, bounds=Bounds(self.lo, self.hi),
                   constraints=kisitlar,
                   options=dict(time_limit=float(zaman_siniri), mip_rel_gap=0.0, disp=False))
        return res, time.perf_counter() - t0

    def _oku(self, res, sure, mod=None):
        """Reads the solution and verifies it with the semi-active schedule."""
        o = self.ornek
        N, V = o.N, o.V
        sinir = getattr(res, "mip_dual_bound", None)
        sinir = None if sinir is None else float(sinir)
        if res.x is None:
            return MilpSonuc(int(res.status), str(res.message), False, None, sinir,
                             None, None, None, None, None, None, None, sure)
        x = res.x
        Xm = x[self.oX:self.oY].reshape(N, N)
        Ym = x[self.oY:self.oU].reshape(N, V)
        pi = tuple(int(np.argmax(Xm[:, k])) for k in range(N))
        sefer = tuple(int(np.argmax(Ym[k, :])) for k in range(N))
        Uv = tuple(int(round(u)) for u in x[self.oU:self.oC])
        if sorted(pi) != list(range(N)):
            raise RuntimeError("X is not a permutation in the MILP solution.")
        if np.abs(Xm - np.round(Xm)).max() > MILP_TOL or np.abs(Ym - np.round(Ym)).max() > MILP_TOL:
            raise RuntimeError("The binary variables are not integer in the MILP solution.")
        t = cikislar(o, pi)
        for k in range(N):
            if t[k] > o.D[sefer[k]] + MILP_TOL * max(1.0, abs(o.D[sefer[k]])):
                raise RuntimeError("The MILP plan is infeasible in the semi-active schedule.")
        yuk = [0] * V
        for v in sefer:
            yuk[v] += 1
        if any(Uv[v] != -(-yuk[v] // o.kappa) for v in range(V)):
            raise RuntimeError("U_v ≠ ⌈n_v/κ⌉ in the MILP solution (Constraints 11–12).")
        F1 = 0.0
        for v in range(V):
            F1 = F1 + yuk[v] * o.A[v]
        U = sum(Uv)
        G = Z = None
        if mod is not None:
            G = F1 + mod.psi * U
            Z = mod.Z(G)
        return MilpSonuc(int(res.status), str(res.message), int(res.status) == 0,
                         float(res.fun), sinir, pi, sefer, Uv, F1, U, G, Z, sure)

    # ------------------------------------------------------------------
    def agirlikli(self, mod, zaman_siniri: float = 600.0) -> MilpSonuc:
        """min Z (1) s.t. (5)–(13) [+ (15)]; solved on the scale of G."""
        cZ, _ = self.amac_denklem1(mod)
        cG = self.amac_G(mod.psi)
        if np.abs(cZ - mod.a * cG).max() > EPS * max(1.0, np.abs(cZ).max()):
            raise RuntimeError("The coefficients of objective (1) are not proportional to a·(A_v, ψ) (Proposition 1).")
        res, sure = self._coz(cG, None, zaman_siniri)
        sonuc = self._oku(res, sure, mod)
        if sonuc.G is not None and abs(sonuc.G - sonuc.deger) > MILP_TOL * max(1.0, abs(sonuc.G)):
            raise RuntimeError("The MILP objective value does not match the G computed from the solution.")
        return sonuc

    def eps(self, u: int, zaman_siniri: float = 600.0) -> MilpSonuc:
        """(14): min F1 = Σ A_v Y_{k,v}, s.t. (5)–(13) [+ (15)] and Σ_v U_v ≤ u."""
        c = self.amac_G(0.0)
        satir = np.zeros(self.nvar)
        satir[self.oU:self.oC] = 1.0
        ek = LinearConstraint(satir.reshape(1, -1), -np.inf, float(u))
        res, sure = self._coz(c, ek, zaman_siniri)
        sonuc = self._oku(res, sure, None)
        if sonuc.F1 is not None and abs(sonuc.F1 - sonuc.deger) > MILP_TOL * max(1.0, abs(sonuc.F1)):
            raise RuntimeError("The objective value of the ε-model does not match the F1 computed from the solution.")
        return sonuc

    # ------------------------------------------------------------------
    def vektor(self, cozum):
        """Converse direction of Corollary 1: the semi-active schedule of π and the dispatch plan are
        a solution vector of the model."""
        from .cizelge import cizelge_satirlari
        o = self.ornek
        x = np.zeros(self.nvar)
        satirlar = cizelge_satirlari(o, cozum.pi)
        for k, i in enumerate(cozum.pi):
            x[self._X(i, k)] = 1.0
            for m in range(o.M):
                x[self._C(k, m)] = satirlar[k][m]
        for k, v in enumerate(cozum.sefer):
            x[self._Y(k, v)] = 1.0
        for v, u in enumerate(cozum.araclar):
            x[self._Uv(v)] = float(u)
        return x

    def en_buyuk_ihlal(self, x) -> float:
        """Largest violation in lb ≤ Ax ≤ ub, the bounds, and integrality."""
        Ax = self.A @ x
        ihlal = max(0.0, float(np.max(self.lb - Ax)), float(np.max(Ax - self.ub)),
                    float(np.max(self.lo - x)), float(np.max(x - self.hi)))
        tam = self.integrality == 1
        return max(ihlal, float(np.max(np.abs(x[tam] - np.round(x[tam])))))


def eps_cephesi(ornek, onek_kesimi: bool = True, zaman_siniri: float = 600.0):
    """Exact Pareto front (14): F1*(u) for u = ⌈|N|/κ⌉, …, Ū; F1*(⌈|N|/κ⌉ − 1) = ∞.
    The front consists of the points (F1*(u), u) that satisfy F1*(u) < F1*(u−1).
    Returns: (front [(F1, u), …], [(u, MilpSonuc), …])."""
    model = MilpModeli(ornek, onek_kesimi)
    sonuclar, cephe = [], []
    onceki = math.inf
    for u in range(ornek.U_alt, ornek.Ubar + 1):
        s = model.eps(u, zaman_siniri)
        sonuclar.append((u, s))
        if not s.optimal:
            raise RuntimeError(f"The ε-model could not be solved exactly for u = {u}: {s.mesaj}")
        if onceki == math.inf or s.F1 < onceki - EPS * max(1.0, abs(s.F1), abs(onceki)):
            cephe.append((s.F1, u))
            onceki = s.F1
    return cephe, sonuclar
