# -*- coding: utf-8 -*-
"""Generators of random instances and brute-force enumerations for the tests.

The brute-force functions are written independently of the DPs of the module: they enumerate the dispatch plans
over all |V|^n assignments or over all cumulative sequences in the order of the exits."""

from __future__ import annotations

import itertools
import math
import random

from oeaudc.ornek import Ornek, c_sapka, kalkis_takvimi
from oeaudc.ortak import EPS, en_fazla, stable_seed


# ----------------------------------------------------------------------------
# Random instances
# ----------------------------------------------------------------------------
def artan_varis(D, tau):
    """Corrects τ so that A_v = D_v + τ_v is strictly increasing (τ ≥ 0 is kept)."""
    tau = list(tau)
    for v in range(1, len(D)):
        if D[v] + tau[v] <= D[v - 1] + tau[v - 1]:
            tau[v] = D[v - 1] + tau[v - 1] - D[v] + 1
    return tau


def rastgele_ornek(tohum, N, M, n_sefer=3, kappa=None, beta=None, c=None, takvim="D",
                   p_ust=30):
    """Small random instance that satisfies the conditions of the model. takvim: "D" (the adopted
    design) or "rastgele" (random departures between E and Ĉ + a last departure at Ĉ)."""
    rng = random.Random(stable_seed("TEST", tohum, N, M, n_sefer, takvim))
    P = [[rng.randint(1, p_ust) for _ in range(M)] for _ in range(N)]
    if beta is None:
        beta = rng.choice([1.0, 0.95, 0.9, 0.8, 0.7])
    Chat = c_sapka(P)
    E = min(sum(r) for r in P)
    D = None
    if takvim == "rastgele" and Chat - E >= n_sefer + 1:
        noktalar = sorted(rng.sample(range(E, Chat), n_sefer))
        D = tuple(noktalar) + (Chat + rng.randint(0, 3),)
    else:
        try:
            D = kalkis_takvimi(P, n_sefer)
            if len(D) < 3 or any(b <= a for a, b in zip(D, D[1:])):
                D = None
        except ValueError:
            D = None                          # H ≤ E can occur when P is very small
    if D is None:
        D = tuple(Chat - n_sefer + v for v in range(max(n_sefer, 2) + 1))
    tau = artan_varis(D, [rng.randint(0, 15) for _ in D])
    if kappa is None:
        kappa = rng.randint(2, max(2, N - 1))
    if c is None:
        c = rng.choice([1, 7, 500])
    return Ornek(f"T{tohum}-N{N}-M{M}", P, beta, D, tau, kappa, c, n_duzenli=n_sefer)


def rastgele_sevkiyat(rng, n, V):
    """Pure dispatch input (t, D, A, κ, ψ). t is strictly increasing; some departures can coincide exactly with an exit
    (boundary t_k = D_v), and some can be before the first exit (empty departure).
    ψ is an integer most of the time in order to create ties."""
    t = []
    x = 0
    for _ in range(n):
        x += rng.choice([1, 1, 2, 3, 5])
        t.append(float(x) if rng.random() < 0.7 else x + rng.choice([0.25, 0.5]))
    araliklar = sorted(set(rng.sample(range(0, int(t[-1]) + 1), min(V - 1, int(t[-1]) + 1))))
    while len(araliklar) < V - 1:
        araliklar.append(araliklar[-1] + 1)
    D = [float(d) for d in araliklar[:V - 1]] + [float(max(t[-1], araliklar[V - 2] + 1) + rng.randint(0, 2))]
    if D[-1] <= D[-2]:
        D[-1] = D[-2] + 1
    tau = artan_varis(D, [rng.randint(0, 4) for _ in D])
    A = [d + tt for d, tt in zip(D, tau)]
    kappa = rng.randint(2, 4)
    yayilim = A[-1] - A[0]
    secim = rng.random()
    if secim < 0.15:
        psi = 0.0
    elif secim < 0.75:
        psi = float(rng.randint(1, int(3 * yayilim) + 1))
    else:
        psi = rng.uniform(0.0, 3.0 * yayilim)
    return t, D, A, kappa, psi


# ----------------------------------------------------------------------------
# Brute force
# ----------------------------------------------------------------------------
def ilk_seferler(t, D):
    """First departure that each position can reach (0-based)."""
    out = []
    for tk in t:
        v = 0
        while not en_fazla(tk, D[v]):
            v += 1
        out.append(v)
    return out


def yuk_degerleri(yuk, A, kappa, psi):
    """(F1, U, G); F1 is summed in the same order as in plan_kur."""
    F1 = 0.0
    for x, a in zip(yuk, A):
        F1 = F1 + x * a
    U = sum(-(-x // kappa) for x in yuk)
    return F1, U, F1 + psi * U


def tum_atamalar(t, D, A, kappa, psi):
    """All feasible assignments (including those not in the order of the exits): [(assignment, load, F1, U, G)]."""
    V = len(D)
    ilk = ilk_seferler(t, D)
    out = []
    for atama in itertools.product(*[range(ilk[k], V) for k in range(len(t))]):
        yuk = [0] * V
        for v in atama:
            yuk[v] += 1
        F1, U, G = yuk_degerleri(yuk, A, kappa, psi)
        out.append((atama, tuple(yuk), F1, U, G))
    return out


def sirali_planlar(t, D):
    """All plans in the order of the exits: nondecreasing j, j_v ≤ e_v, j_0 = 0, j_|V| = n."""
    V, n = len(D), len(t)
    e = [sum(1 for tk in t if en_fazla(tk, d)) for d in D]
    out = []

    def uret(v, onceki, yol):
        if v == V:
            out.append((0,) + tuple(yol) + (n,))
            return
        for j in range(onceki, e[v - 1] + 1):
            uret(v + 1, j, yol + [j])

    uret(1, 0, [])
    return out, e


def kumulatif(yuk):
    j = [0]
    for x in yuk:
        j.append(j[-1] + x)
    return tuple(j)


def esit(a, b):
    return abs(a - b) <= EPS * max(1.0, abs(a), abs(b))


def pareto_etkin_mi(F1, U, noktalar):
    """Is (F1, U) nondominated in the set of points?"""
    for F, u in noktalar:
        if (F <= F1 + EPS * max(1.0, abs(F1)) and u <= U
                and (F < F1 - EPS * max(1.0, abs(F1)) or u < U)):
            return False
    return True


def kaba_cephe(noktalar):
    """Nondominated (F1, U) points by pairwise comparison (independent of the module)."""
    kume = sorted(set(noktalar), key=lambda p: (p[1], p[0]))
    return [p for p in kume if pareto_etkin_mi(p[0], p[1], kume)]


def tum_permutasyonlar(N):
    return itertools.permutations(range(N))


def faktoriyel(N):
    return math.factorial(N)
