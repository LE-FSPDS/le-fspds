# -*- coding: utf-8 -*-
"""Exploration K1: the best of ALL sequences that can be built by choosing among K1–K8 freely at every step.

The choice of rule depends only on the prefix (not on ρ or the policy). The tree branches when the rules select different
orders at a prefix; rules that select the same order count as one branch, so each leaf is a different
sequence. SIM-S, SIM-R, and SIM-QL cannot leave this set: the smallest G over the leaves is the lower bound of
these methods, whatever the budget."""

from __future__ import annotations

import numpy as np

from .cekirdek import KURAL_SAYISI, Veri, deger, kural_sec
from .hiz import jit

EN_COK_YAPRAK = 200_000_000          # upper limit: if it is exceeded, the search stops and is recorded as incomplete


@jit
def _tara(P, fac, D, A, kappa, psiler, pol, Ptop, S, sinir, en_iyi):
    """Depth-first search. en_iyi[r] = min G (with psiler[r]). Returns: (leaves, whether complete)."""
    N, M = P.shape
    hazir = np.zeros((N + 1, M))
    alindi = np.zeros(N, dtype=np.bool_)
    cs = np.empty(N)
    t = np.empty(N)
    dal = np.empty((N, KURAL_SAYISI), dtype=np.int64)       # different choices at level k
    dal_sayisi = np.zeros(N, dtype=np.int64)
    siradaki = np.zeros(N, dtype=np.int64)
    secili = np.full(N, -1, dtype=np.int64)
    yaprak = 0
    k = 0
    yeni = True
    while k >= 0:
        if yeni:                                             # first entry to the level: find the different choices
            c = 0
            for ku in range(KURAL_SAYISI):
                i = kural_sec(ku, P, fac[k], hazir[k], D, Ptop, S, alindi, cs)
                var = False
                for j in range(c):
                    if dal[k, j] == i:
                        var = True
                if not var:
                    dal[k, c] = i
                    c += 1
            dal_sayisi[k] = c
            siradaki[k] = 0
            yeni = False
        if secili[k] >= 0:                                   # undo the previous branch
            alindi[secili[k]] = False
            secili[k] = -1
        if siradaki[k] == dal_sayisi[k]:
            k -= 1
            continue
        i = dal[k, siradaki[k]]
        siradaki[k] += 1
        secili[k] = i
        alindi[i] = True
        c2 = 0.0
        for m in range(M):
            x = hazir[k, m]
            if c2 > x:
                x = c2
            c2 = x + P[i, m] * fac[k]
            hazir[k + 1, m] = c2
        t[k] = c2
        if k == N - 1:
            yaprak += 1
            for r in range(len(psiler)):
                F1, U = deger(t, N, D, A, kappa, psiler[r], pol)
                G = F1 + psiler[r] * U
                if G < en_iyi[r]:
                    en_iyi[r] = G
            if yaprak >= sinir:
                return yaprak, False
        else:
            k += 1
            yeni = True
    return yaprak, True


def kural_siniri(ornek, rholar, politika: str, sinir: int = EN_COK_YAPRAK):
    """(number of sequences that can be built, whether the search was completed, [smallest G per ρ])."""
    v = Veri(ornek, ornek.mod(0.0), politika)
    psiler = np.array([ornek.mod(r).psi for r in rholar], dtype=np.float64)
    en_iyi = np.full(len(psiler), np.inf)
    yaprak, tamam = _tara(v.P, v.fac, v.D, v.A, v.kappa, psiler, v.pol, v.Ptop, v.S, int(sinir), en_iyi)
    return int(yaprak), bool(tamam), [float(x) for x in en_iyi]
