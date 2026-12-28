# -*- coding: utf-8 -*-
"""Referans (yapıcı) sıralama yöntemleri: FIFO, SPT, NEH-A, NEH-E.

  FIFO  : π = (1, 2, …, |N|)
  SPT   : P_i artan; eşitlikte küçük indis
  NEH   : siparişler P_i azalan sırada (eşitlikte küçük indis) kısmi dizinin bütün
          pozisyonlarında denenir. Kısmi dizi yalnız içerdiği siparişlerle, tam örneğin
          normalizasyon sabitleriyle değerlendirilir.
    NEH-A : ölçüt kısmi ΣC = Σ_k t_k (atölye odaklı; sevkiyat sonradan planlanır)
    NEH-E : ölçüt kısmi dizinin politika altındaki Z'si (entegre)
  Seçim: en küçük ölçüt (ε içinde), sonra en küçük Σt_k, sonra en önceki pozisyon.
  İki sürüm aynı sayıda, |N|(|N|+1)/2 − 1, ekleme değerlendirir."""

from __future__ import annotations

import numpy as np

from .cekirdek import Veri, eklemeleri_degerlendir
from .ortak import EPS


def fifo(ornek):
    return list(range(ornek.N))


def spt(ornek):
    return sorted(range(ornek.N), key=lambda i: (ornek.Ptop[i], i))


def plato_sec(olcut, sumT) -> int:
    """En küçük ölçüt (ölçekli ε içinde), sonra en küçük Σt_k, sonra en küçük sıra."""
    kucuk = min(olcut)
    tol = EPS * max(1.0, abs(kucuk))
    return min((j for j, x in enumerate(olcut) if x <= kucuk + tol), key=lambda j: (sumT[j], j))


def neh(veri: Veri, entegre: bool, arsiv=None):
    """NEH-A (entegre=False) ya da NEH-E (entegre=True). Döndürür: (π, ekleme sayısı).
    NEH-E'nin son adımında değerlendirilen tam sıralar verilen arşive girer."""
    o = veri.ornek
    N = o.N
    sira = sorted(range(N), key=lambda i: (-o.Ptop[i], i))
    pi = np.empty(N, dtype=np.int64)
    pi[0] = sira[0]
    F1, U, sumT = np.empty(N), np.empty(N, dtype=np.int64), np.empty(N)
    sayac = 0
    for n in range(1, N):
        eklemeleri_degerlendir(veri.P, veri.fac, veri.D, veri.A, veri.kappa, veri.psi,
                               veri.pol if entegre else -1, pi, n, sira[n], F1, U, sumT)
        sayac += n + 1
        s = [float(x) for x in sumT[:n + 1]]
        olcut = [float(x) for x in veri.Z(F1[:n + 1], U[:n + 1])] if entegre else s
        if entegre and arsiv is not None and n == N - 1:
            for f, u in zip(F1, U):
                arsiv[u] = min(arsiv[u], f)
        pos = plato_sec(olcut, s)
        pi[pos + 1:n + 1] = pi[pos:n].copy()
        pi[pos] = sira[n]
    return [int(i) for i in pi], sayac
