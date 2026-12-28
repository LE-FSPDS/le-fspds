# -*- coding: utf-8 -*-
"""Yarı-aktif çizelge (Bölüm 3.1; Kısıt (7)–(8)'in eşitlikle sağlandığı çözüm).

  p_{k,m} = P_{π(k),m} · k^α                    (k 1 tabanlı)
  C_{k,m} = max(C_{k−1,m}, C_{k,m−1}) + p_{k,m},  C_{0,m} = C_{k,0} = 0
  t_k     = C_{k,|M|}                           (Bölüm 3.3, çıkış anı)
"""

from __future__ import annotations


def cizelge_satirlari(ornek, pi, bas: int = 0, onceki=None):
    """π'nin `bas` pozisyonundan itibaren her pozisyon için C_{k,1..|M|} satırını döndürür.

    `onceki`, (bas−1). pozisyonun satırıdır (bas = 0 ise None). Önceki satırlar
    değişmediğinden komşu değerlendirmesinde yalnız değişen ilk pozisyondan sonrası
    yeniden hesaplanır; sonuç tam hesapla birebir aynıdır."""
    P, fac, M = ornek.P, ornek.fac, ornek.M
    if onceki is None:
        onceki = [0.0] * M
    satirlar = []
    for k in range(bas, len(pi)):
        Pi, f = P[pi[k]], fac[k]
        satir = [0.0] * M
        c = 0.0
        for m in range(M):
            s = onceki[m]
            if c > s:
                s = c
            c = s + Pi[m] * f
            satir[m] = c
        satirlar.append(satir)
        onceki = satir
    return satirlar


def cikislar(ornek, pi):
    """t_k = C_{k,|M|}, k = 1..|π|. P > 0 olduğundan kesin artandır."""
    return [satir[-1] for satir in cizelge_satirlari(ornek, pi)]


def son_makine_bitisi(ornek, hazir, i: int, k: int) -> float:
    """Ĉ_i(k): i siparişi k. pozisyona (0 tabanlı k) konsaydı son makinedeki bitişi.
    `hazir` makine hazır olma vektörüdür (a_m = C_{k−1,m})."""
    Pi, f = ornek.P[i], ornek.fac[k]
    c = 0.0
    for m in range(ornek.M):
        s = hazir[m]
        if c > s:
            s = c
        c = s + Pi[m] * f
    return c
