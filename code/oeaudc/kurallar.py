# -*- coding: utf-8 -*-
"""Öncelik kuralları K1–K8 (okunabilir referans; hızlı karşılığı cekirdek.kural_sec).

k sıradaki pozisyon, U_k sıralanmamış siparişler, a_m makine hazır olma anları olmak üzere
  Ĉ_i(k): i k. pozisyona konsaydı son makinedeki bitişi (cizelge.son_makine_bitisi)
  S_i = Σ_{m=1}^{|M|} (2m − |M| − 1)·P_{i,m}  (Palmer eğim indeksi)
  D*(k) = min{D_v : D_v ≥ min_{i∈U_k} Ĉ_i(k)}
Eşitlik: önce küçük Ĉ_i(k), sonra küçük indis."""

from __future__ import annotations

from .cizelge import son_makine_bitisi
from .ortak import en_fazla, esit, kesin_kucuk

KURALLAR = (
    ("K1", "argmin P_i (SPT)"),
    ("K2", "argmax P_i (LPT)"),
    ("K3", "argmin P_{i,1}"),
    ("K4", "argmax P_{i,1}"),
    ("K5", "argmin S_i"),
    ("K6", "argmax S_i (Palmer)"),
    ("K7", "argmin Ĉ_i(k)"),
    ("K8", "argmax {P_i : Ĉ_i(k) ≤ D*(k)}"),
)


def palmer(ornek, i: int) -> float:
    M = ornek.M
    return sum((2 * m - M - 1) * ornek.P[i][m - 1] for m in range(1, M + 1))


def kural_sec_ref(kural: int, ornek, kalan, k: int, hazir) -> int:
    """kural: 0..7 (K1..K8); kalan: sıralanmamış sipariş indisleri; k: 0 tabanlı pozisyon."""
    kalan = sorted(kalan)
    Cs = {i: son_makine_bitisi(ornek, hazir, i, k) for i in kalan}
    if kural == 7:
        cmin = min(Cs.values())
        Dyildiz = next(d for d in ornek.D if en_fazla(cmin, d))
        kalan = [i for i in kalan if en_fazla(Cs[i], Dyildiz)]
    anahtar = {
        0: lambda i: ornek.Ptop[i],
        1: lambda i: -ornek.Ptop[i],
        2: lambda i: ornek.P[i][0],
        3: lambda i: -ornek.P[i][0],
        4: lambda i: palmer(ornek, i),
        5: lambda i: -palmer(ornek, i),
        6: lambda i: Cs[i],
        7: lambda i: -ornek.Ptop[i],
    }[kural]
    sec = kalan[0]
    for i in kalan[1:]:
        x, y = anahtar(i), anahtar(sec)
        if kesin_kucuk(x, y) or (esit(x, y) and kesin_kucuk(Cs[i], Cs[sec])):
            sec = i
    return sec
