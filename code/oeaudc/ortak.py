# -*- coding: utf-8 -*-
"""Ortak sabitler ve yardımcılar: sayısal tolerans, belirlenimci tohum, tavan bölme.

Kod içi bütün indisler 0 tabanlıdır; makaledeki i, k, m, v = kod indisi + 1.
"""

from __future__ import annotations

import zlib

EPS = 1e-9
"""Sayısal tolerans ε. Karşılaştırmalar ölçeklidir: tol(a, b) = ε·max(1, |a|, |b|).
Normalize amaç Z ∈ [0, 1] için bu, mutlak 1e-9 toleransına indirgenir."""

FFFAVA = "FFFAVA"
ODP = "ODP"
POLITIKALAR = (FFFAVA, ODP)


def stable_seed(*parts) -> int:
    """Platformdan ve oturumdan bağımsız tohum (CRC-32). Python'un hash() işlevi
    oturumdan oturuma değiştiği için kullanılmaz."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8"))


def tolerans(a: float, b: float) -> float:
    """Ölçekli tolerans ε·max(1, |a|, |b|)."""
    return EPS * max(1.0, abs(a), abs(b))


def kesin_kucuk(a: float, b: float) -> bool:
    """a, b'den tolerans ötesinde küçük mü?"""
    return a < b - EPS * max(1.0, abs(a), abs(b))


def esit(a: float, b: float) -> bool:
    """a ile b tolerans içinde eşit mi?"""
    return abs(a - b) <= EPS * max(1.0, abs(a), abs(b))


def en_fazla(a: float, b: float) -> bool:
    """a ≤ b (tolerans içinde). Bir siparişin t_k ≤ D_v ile sefere yetişmesi bu
    karşılaştırmayla sınanır; aynı kural FFFAVA, ODP ve doğrulamalarda kullanılır."""
    return a <= b + EPS * max(1.0, abs(a), abs(b))


def tavan_bol(x: int, y: int) -> int:
    """⌈x/y⌉, x ≥ 0 ve y > 0 tamsayıları için tam aritmetikle."""
    return -(-x // y)
