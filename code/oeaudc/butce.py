# -*- coding: utf-8 -*-
"""Değerlendirme bütçesi (Bölüm 1 taahhüdü: arama yapan sürümler Q-öğrenme eğitimi dahil
EŞİT sayıda tam değerlendirmeyle çalışır).

Bir değerlendirme, bir tam sıranın çizelge ve sevkiyat planıyla birlikte çözümlenmesidir.
Sayılanlar: TA'da başlangıç çözümü ve her komşu, simülasyonda her tur, her yeniden kurma
turu. NEH, SIM-S ve MILP bütçe dışıdır.

EnIyi, bütün yöntemlerde aynı kuralla en iyi bilinen çözümü tutar: Z* yalnız Z < Z* − ε
olduğunda yenilenir."""

from __future__ import annotations

import math

import numpy as np

from .ortak import EPS


def butce_boyutu(N: int, lam: int) -> int:
    """B = 1 + λ|N|²."""
    return 1 + int(lam) * N * N


class Butce:
    def __init__(self, B: int):
        if B < 1:
            raise ValueError("Bütçe en az 1 değerlendirme olmalıdır.")
        self.B = int(B)
        self.harcanan = 0

    @property
    def kalan(self) -> int:
        return self.B - self.harcanan

    def harca(self, n: int = 1):
        if n < 0 or self.harcanan + n > self.B:
            raise RuntimeError("Değerlendirme bütçesi aşıldı.")
        self.harcanan += n


class EnIyi:
    """En iyi bilinen çözüm (π*, Z*) ve iyileşme geçmişi [(değerlendirme no, Z*), …]."""

    def __init__(self):
        self.Z = math.inf
        self.pi = None
        self.deg = 0                      # Z*'ın bulunduğu değerlendirmenin 1 tabanlı numarası
        self.gecmis = []

    def dene(self, Z: float, pi, deg: int) -> bool:
        if not Z < self.Z - EPS:
            return False
        self.Z, self.pi, self.deg = float(Z), [int(i) for i in pi], int(deg)
        self.gecmis.append((self.deg, self.Z))
        return True

    def toplu(self, Zler, piler, ilk: int) -> bool:
        """Sırayla değerlendirilmiş çözümler; ilk = bunlardan önceki değerlendirme sayısı."""
        j0, iyilesti = 0, False
        while True:
            uygun = np.nonzero(Zler[j0:] < self.Z - EPS)[0]
            if len(uygun) == 0:
                return iyilesti
            j = j0 + int(uygun[0])
            iyilesti = self.dene(Zler[j], piler[j], ilk + j + 1) or iyilesti
            j0 = j + 1
