# -*- coding: utf-8 -*-
"""Bir sıranın çizelge ve sevkiyat planıyla birlikte çözümlenmesi (bir "değerlendirme").

  G = F1 + ψU, Z = a·G − b (Önerme 1); Denklem (1) ile eşitliği test edilir.
  W_k = D_{v(k)} − t_k (bekleme), L_k = A_{v(k)} (teslim süresi); raporlama pozisyon bazlıdır.
  Adım cezası c_k = a·(ΔG_k − A_1) ≥ 0; Σ_k c_k = Z(π) + a·ψ·⌈|N|/κ⌉.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cizelge import cikislar
from .sevkiyat import Plan, onek_izleyici, sevkiyat_plani


@dataclass(frozen=True)
class Cozum:
    """Tam çözümlenmiş çözüm."""
    pi: tuple          # π (0 tabanlı sipariş indisleri)
    politika: str      # "FFFAVA" | "ODP"
    rho: float
    t: tuple           # t_k, pozisyon sırasıyla
    plan: Plan
    F1: float
    U: int
    F2: float
    G: float
    Z: float
    Cmax: float
    toplamC: float     # Σ_k t_k
    W: tuple           # W_k
    L: tuple           # L_k

    @property
    def yukler(self):
        return self.plan.yuk

    @property
    def araclar(self):
        return self.plan.arac

    @property
    def sefer(self):
        return self.plan.sefer()


def coz(ornek, mod, pi, politika: str) -> Cozum:
    """Çözümle(π, politika, ρ): yarı-aktif çizelge + FFFAVA ya da ODP planı + Z."""
    t = cikislar(ornek, pi)
    plan = sevkiyat_plani(t, ornek.D, ornek.A, ornek.kappa, mod.psi, politika)
    sefer = plan.sefer()
    W = tuple(ornek.D[v] - tk for v, tk in zip(sefer, t))
    L = tuple(ornek.A[v] for v in sefer)
    return Cozum(pi=tuple(pi), politika=politika, rho=mod.rho, t=tuple(t), plan=plan,
                 F1=plan.F1, U=plan.U, F2=ornek.c * plan.U, G=plan.G, Z=mod.Z(plan.G),
                 Cmax=t[-1], toplamC=sum(t), W=W, L=L)


def izleyici(ornek, mod, politika: str):
    """Örnek ve mod için artımlı sevkiyat izleyicisi (OnekODP ya da OnekFFFAVA)."""
    return onek_izleyici(ornek.D, ornek.A, ornek.kappa, mod.psi, politika)


def adim_cezasi(ornek, mod, dG: float) -> float:
    """c_k = a·(ΔG_k − A_1) = (ω/R1)·(ΔG_k − A_1) ≥ 0 (Q-öğrenme adım cezası)."""
    return mod.a * (dG - ornek.A[0])
