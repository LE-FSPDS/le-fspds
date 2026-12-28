# -*- coding: utf-8 -*-
"""Kural tabanlı tablo Q-öğrenme: parametreler, durum, eğitim çizelgesi ve ajan.

Durum (18 = 3×3×2), hatta alınmış siparişlerin son makineden öngörülen çıkışlarından ve
AKTİF sevkiyat planından okunur; karar anının saatine bakılmaz:
  aşama    v0 = min{v : D_v ≥ t_son}: erken (v0 ≤ ⌈T/3⌉), orta (v0 ≤ ⌈2T/3⌉), geç; taban T ya
           |V| (bütün seferler) ya da n (H içindeki düzenli seferler); ön denemede sınanır
  pay      s = (D_{v0} − t_son)/(D_{v0} − D_{v0−1}), D_0 = 0: bol (> 2/3), orta (> 1/3), az
  doluluk  aktif plandaki v0 yükü κ'nın katı ise (0 dahil) dolu, değilse kısmi
  indis    6·aşama + 2·pay + doluluk
Eylem: K1–K8 (kurallar.py).
Ceza: c_k = a(ΔG_k − A_1) ≥ 0; Σ_k c_k = Z(π) + aψ⌈|N|/κ⌉.
Güncelleme (en küçükleme):
  Q(s_k,a_k) ← Q(s_k,a_k) + η_e [c_k + γ min_a Q(s_{k+1},a) − Q(s_k,a_k)]; k = |N|'de gelecek terimi 0.
γ < 1 iken Q, Z'yi değil indirgenmiş ceza toplamını kestirir.

Varsayılan değerler ön denemede seçildi ve onaylandı (2026-12-19)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .cekirdek import BOLTZMANN, DURUM_SAYISI, KURAL_SAYISI, RASTGELE


@dataclass(frozen=True)
class QLParametre:
    gamma: float = 0.8          # γ; ön denemede {0.8, 0.9, 0.95, 1.0} arasından
    eta_max: float = 0.5        # η_e turlar boyunca η_max'tan η_min'e doğrusal azalır
    eta_min: float = 0.01
    p_rand: float = 0.1         # ilk p_rand payı turda düzgün rastgele kural
    tau_kat: float = 1.0        # τ_0 = tau_kat · rastgele evredeki ortalama c_k
    tau_oran: float = 0.01      # τ_son = tau_oran · τ_0; τ_e geometrik azalır
    asama_tabani: str = "V"     # takvim aşamasının tabanı: "V" (|V|) ya da "n" (düzenli sefer sayısı)

    def taban(self, ornek) -> int:
        return asama_taban_degeri(ornek, self.asama_tabani)


def asama_taban_degeri(ornek, tanim: str) -> int:
    if tanim == "V":
        return ornek.V
    if tanim == "n":
        if ornek.n_duzenli is None:
            raise ValueError("asama_tabani='n' için örneğin düzenli sefer sayısı (n_duzenli) gerekir.")
        return int(ornek.n_duzenli)
    raise ValueError(f"Bilinmeyen aşama tabanı: {tanim}")


ASAMALAR = ("erken", "orta", "geç")
PAYLAR = ("bol", "orta", "az")
DOLULUKLAR = ("dolu", "kısmi")


def durum_adi(s: int) -> str:
    return f"{ASAMALAR[s // 6]}/{PAYLAR[(s % 6) // 2]}/{DOLULUKLAR[s % 2]}"


def durum_ref(ornek, iz, t_son: float, taban: int = None) -> int:
    """Durum indisi (okunabilir referans; hızlı karşılığı cekirdek.durum_no). `iz`, önekin
    artımlı sevkiyat izleyicisidir (OnekODP ya da OnekFFFAVA); boş önekte t_son = 0."""
    T, v0 = (ornek.V if taban is None else taban), iz.v0
    if v0 <= math.ceil(T / 3):
        asama = 0
    elif v0 <= math.ceil(2 * T / 3):
        asama = 1
    else:
        asama = 2
    ust = ornek.D[v0 - 1]
    alt = ornek.D[v0 - 2] if v0 > 1 else 0.0
    s = (ust - t_son) / (ust - alt)
    pay = 0 if s > 2.0 / 3.0 else (1 if s > 1.0 / 3.0 else 2)
    return 6 * asama + 2 * pay + (1 if iz.son_parti % ornek.kappa != 0 else 0)


def eta_cizelgesi(E: int, par: QLParametre):
    """η_e = η_max − (η_max − η_min)(e − 1)/(E − 1), e = 1..E."""
    return np.linspace(par.eta_max, par.eta_min, E) if E > 1 else np.full(E, par.eta_max)


def tau_cizelgesi(E: int, tau0: float, par: QLParametre):
    """τ_e = τ_0 (τ_son/τ_0)^{(e−1)/(E−1)}, e = 1..E (Boltzmann turları)."""
    if E <= 1:
        return np.full(E, tau0)
    return tau0 * par.tau_oran ** (np.arange(E) / (E - 1))


class Ajan:
    """Q-tablosu ve teşhis sayaçları. Her çalıştırma (örnek, mod, politika, tohum) sıfırdan
    öğrenir; örnekler arasında aktarım yoktur."""

    def __init__(self, par: QLParametre):
        self.par = par
        self.Q = np.zeros((DURUM_SAYISI, KURAL_SAYISI))
        self.tau0 = None
        self.sayac = {RASTGELE: np.zeros((DURUM_SAYISI, KURAL_SAYISI), dtype=np.int64),
                      BOLTZMANN: np.zeros((DURUM_SAYISI, KURAL_SAYISI), dtype=np.int64)}

    @property
    def tau_son(self) -> float:
        if self.tau0 is None:
            raise RuntimeError("Ajan eğitilmedi: τ_0, eğitimin rastgele evresinde belirlenir.")
        return self.tau0 * self.par.tau_oran

    def say(self, kip: int, durum, eylem):
        """(durum, kural) seçim sıklıkları; teşhis ve Bölüm 5 yorumu için."""
        n = DURUM_SAYISI * KURAL_SAYISI
        self.sayac[kip] += np.bincount((durum * KURAL_SAYISI + eylem).ravel(),
                                       minlength=n).reshape(DURUM_SAYISI, KURAL_SAYISI)

    def egit(self, kosucu, E: int):
        """E turluk eğitim: önce ⌊p_rand·E⌋ (en az 1) rastgele, sonra Boltzmann turları.
        Her tur bir değerlendirmedir. Rastgele evre τ_0'ın ölçeğini de verir."""
        if E < 1:
            return
        par = self.par
        Er = min(E, max(1, int(math.floor(par.p_rand * E))))
        eta = eta_cizelgesi(E, par)
        toplam = kosucu.kos(Er, RASTGELE, ajan=self, eta=eta[:Er])
        self.tau0 = par.tau_kat * toplam / (Er * kosucu.veri.N)
        Eb = E - Er
        if Eb > 0:
            kosucu.kos(Eb, BOLTZMANN, ajan=self, eta=eta[Er:], tau=tau_cizelgesi(Eb, self.tau0, par))

    def acgozlu_tur(self, kosucu) -> float:
        """Teşhis: öğrenilen politikanın (her durumda argmin Q) tek turunun Z'si. Bütçe, süre,
        arşiv ve en iyi kaydının dışındadır; SIM-S'in en iyi sabit kuralıyla karşılaştırılır."""
        return kosucu.tek_tur(self.Q, self.par.taban(kosucu.veri.ornek))

    def ozet(self) -> dict:
        ziyaret = self.sayac[RASTGELE].sum(axis=1) + self.sayac[BOLTZMANN].sum(axis=1)
        return dict(Q=self.Q.copy(), tau0=self.tau0,
                    argmin_kural=[int(np.argmin(self.Q[s])) if ziyaret[s] else None
                                  for s in range(DURUM_SAYISI)],
                    ziyaret=ziyaret, sayac_rastgele=self.sayac[RASTGELE].copy(),
                    sayac_boltzmann=self.sayac[BOLTZMANN].copy())
