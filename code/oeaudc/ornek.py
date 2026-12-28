# -*- coding: utf-8 -*-
"""Problem örneği, operasyonel mod ve örnek üretimi.

Bölüm 3 v5 eşlemesi
-------------------
  Ornek.Chat ............ Ĉ (Bölüm 3.1; makespan üst sınırı, "üretim ufku")
  Ornek.F1alt/F1ust ..... Denklem (2)
  Ornek.F2alt/F2ust ..... Denklem (3), h = min{|N|, |V|}
  Ornek.Ubar ............ Ū = F̄2/c
  Ornek.mod(ρ) .......... Denklem (4): ψ = ρκĈ, ω = cR1/(cR1 + ψR2);
                          Önerme 1: a = c/(cR1 + ψR2), b = a(F̲1 + ψF̲2/c)
  Ornek.Z_denklem1 ...... Denklem (1)
  kalkis_takvimi ........ deney tasarımı (Bölüm 5): H, Δ = (H − E)/n, taşma seferleri
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .ortak import stable_seed, tavan_bol


# ----------------------------------------------------------------------------
# Kapalı form büyüklükler
# ----------------------------------------------------------------------------
def c_sapka(P) -> float:
    """Ĉ = Σ_i max_m P_{i,m} + Σ_{m=2}^{|M|} max_i P_{i,m} (Bölüm 3.1).

    Öğrenmesiz hatta her permütasyonun makespan'i için üst sınırdır; α ≤ 0
    olduğundan öğrenmeli her çizelge için de geçerlidir. Metinde "üretim ufku"."""
    N, M = len(P), len(P[0])
    return (sum(max(row) for row in P)
            + sum(max(P[i][m] for i in range(N)) for m in range(1, M)))


def ufuk_H(P) -> float:
    """Tarife açıklığı H = min{Ĉ − 1, max_m Σ_i P_{i,m} + Σ_{m=2}^{|M|} max_i P_{i,m}}.

    İlk terim darboğaz makinesinin toplam yükü, ikincisi makine geçişleridir.
    Algoritmadan ve öğrenme indeksinden bağımsızdır (kullanıcı kararı, 2026-12-17)."""
    N, M = len(P), len(P[0])
    darbogaz = max(sum(P[i][m] for i in range(N)) for m in range(M))
    gecis = sum(max(P[i][m] for i in range(N)) for m in range(1, M))
    return min(c_sapka(P) - 1, darbogaz + gecis)


def kalkis_takvimi(P, n: int, yontem: str = "D"):
    """Sabit kalkış takvimi D_1 < D_2 < … (deney tasarımı).

    yontem = "D" (karar):  E = min_i P_i, H = ufuk_H(P), Δ = (H − E)/n.
        D_v = E + ⌈v·Δ⌉, v = 1, 2, … ; kalkışlar aynı aralıkla D ≥ Ĉ olana dek sürer.
        İlk n kalkış [E, H] içindeki düzenli seferlerdir (D_n = H ≤ Ĉ − 1); sonrakiler
        taşma seferleridir. Tek bir kapanış seferi ve uçurum yoktur; |V| ≥ n + 1.
    yontem = "esit_Chat" (eski formül, yalnız karşılaştırma için):
        D_v = E + ⌈v·(Ĉ − E)/n⌉, v = 1..n; D_n = Ĉ.

    Tavan tam (kesirli) aritmetikle alınır; tamsayı P için kalkışlar tamsayıdır."""
    if n < 1:
        raise ValueError("Düzenli sefer sayısı n ≥ 1 olmalıdır.")
    Chat = c_sapka(P)
    E = min(sum(row) for row in P)
    if yontem == "D":
        H = ufuk_H(P)
        if not H > E:
            raise ValueError(f"Tarife açıklığı boş: H = {H} ≤ E = {E}.")
        aralik = Fraction(H) - Fraction(E)
        D = []
        v = 1
        while True:
            d = E + math.ceil(v * aralik / n)
            D.append(d)
            if d >= Chat:
                break
            v += 1
        return tuple(D)
    if yontem == "esit_Chat":
        aralik = Fraction(Chat) - Fraction(E)
        return tuple(E + math.ceil(v * aralik / n) for v in range(1, n + 1))
    raise ValueError(f"Bilinmeyen takvim yöntemi: {yontem}")


# ----------------------------------------------------------------------------
# Operasyonel mod
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Mod:
    """Bir örnekte ρ düzeyinin türettiği büyüklükler (Denklem 4, Önerme 1).

    Z = ω(F1 − F̲1)/R1 + (1 − ω)(F2 − F̲2)/R2 = a·(F1 + ψU) − b = a·G − b."""
    rho: float
    psi: float
    omega: float
    a: float
    b: float

    def Z(self, G: float) -> float:
        """Önerme 1: Z = a·G − b, G = F1 + ψU."""
        return self.a * G - self.b


# Operasyonel mod düzeyleri (ön denemede seçildi, onaylandı 2026-12-19)
MOD_RHO = {"acil": 0.04, "mevsimsel": 0.1, "duzenli": 0.3}


# ----------------------------------------------------------------------------
# Problem örneği
# ----------------------------------------------------------------------------
class Ornek:
    """ÖE-AÜDÇ örneği (Bölüm 3.1 notasyonu). Kod indisleri 0 tabanlıdır.

    Parametreler: P (|N|×|M| baz süreler), β, D (kalkışlar), τ (ulaşım süreleri;
    sayı ya da sefer başına dizi), κ (kapasite), c (araç maliyeti).
    n_duzenli ve H yalnız raporlama içindir (deney tasarımındaki düzenli sefer
    sayısı ve tarife açıklığı)."""

    def __init__(self, ad, P, beta, D, tau, kappa, c, n_duzenli=None, H=None):
        self.ad = str(ad)
        self.P = tuple(tuple(row) for row in P)
        self.N, self.M, self.V = len(self.P), len(self.P[0]), len(D)
        self.beta = float(beta)
        if not (0.0 < self.beta <= 1.0):
            raise ValueError("β ∈ (0, 1] olmalıdır.")
        self.alpha = math.log2(self.beta)                              # α = log2 β ≤ 0
        self.fac = tuple((k + 1) ** self.alpha for k in range(self.N))  # k^α, k 1 tabanlı
        self.D = tuple(D)
        if isinstance(tau, (int, float)):
            tau = (tau,) * self.V
        self.tau = tuple(tau)
        if len(self.tau) != self.V:
            raise ValueError("τ uzunluğu |V| olmalıdır.")
        self.A = tuple(d + t for d, t in zip(self.D, self.tau))      # A_v = D_v + τ_v
        if int(kappa) != kappa:
            raise ValueError("κ tamsayı olmalıdır.")
        self.kappa = int(kappa)
        self.c = c
        self.Ptop = tuple(sum(row) for row in self.P)                 # P_i = Σ_m P_{i,m}
        self.Chat = c_sapka(self.P)                                    # Ĉ
        self.E = min(self.Ptop)
        self.n_duzenli = n_duzenli
        self.H = H
        N, V, kap = self.N, self.V, self.kappa
        self.h = min(N, V)
        # Denklem (2)
        self.F1alt = N * self.A[0]
        self.F1ust = N * self.A[-1]
        # Denklem (3)
        self.U_alt = tavan_bol(N, kap)                                 # ⌈|N|/κ⌉
        self.Ubar = self.h + (N - self.h) // kap                       # Ū = F̄2/c
        self.F2alt = c * self.U_alt
        self.F2ust = c * self.Ubar
        self.R1 = self.F1ust - self.F1alt
        self.R2 = self.F2ust - self.F2alt
        self._denetle()

    def _denetle(self):
        """Model koşulları (Bölüm 3.1): |N| ≥ 2, |M| ≥ 2, |V| ≥ 3, κ ≥ 2, D_|V| ≥ Ĉ;
        P > 0, τ ≥ 0, c > 0, D ve A kesin artan."""
        if self.N < 2 or self.M < 2 or self.V < 3:
            raise ValueError("|N| ≥ 2, |M| ≥ 2 ve |V| ≥ 3 olmalıdır.")
        if self.kappa < 2:
            raise ValueError("κ ≥ 2 olmalıdır.")
        if not self.c > 0:
            raise ValueError("c > 0 olmalıdır.")
        if any(len(row) != self.M for row in self.P):
            raise ValueError("P dikdörtgen bir matris olmalıdır.")
        if any(not p > 0 for row in self.P for p in row):
            raise ValueError("Baz işlem süreleri pozitif olmalıdır.")
        if any(t < 0 for t in self.tau):
            raise ValueError("Ulaşım süreleri negatif olamaz.")
        if any(b <= a for a, b in zip(self.D, self.D[1:])):
            raise ValueError("Kalkışlar kesin artan olmalıdır: D_1 < … < D_|V|.")
        if any(b <= a for a, b in zip(self.A, self.A[1:])):
            raise ValueError("Varışlar kesin artan olmalıdır: A_1 < … < A_|V|.")
        if self.D[-1] < self.Chat:
            raise ValueError(f"D_|V| = {self.D[-1]} < Ĉ = {self.Chat}: olurluluk güvencesi yok.")
        if not (self.R1 > 0 and self.R2 > 0):
            raise ValueError("Normalizasyon aralıkları R1 ve R2 pozitif olmalıdır.")

    # ------------------------------------------------------------------
    def mod(self, rho: float) -> Mod:
        """Denklem (4) ve Önerme 1'in sabitleri."""
        if rho < 0:
            raise ValueError("ρ ≥ 0 olmalıdır.")
        psi = rho * self.kappa * self.Chat
        payda = self.c * self.R1 + psi * self.R2
        a = self.c / payda
        return Mod(rho=float(rho), psi=float(psi), omega=self.c * self.R1 / payda, a=a,
                   b=a * (self.F1alt + psi * self.F2alt / self.c))

    def Z_denklem1(self, mod: Mod, F1: float, U: int) -> float:
        """Denklem (1): Z = ω(F1 − F̲1)/R1 + (1 − ω)(F2 − F̲2)/R2, F2 = cU."""
        return (mod.omega * (F1 - self.F1alt) / self.R1
                + (1.0 - mod.omega) * (self.c * U - self.F2alt) / self.R2)

    def alfa_esi(self) -> "Ornek":
        """Öğrenme etkisi bulunmayan eş (β = 1): RQ2'nin eşleştirilmiş karşılaştırması."""
        return Ornek(self.ad + "-a0", self.P, 1.0, self.D, self.tau, self.kappa, self.c,
                     n_duzenli=self.n_duzenli, H=self.H)

    def ozet(self) -> dict:
        """Raporlama için örnek parametreleri."""
        return dict(ornek=self.ad, N=self.N, M=self.M, V=self.V, n_duzenli=self.n_duzenli,
                    tasma=(None if self.n_duzenli is None else self.V - self.n_duzenli),
                    beta=self.beta, alpha=self.alpha, kappa=self.kappa, c=self.c,
                    Chat=self.Chat, H=self.H, E=self.E,
                    H_Chat=(None if self.H is None else self.H / self.Chat),
                    D="-".join(f"{d:g}" for d in self.D), A="-".join(f"{a:g}" for a in self.A),
                    F1alt=self.F1alt, F1ust=self.F1ust, F2alt=self.F2alt, F2ust=self.F2ust,
                    R1=self.R1, R2=self.R2, Ubar=self.Ubar)

    def __repr__(self):
        return (f"Ornek({self.ad!r}, N={self.N}, M={self.M}, V={self.V}, β={self.beta}, "
                f"κ={self.kappa}, Ĉ={self.Chat})")


# ----------------------------------------------------------------------------
# Örnek üretimi (deney tasarımı)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Tasarim:
    """Tam faktöriyel tasarım ve sabit parametreler.

    Faktörler: |N|, |M|, β ve tarife sıklığı n (H içindeki düzenli sefer sayısı).
    Varsayılan düzeyler tam deneyin düzeyleridir (onaylandı 2026-12-19).
    Aynı (|N|, |M|, tekrar) için P ortaktır; β ve n aynı P üzerinde değişir
    (ortak rastgele sayılar). Kalibrasyon örnekleri farklı etiket ("KAL") kullanır."""
    N: tuple = (10, 20, 40)
    M: tuple = (3, 5, 10)
    beta: tuple = (1.00, 0.95, 0.90)
    n_sefer: tuple = (3, 6, 9)
    tekrar: int = 3
    p_alt: int = 1
    p_ust: int = 99
    tau: int = 60
    c: int = 500
    kapasite_bolen: int = 5
    etiket: str = "DENEY"
    takvim: str = "D"

    def kapasite(self, N: int) -> int:
        """κ = max(2, ⌊N/bölen + 1/2⌋) (yarım yukarı yuvarlama)."""
        return max(2, math.floor(N / self.kapasite_bolen + 0.5))


# MILP doğrulama örnekleri (onaylandı 2026-12-19): κ = ⌊|N|/2 + 1/2⌋. Ana deneyin |N|/5 kuralı küçük
# örneklerde κ = 2 verir ve kesin cepheyi çoğunlukla 1–2 noktaya indirir.
MILP_TASARIM = Tasarim(N=(5, 7, 10), M=(3,), beta=(1.00, 0.90), n_sefer=(3, 6), tekrar=2, kapasite_bolen=2,
                       etiket="MILP")


@lru_cache(maxsize=None)
def taban_sureler(etiket: str, N: int, M: int, tekrar: int, p_alt: int, p_ust: int):
    """P_{i,m} ~ U{p_alt, …, p_ust}, tohum CRC-32(etiket, "P", N, M, tekrar)."""
    rng = random.Random(stable_seed(etiket, "P", N, M, tekrar))
    return tuple(tuple(rng.randint(p_alt, p_ust) for _ in range(M)) for _ in range(N))


def ornek_uret(tasarim: Tasarim, N: int, M: int, tekrar: int, beta: float, n: int) -> Ornek:
    """Tasarımın bir hücresinden örnek üretir."""
    P = taban_sureler(tasarim.etiket, N, M, tekrar, tasarim.p_alt, tasarim.p_ust)
    D = kalkis_takvimi(P, n, tasarim.takvim)
    H = ufuk_H(P) if tasarim.takvim == "D" else c_sapka(P)
    ad = f"{tasarim.etiket}-N{N}-M{M}-r{tekrar}-b{beta:.2f}-n{n}"
    return Ornek(ad, P, beta, D, tasarim.tau, tasarim.kapasite(N), tasarim.c,
                 n_duzenli=n, H=H)


def tasarim_hucreleri(tasarim: Tasarim):
    """(N, M, tekrar, β, n) hücreleri, belirlenimci sırayla."""
    for N in tasarim.N:
        for M in tasarim.M:
            for r in range(1, tasarim.tekrar + 1):
                for beta in tasarim.beta:
                    for n in tasarim.n_sefer:
                        yield N, M, r, beta, n
