# -*- coding: utf-8 -*-
"""Tabu Arama (TA) ve durgunlukta yeniden kurmalı sürümleri (TA-R, TA-QL).

Çekirdek (üç sürümde aynı):
  - Başlangıç FIFO. Her iterasyonda q = 0.5 olasılıkla takas SW(k1, k2), aksi hâlde araya
    ekleme IN(k1 → k2); aday listesi N_cand hamlelik yinelemesiz örneklemdir.
  - Tabu matrisi T[i][k]: seçilen hamlenin kayıt ikilileri için T = h + θ. Aday, kontrol
    ikililerinden birinde T ≥ h ise tabudur.
      kayıt   : takas / bitişik ekleme → (π_k1, k1), (π_k2, k2); diğer ekleme → (π_k1, k1)
      kontrol : takas / bitişik ekleme → (π_k1, k2), (π_k2, k1); diğer ekleme → (π_k1, k2)
  - Aspirasyon: Z < Z* − ε. Kabul edilebilir aday yoksa kalan tabu süresi en kısa olanlar.
  - Seçim: en küçük Z (ε içinde), sonra en küçük Σt_k, sonra aday sırası. Mevcut çözüm daha
    kötü olsa da seçilen adaya geçilir.
  - Durdurma: değerlendirme sayısı tam B olunca; son aday listesi kalan bütçeye kırpılır.

TA-R / TA-QL eklentisi:
  - Ön evre: ilk ⌊p·B⌋ (p > 0 ise en az 1) değerlendirme simülasyon turudur (TA-QL: Q-öğrenme eğitimi; TA-R:
    rastgele kural). Ön evrenin en iyisi en iyi bilinen çözüm olarak saklanır; arama FIFO'dan
    başlar.
  - Z* art arda L iterasyon iyileşmezse yeniden kurma: en iyi çözümün bir sefer
    sınırına kadarki öneki dondurulur, kalan siparişler R simülasyon turunda kurallarla
    sıralanır, en iyi tur (kötü olsa da) mevcut çözüm olur; tabu matrisi sıfırlanır.
    Ajan TA hamlelerini seçmez.

TA-A (atölye odaklı TA; ardışık yaklaşımın eşit bütçeli karşılığı):
  - Aynı çekirdek, ayar, bütçe ve başlangıç; tek fark ölçüttür: Z yerine Σ_k t_k. Arama
    sırasında sevkiyat planlanmaz; bulunan sıra sonradan FFFAVA ya da ODP ile sevk edilir.
    Toleransın Z'dekiyle aynı anlamı taşıması için ölçüt Σt_k/(|N|·Ĉ) ∈ (0, 1] olarak
    ölçeklenir; bu, sıralamayı değiştirmez."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .cekirdek import (BOLTZMANN, IN_NO, RASTGELE, SW_NO, Veri, aday_sec, cizelge_doldur, deger,
                       hamle_uygula, hamleleri_degerlendir, tabu_kalan)
from .referans import fifo, plato_sec
from .sevkiyat import sevkiyat_plani


@dataclass(frozen=True)
class TAParametre:
    """Varsayılanlar ön denemede seçildi ve onaylandı (2026-12-19)."""
    aday_kat: float = 1.0       # N_cand = max(1, min(⌊aday_kat·|N| + 1/2⌋, |N|(|N|−1)/2))
    theta_bolen: float = 16.0   # θ = max(2, ⌈|N|/theta_bolen⌉)
    q: float = 0.5              # takas seçilme olasılığı
    on_pay: float = 0.1         # p: TA-R ve TA-QL ön evresinin bütçe payı
    R: int = 10                 # yeniden kurma turu sayısı
    L_kat: float = 10.0         # durgunluk eşiği L = ⌈L_kat·|N|⌉ iterasyon

    def aday_sayisi(self, N: int) -> int:
        return max(1, min(int(math.floor(self.aday_kat * N + 0.5)), N * (N - 1) // 2))

    def theta(self, N: int) -> int:
        return max(2, math.ceil(N / self.theta_bolen))

    def durgunluk(self, N: int) -> int:
        return max(1, math.ceil(self.L_kat * N))


@lru_cache(maxsize=None)
def hamleler(N: int, tur: int):
    """Bütün hamleler (k1, k2 dizileri). SW: k1 < k2, |Ω| = N(N−1)/2.
    IN: k2 ≠ k1 ve k2 ≠ k1−1, |Ω| = (N−1)² (bitişik ekleme tek yönde sayılır)."""
    if tur == SW_NO:
        c = [(a, b) for a in range(N) for b in range(a + 1, N)]
    else:
        c = [(a, b) for a in range(N) for b in range(N) if b != a and b != a - 1]
    d = np.array(c, dtype=np.int64)
    k1, k2 = d[:, 0].copy(), d[:, 1].copy()
    k1.setflags(write=False)
    k2.setflags(write=False)
    return k1, k2


def kayit_ikilileri(pi, tur: int, a: int, b: int):
    """Seçilen hamlenin tabu listesine yazılacak (sipariş, eski pozisyon) ikilileri."""
    if tur == SW_NO or b == a + 1:
        return ((pi[a], a), (pi[b], b))
    return ((pi[a], a),)


def sefer_sinirlari(plan, N: int):
    """Yeniden kurmada dondurulabilecek önek boyları: planın kullandığı (n_v > 0) ve
    1 ≤ j_v ≤ |N| − 2 koşulunu sağlayan seferlerin j_v değerleri."""
    return [plan.j[v + 1] for v in range(len(plan.yuk))
            if plan.yuk[v] > 0 and 1 <= plan.j[v + 1] <= N - 2]


class TabuArama:
    """Bir TA koşusu. kurma: None (klasik TA), RASTGELE (TA-R) ya da BOLTZMANN (TA-QL)."""

    def __init__(self, veri: Veri, par: TAParametre, rs, butce, kayit, arsiv,
                 kosucu=None, kurma=None, ajan=None, iz=None, atolye=False):
        self.veri, self.par, self.rs = veri, par, rs
        self.atolye = atolye                           # TA-A: ölçüt Σt_k, sevkiyat planlanmaz
        self.pol = -1 if atolye else veri.pol
        self.olcek = 1.0 / (veri.N * float(veri.ornek.Chat))
        if atolye and kurma is not None:
            raise ValueError("TA-A yeniden kurmasız klasik TA çekirdeğini kullanır.")
        self.butce, self.kayit, self.arsiv = butce, kayit, arsiv
        self.kosucu, self.kurma, self.ajan = kosucu, kurma, ajan
        self.iz = iz                                   # isteğe bağlı ayrıntılı kayıt (liste)
        if not 0.0 <= par.on_pay < 1.0:
            raise ValueError("on_pay ∈ [0, 1) olmalıdır.")
        if kurma == BOLTZMANN and par.on_pay == 0.0:
            raise ValueError("TA-QL ön eğitimsiz çalışmaz (on_pay > 0 olmalı): yeniden kurmanın "
                             "sıcaklığı τ_son, ön eğitimin ortalama adım cezasından belirlenir.")
        N, M = veri.N, veri.M
        self.pi = np.empty(N, dtype=np.int64)
        self.C, self.t = np.empty((N, M)), np.empty(N)
        self.T = np.zeros((N, N), dtype=np.int64)
        self.h = 0
        self.durgun = 0
        self.kurma_sayisi = 0

    # ------------------------------------------------------------------
    def olcut(self, F1, U, sumT):
        """En küçüklenen ölçüt: Z ya da (TA-A) ölçekli Σt_k."""
        return sumT * self.olcek if self.atolye else self.veri.Z(F1, U)

    def _yerlestir(self, pi):
        v = self.veri
        self.pi[:] = pi
        cizelge_doldur(v.P, v.fac, self.pi, v.N, 0, self.C, self.t)

    def on_evre(self):
        """TA-R / TA-QL: ilk ⌊p·B⌋ değerlendirme simülasyonda harcanır."""
        if self.par.on_pay == 0.0:
            return
        E = max(1, int(math.floor(self.par.on_pay * self.butce.B)))
        E = min(E, self.butce.kalan - 1)               # başlangıç çözümüne yer kalır
        if E < 1:
            return
        if self.kurma == BOLTZMANN:
            self.ajan.egit(self.kosucu, E)
        else:
            self.kosucu.kos(E, RASTGELE)

    def baslangic(self, pi0):
        """Başlangıç çözümünü değerlendirir (1 değerlendirme)."""
        v = self.veri
        self._yerlestir(pi0)
        F1, U = 0.0, 0
        if not self.atolye:
            F1, U = deger(self.t, v.N, v.D, v.A, v.kappa, v.psi, v.pol)
            self.arsiv[U] = min(self.arsiv[U], F1)
        self.butce.harca(1)
        self.kayit.dene(self.olcut(F1, U, sum(self.t.tolist())), self.pi, self.butce.harcanan)

    def iterasyon(self):
        """Bir TA iterasyonu."""
        v, N, rs = self.veri, self.veri.N, self.rs
        self.h += 1
        h = self.h
        tur = SW_NO if rs.random_sample() < self.par.q else IN_NO
        K1, K2 = hamleler(N, tur)
        n = min(self.par.aday_sayisi(N), len(K1), self.butce.kalan)
        sec = rs.choice(len(K1), size=n, replace=False)
        k1, k2 = K1[sec], K2[sec]
        turler = np.full(n, tur, dtype=np.int64)
        F1, U, sumT = np.empty(n), np.empty(n, dtype=np.int64), np.empty(n)
        hamleleri_degerlendir(v.P, v.fac, v.D, v.A, v.kappa, v.psi, self.pol, self.pi, self.C,
                              self.t, turler, k1, k2, n, F1, U, sumT, self.arsiv)
        ilk = self.butce.harcanan
        self.butce.harca(n)
        Z = self.olcut(F1, U, sumT)                    # TA-A'da Z, ölçekli Σt_k'dır
        kalan = np.empty(n, dtype=np.int64)
        tabu_kalan(self.T, h, self.pi, turler, k1, k2, n, kalan)
        j = int(aday_sec(Z, sumT, kalan, n, self.kayit.Z))
        a, b = int(k1[j]), int(k2[j])
        if self.iz is not None:
            self.iz.append(dict(h=h, tur="SW" if tur == SW_NO else "IN", pi=self.pi.tolist(),
                                k1=k1.tolist(), k2=k2.tolist(), Z=Z.tolist(), F1=F1.tolist(),
                                U=U.tolist(), sumT=sumT.tolist(), kalan=kalan.tolist(),
                                secilen=j, Zyildiz=self.kayit.Z))
        for i, k in kayit_ikilileri(self.pi, tur, a, b):
            self.T[i, k] = h + self.par.theta(N)
        yeni = np.empty(N, dtype=np.int64)
        hamle_uygula(self.pi, N, tur, a, b, yeni)
        self.pi[:] = yeni
        cizelge_doldur(v.P, v.fac, self.pi, N, min(a, b), self.C, self.t)
        # Seçilen aday, Z* iyileşiyorsa listedeki en iyi adaydır (aspirasyon)
        if self.kayit.dene(Z[j], self.pi, ilk + j + 1):
            self.durgun = 0
        else:
            self.durgun += 1

    def yeniden_kur(self):
        """Durgunlukta yeniden kurma; R turun her biri bir değerlendirmedir."""
        v, N, rs = self.veri, self.veri.N, self.rs
        o = v.ornek
        self._yerlestir(self.kayit.pi)
        plan = sevkiyat_plani(self.t.tolist(), o.D, o.A, o.kappa, v.psi, v.politika)
        sinirlar = sefer_sinirlari(plan, N)
        yedek = not sinirlar
        j0 = (int(rs.randint(1, N - 1)) if yedek           # k_c ∈ {1, …, |N|−2}
              else sinirlar[int(rs.randint(len(sinirlar)))])
        E = min(self.par.R, self.butce.kalan)
        onek = np.array(self.kayit.pi, dtype=np.int64)
        Z_once = self.kayit.Z                             # kayıt için: kurmadan önceki Z*
        if self.kurma == BOLTZMANN:
            p = self.ajan.par
            self.kosucu.kos(E, BOLTZMANN, ajan=self.ajan, eta=np.full(E, p.eta_min),
                            tau=np.full(E, self.ajan.tau_son), onek=onek, j0=j0)
        else:
            self.kosucu.kos(E, RASTGELE, onek=onek, j0=j0)
        s = self.kosucu.son
        j = plato_sec(s.Z.tolist(), s.sumT.tolist())
        if self.iz is not None:
            self.iz.append(dict(h=self.h, tur="KURMA", onek=onek[:j0].tolist(), j0=j0,
                                sinirlar=sinirlar, yedek=yedek, pi=s.pi.tolist(),
                                Z=s.Z.tolist(), secilen=j, Zyildiz=Z_once))
        self._yerlestir(s.pi[j])
        self.T[:] = 0
        self.durgun = 0
        self.kurma_sayisi += 1

    def kos(self, pi0=None):
        """Bütçe bitene kadar arama."""
        if self.kurma is not None:
            self.on_evre()
        self.baslangic(fifo(self.veri.ornek) if pi0 is None else pi0)
        N, L = self.veri.N, self.par.durgunluk(self.veri.N)
        while self.butce.kalan > 0:
            if self.kurma is not None and N >= 3 and self.durgun >= L:
                self.yeniden_kur()
            else:
                self.iterasyon()
