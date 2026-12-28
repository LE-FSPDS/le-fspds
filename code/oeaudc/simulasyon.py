# -*- coding: utf-8 -*-
"""Kesikli olay simülasyonu (DES) çerçevesi ve simülasyon yöntemleri SIM-S, SIM-R, SIM-QL.

İki yürütme vardır ve testlerde birebir aynı sonucu verirler:
  olay_benzetimi ... olay kuyruklu (heapq) motor. Olaylar: makinede işlem bitişi, sevkiyat
                     alanına varış (son makine bitişi) ve sefer kalkışı. Karar anı, ilk
                     makinenin boşaldığı andır. Okunabilir referanstır; sayısal örnekteki
                     izler bununla üretilir.
  SimKosucu ........ arama yöntemlerinin kullandığı hızlı yürütme (cekirdek.turlar).
                     Deterministik ortamda olay sırası önceden bilindiğinden hatta alınan her
                     siparişin |M| bitiş olayı tek geçişte üretilir; bu, yarı-aktif
                     yinelemeye denktir.

Aynı motor, TA-R ve TA-QL'nin yeniden kurmasında dondurulmuş önekten başlatılır."""

from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .amac import adim_cezasi, izleyici
from .cekirdek import (BOLTZMANN, DURUM_SAYISI, KURAL_SAYISI, RASTGELE, SABIT, Veri,
                       boltzmann_sec, turlar)
from .cizelge import son_makine_bitisi
from .kurallar import kural_sec_ref
from .ortak import tolerans
from .qogrenme import Ajan, durum_ref

PARCA = 512      # çekirdeğe bir çağrıda verilen en fazla tur (yalnız bellek/hız; sonucu etkilemez)


# ----------------------------------------------------------------------------
# Olay kuyruklu motor
# ----------------------------------------------------------------------------
@dataclass
class BenzetimSonucu:
    pi: list            # üretim sırası
    C: list             # C[k][m], olay anlarından
    t: list             # sevkiyat alanına varış anları (= C[k][|M|−1])
    sefer: list         # v(k), 0 tabanlı
    yuk: list           # n_v
    arac: list          # U_v = ⌈n_v/κ⌉
    W: list             # W_k = D_{v(k)} − t_k
    olaylar: list       # (zaman, açıklama)


def olay_benzetimi(ornek, karar, plan=None) -> BenzetimSonucu:
    """Hattı ve sevkiyat alanını olay olay yürütür.

    karar(k, hazir) → i: ilk makine boşaldığında (k. pozisyon, 0 tabanlı) hatta alınacak
    sipariş; `hazir`, hattaki siparişlerin öngörülen makine boşalma anlarıdır.
    plan = None ise her kalkışta alandaki bütün hazır siparişler yüklenir (FFFAVA); plan
    verilirse v seferine plan.yuk[v] sipariş, çıkış sırasıyla yüklenir (ODP)."""
    N, M, V = ornek.N, ornek.M, ornek.V
    BITIS, KALKIS = 0, 1                 # aynı anda önce bitişler işlenir: t_k = D_v yetişir
    kuyruk_no = itertools.count()
    olay = []
    for v, d in enumerate(ornek.D):
        heapq.heappush(olay, (d + tolerans(d, d), KALKIS, next(kuyruk_no), v, None))
    mesgul = [False] * M
    ara_stok = [deque() for _ in range(M)]
    hazir = [0.0] * M
    pi, t, alan, gunluk = [], [], deque(), []
    C = [[None] * M for _ in range(N)]
    sefer, yuk = [None] * N, [0] * V

    def basla(m, k, simdi):
        mesgul[m] = True
        bitis = simdi + ornek.P[pi[k]][m] * ornek.fac[k]
        heapq.heappush(olay, (bitis, BITIS, next(kuyruk_no), m, k))

    def karar_ani(simdi):
        k = len(pi)
        if k == N:
            return
        i = karar(k, tuple(hazir))
        if i in pi:
            raise ValueError("Sipariş zaten hatta.")
        pi.append(i)
        c = 0.0
        for m in range(M):               # öngörülen bitişler (yarı-aktif yineleme)
            c = max(hazir[m], c) + ornek.P[i][m] * ornek.fac[k]
            hazir[m] = c
        gunluk.append((simdi, f"karar: {k + 1}. pozisyon → sipariş {i + 1}"))
        basla(0, k, simdi)

    karar_ani(0.0)
    while olay:
        zaman, tur, _, x, k = heapq.heappop(olay)
        if tur == BITIS:
            m = x
            C[k][m] = zaman
            mesgul[m] = False
            gunluk.append((zaman, f"bitiş: makine {m + 1}, sipariş {pi[k] + 1}"))
            if m == 0:
                karar_ani(zaman)
            elif ara_stok[m]:
                basla(m, ara_stok[m].popleft(), zaman)
            if m + 1 == M:
                t.append(zaman)
                alan.append(k)
            elif mesgul[m + 1] or ara_stok[m + 1]:
                ara_stok[m + 1].append(k)
            else:
                basla(m + 1, k, zaman)
        else:
            v = x
            n = len(alan) if plan is None else plan.yuk[v]
            if n > len(alan):
                raise RuntimeError("Plan hazır olmayan siparişi yüklüyor.")
            for _ in range(n):
                sefer[alan.popleft()] = v
            yuk[v] = n
            if n:
                gunluk.append((ornek.D[v], f"kalkış: sefer {v + 1}, yük {n}"))
    if alan or len(t) != N:
        raise RuntimeError("Sevk edilmeyen sipariş kaldı.")
    return BenzetimSonucu(pi, C, t, sefer, yuk, [-(-n // ornek.kappa) for n in yuk],
                          [ornek.D[v] - tk for v, tk in zip(sefer, t)], gunluk)


def referans_tur(ornek, mod, politika, kip, u, Q=None, sabit=0, tau=0.0, eta=0.0, gamma=0.0,
                 ogren=False, onek=(), taban=None):
    """Bir simülasyon turunun okunabilir referansı: olay motoru + K1–K8 + durum + ceza + Q.
    u[k], k. pozisyondaki düzgün sayıdır. Q (liste ya da dizi) ogren ise yerinde güncellenir.
    Döndürür: (BenzetimSonucu, adım kayıtları, izleyici). BenzetimSonucu'nun sevkiyatı FFFAVA
    yürütmesidir; aktif politikanın planı izleyici.plan()'dan okunur."""
    iz = izleyici(ornek, mod, politika)
    alinan, kayit = set(), []
    son = {"t": 0.0}

    def karar(k, hazir):
        if k < len(onek):
            i = onek[k]
        else:
            s = durum_ref(ornek, iz, son["t"], taban)
            if kip == SABIT:
                ku = sabit
            elif kip == RASTGELE:
                ku = min(int(KURAL_SAYISI * u[k]), KURAL_SAYISI - 1)
            else:
                ku = boltzmann_sec(np.array(Q[s], dtype=float), tau, u[k])
            i = kural_sec_ref(ku, ornek, set(range(ornek.N)) - alinan, k, hazir)
        alinan.add(i)
        son["t"] = son_makine_bitisi(ornek, hazir, i, k)
        c = adim_cezasi(ornek, mod, iz.ekle(son["t"]))
        if k >= len(onek):
            gelecek = 0.0
            if k + 1 < ornek.N and Q is not None:
                gelecek = gamma * min(Q[durum_ref(ornek, iz, son["t"], taban)])
            eski = None if Q is None else float(Q[s][ku])
            if ogren:
                Q[s][ku] = Q[s][ku] + eta * (c + gelecek - Q[s][ku])
            kayit.append(dict(k=k, durum=s, kural=ku, siparis=i, t=son["t"], ceza=c,
                              gelecek=gelecek, Q_eski=eski,
                              Q_yeni=None if Q is None else float(Q[s][ku])))
        return i

    sonuc = olay_benzetimi(ornek, karar)
    return sonuc, kayit, iz


# ----------------------------------------------------------------------------
# Hızlı yürütme
# ----------------------------------------------------------------------------
@dataclass
class Turlar:
    """Son çağrıdaki turların sonuçları (yalnız küçük E için saklanır)."""
    pi: np.ndarray
    F1: np.ndarray
    U: np.ndarray
    Z: np.ndarray
    sumT: np.ndarray


class SimKosucu:
    """Simülasyon turlarını yürütür; bütçeyi, arşivi ve en iyi çözüm kaydını günceller."""

    def __init__(self, veri: Veri, rs, butce, kayit, arsiv):
        self.veri, self.rs, self.butce, self.kayit, self.arsiv = veri, rs, butce, kayit, arsiv
        self.son = None

    def kos(self, E: int, kip: int, ajan: Ajan = None, eta=None, tau=None, sabit=None,
            onek=None, j0: int = 0) -> float:
        """E tur; ajan verilirse Q güncellenir. Döndürür: adım cezalarının toplamı."""
        v, N = self.veri, self.veri.N
        Q = ajan.Q if ajan is not None else np.zeros((DURUM_SAYISI, KURAL_SAYISI))
        gamma = ajan.par.gamma if ajan is not None else 0.0
        taban = ajan.par.taban(v.ornek) if ajan is not None else v.V
        eta = np.zeros(E) if eta is None else np.asarray(eta, dtype=float)
        tau = np.zeros(E) if tau is None else np.asarray(tau, dtype=float)
        sabit = np.zeros(E, dtype=np.int64) if sabit is None else np.asarray(sabit, dtype=np.int64)
        onek = np.zeros(N, dtype=np.int64) if onek is None else np.asarray(onek, dtype=np.int64)
        tur_cezasi = []
        for bas in range(0, E, PARCA):
            n = min(PARCA, E - bas)
            dilim = slice(bas, bas + n)
            u = np.zeros((n, N)) if kip == SABIT else self.rs.random_sample((n, N))
            pi = np.empty((n, N), dtype=np.int64)
            F1, U, sumT = np.empty(n), np.empty(n, dtype=np.int64), np.empty(n)
            durum = np.zeros((n, N), dtype=np.int64)
            eylem = np.zeros((n, N), dtype=np.int64)
            ceza = np.zeros((n, N))
            turlar(v.P, v.fac, v.D, v.A, v.kappa, v.psi, v.a, v.pol, v.Ptop, v.S, taban, onek, j0,
                   np.full(n, kip, dtype=np.int64), sabit[dilim], u, Q, ajan is not None,
                   eta[dilim], tau[dilim], gamma, self.arsiv, pi, F1, U, sumT, durum, eylem, ceza)
            Z = v.Z(F1, U)
            ilk = 0
            if self.butce is not None:
                ilk = self.butce.harcanan
                self.butce.harca(n)
            self.kayit.toplu(Z, pi, ilk)
            if ajan is not None:
                ajan.say(kip, durum[:, j0:], eylem[:, j0:])
            tur_cezasi += ceza[:, j0:].sum(axis=1).tolist()
            self.son = Turlar(pi, F1, U, Z, sumT)
        return math.fsum(tur_cezasi)            # parça boyundan bağımsız

    def tek_tur(self, Q, taban: int) -> float:
        """Açgözlü tur (τ = 0, öğrenme yok, u = 0: eşitlikte küçük kural no); hiçbir kaydı değiştirmez."""
        v, N = self.veri, self.veri.N
        F1, U = np.empty(1), np.empty(1, dtype=np.int64)
        turlar(v.P, v.fac, v.D, v.A, v.kappa, v.psi, v.a, v.pol, v.Ptop, v.S, taban,
               np.zeros(N, dtype=np.int64), 0, np.full(1, BOLTZMANN, dtype=np.int64),
               np.zeros(1, dtype=np.int64), np.zeros((1, N)), Q, False, np.zeros(1), np.zeros(1), 0.0,
               v.yeni_arsiv(), np.empty((1, N), dtype=np.int64), F1, U, np.empty(1),
               np.zeros((1, N), dtype=np.int64), np.zeros((1, N), dtype=np.int64), np.zeros((1, N)))
        return float(v.Z(F1[0], U[0]))


def sim_s(kosucu: SimKosucu):
    """SIM-S: sekiz kuralın her biri tek başına, bütün tur boyunca; en iyisi sonradan seçilir.
    8 değerlendirme, bütçe dışı. Döndürür: kural başına Z."""
    kosucu.kos(KURAL_SAYISI, SABIT, sabit=np.arange(KURAL_SAYISI))
    return [float(z) for z in kosucu.son.Z]


def sim_r(kosucu: SimKosucu):
    """SIM-R: B tur, her adımda düzgün rastgele kural."""
    kosucu.kos(kosucu.butce.kalan, RASTGELE)


def sim_ql(kosucu: SimKosucu, ajan: Ajan):
    """SIM-QL: B tur boyunca Q-tablosu eğitilir; en iyi çizelge raporlanır."""
    ajan.egit(kosucu, kosucu.butce.kalan)
