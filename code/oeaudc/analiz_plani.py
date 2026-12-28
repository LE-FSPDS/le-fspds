# -*- coding: utf-8 -*-
"""TAM DENEYİN ANALİZ PLANI (5. aşama). Hiçbir DENEY koşusu yapılmadan yazıldı ve donduruldu.

Bu dosyanın SHA-256 özeti, ilk koşudan önce sonuclar/deney/plan_kilidi.json'a yazılır. Koşucu
kilit olmadan çalışmaz; analiz, dosya kilitten sonra değişmişse durur. Sonuçlar görüldükten sonra
eklenen her çözümleme analiz.py'nin KEŞİF bölümünde yer alır ve çıktılarda "keşif" diye işaretlenir.

1. TASARIM
   243 DENEY örneği: |N| {10, 20, 40} × |M| {3, 5, 10} × β {1, 0.95, 0.90} × n {3, 6, 9} × 3 tekrar.
   Üç mod (ρ = 0.04, 0.1, 0.3) × iki politika (FFFAVA, ODP) × 11 yöntem. Bütçeli altı yöntemde
   5 tohum. Ayarlar ön denemede seçilip onaylandı; burada hiçbir ayar yapılmaz.

2. BİRİMLER
   hücre        : örnek × ρ × politika; bütçeli yöntemlerde 5 tohumun ortalaması tek gözlemdir.
   P matrisi    : (|N|, |M|, tekrar), 27 tane. β, n, ρ ve politika düzeyleri aynı matrisi paylaştığından
                  hücreler bağımsız değildir. Her sınama matris ortalamalarıyla da yinelenir; bir sonuç
                  ancak iki düzeyde de (Holm sonrası) anlamlıysa "desteklenen" sayılır.

3. ÖLÇÜTLER
   Z            : normalize amaç (Denklem 1).
   RDI          : 100·(Z − Z_min)/(Z_maks − Z_min). Z_min ve Z_maks, örnek × mod hücresinde BÜTÜN yöntem,
                  politika ve tohum koşularının en küçük ve en büyük Z'sidir; Z_maks = Z_min ise RDI = 0.
   sapma %      : 100·(G − G_min)/G_min, G = F1 + ψU; aynı hücre tanımı.
   en iyi oranı : koşunun, örnek × mod × politika içinde bilinen en iyi G'ye ulaşma payı.
   F1, U        : toplam teslim süresi (dk) ve araç sayısı. Farklar dk, sipariş başına dk, % ve araç
                  olarak verilir; % = 100·(X − Y)/Y, hücre bazında hesaplanıp ortalanır.
   hiperhacim   : x = (F1 − F̲1)/R1, y = (U − U̲)/(Ū − U̲); referans noktası r = (1.1, 1.1). Ölçek ve r
                  yalnız örneğin kapalı form sınırlarına bağlıdır, hiçbir yönteme bağlı değildir.
   HV açığı %   : 100·(1 − HV/HV_ref). Yöntemin cephesi, aynı politika ve tohumda üç modun arşivlerinin
                  birleşimidir. Referans cephe: büyük örneklerde bütün arşivler ∪ bütün 𝒫(π*); MILP
                  örneklerinde kesin cephe (ε-kısıt).
   yakalama     : referans cephe noktalarından yöntemin cephesinde bulunanların payı.

4. SINAMALAR
   İki yönlü eşleştirilmiş Wilcoxon işaretli sıra; |fark| ≤ 1e-9 eşitliktir ve sınamadan çıkarılır;
   etki büyüklüğü sıra çift serili r. α = 0.05. Holm düzeltmesi her AİLE içinde, hücre ve matris
   düzeyinde ayrı ayrı uygulanır. Aileler aşağıdaki sabitlerdedir: RQ1, RQ1-BİLEŞEN, RQ2, RQ3, PARETO.
   Kırılım tabloları da plandadır; Holm ailesi, (soru, kırılım etkeni, etken DÜZEYİ) üçlüsüdür. Gerekçe:
   |N| kırılımında düzey başına 9 bağımsız matris vardır ve ulaşılabilen en küçük iki yönlü p 2/2⁹ ≈ 0.0039'dur;
   bütün düzeyler tek aile olsaydı matris düzeyinde anlamlılık aritmetik olarak olanaksız olurdu.

   RQ1  Entegrasyon kazancı = TA − TA-A (aynı politika, eşit bütçe). Konsolidasyon planlamasının kazancı
        = ODP − FFFAVA. Ağırlıktan bağımsız kıyas: raporlanan sıranın sevkiyat cephesi 𝒫(π*)'nin HV
        açığı; TA'nın (ODP) o moddaki sırası ile TA-A'nın sırası, yani iki yanda da tek koşu (eşit bütçe).
   RQ2  Yöntem TA, politika ODP. β = 0.95 ve 0.90, aynı (P matrisi, n, ρ) hücresindeki β = 1 eşiyle
        eşleştirilir (takvim, ω ve ψ aynıdır). Kazanç % = 100·(Y − X)/Y, Y = β = 1 eşi. Dönüşüm oranı =
        F1'deki azalma / Σt_k'daki azalma (dk/dk). Tarife ve mod etkisi, F1 kazanç %'sinin uç düzeyler
        arasında (n = 9 ile 3; düzenli ile acil) eşleştirilmiş farkıyla sınanır.
   RQ3  Merdivenler ve çerçeve kıyası, iki politika birlikte. "SIM-QL (açgözlü)", eğitilen Q-tablosunun tek
        turudur; SIM-S ile tur sayısı açısından daha dengeli kıyastır.

5. VARYANS ANALİZİ
   Yanıt: RDI (hücre ortalaması). Yalnız SIM-R, SIM-QL, TA-R, TA-QL. Etkenler: çerçeve (SIM, TA), ql (R, QL),
   politika; 2×2×2 tam; ayrıca |N|, |M|, β, n, mod ana etkileri ve |N|, |M|, mod'un üç etkenle ikili
   etkileşimleri (ANOVA_TERIMLERI). Hücre düzeyi: OLS, tip II kareler toplamı, η² = KT/KT_toplam; metin
   tablosuna η² ≥ 0.01 olanlar girer. Matris düzeyi: aynı etkenlerin tekrarlı ölçümlü ANOVA'sı (P matrisi
   blok, |N| ve |M| bloklar arası, β ve n üzerinden ortalama). Sağlamlık: RDI'nin sıra dönüşümüyle aynı OLS.
   Not: çerçeve etkisi saf değildir; TA-R ve TA-QL bütçenin %10'unu simülasyonda harcar.

6. MILP DOĞRULAMASI
   24 örnek: |N| {5, 7, 10}, |M| = 3, β {1, 0.9}, n {3, 6}, 2 tekrar, κ = ⌊|N|/2 + 1/2⌋. Kesin optimum
   (ağırlıklı model) ve kesin cephe (ε-kısıt). Her yöntem için: optimuma uzaklık % (G), isabet oranı, HV açığı
   ve yakalama. FFFAVA'lı yöntemlerde uzaklık ikiye ayrılır: politika açığı = G_FFFAVA(π) − G_ODP(π), arama
   açığı = G_ODP(π) − G*. Betimseldir; sınama yapılmaz.

7. PLANLANMIŞ KEŞİF (kullanıcının isteği; sonuçlar "keşif" diye raporlanır)
   K1  Kural kümesinin yapısal açığı: K1–K8 ile kurulabilen bütün sıraların en iyisi − optimum. MILP
       örneklerinde kesin optimuma göre; DENEY'in |N| = 10 örneklerinde bilinen en iyiye göre.
   K2  Yeniden kurma turlarının çeşitliliği TA-R ve TA-QL için zaten ön denemede ölçüldü; yinelenmez."""

from __future__ import annotations

ALFA = 0.05
HV_R = (1.1, 1.1)
RDI_OLCEK = 100.0
F, O = "FFFAVA", "ODP"
MODLAR = {0.04: "acil", 0.1: "mevsimsel", 0.3: "düzenli"}

# Karşılaştırma: (ad, X = (yöntem, politika), Y = (yöntem, politika), ölçüt). Politika None: iki politika birlikte.
RQ1 = (
    ("Entegrasyon, FFFAVA", ("TA", F), ("TA-A", F), "Z"),
    ("Entegrasyon, ODP", ("TA", O), ("TA-A", O), "Z"),
    ("Konsolidasyon, TA", ("TA", O), ("TA", F), "Z"),
    ("Konsolidasyon, TA-A", ("TA-A", O), ("TA-A", F), "Z"),
    ("𝒫(π*), TA ile TA-A", ("TA", O), ("TA-A", O), "sira_hv_acigi"),
)
RQ1_BILESEN = (
    ("F1, FFFAVA", ("TA", F), ("TA-A", F), "F1"),
    ("F1, ODP", ("TA", O), ("TA-A", O), "F1"),
    ("U, FFFAVA", ("TA", F), ("TA-A", F), "U"),
    ("U, ODP", ("TA", O), ("TA-A", O), "U"),
)
RQ1_KIRILIM = (("N", (10, 20, 40)), ("rho", (0.04, 0.1, 0.3)), ("n", (3, 6, 9)), ("beta", (1.0, 0.95, 0.9)))

RQ2_YONTEM, RQ2_POLITIKA = "TA", O
RQ2_BETA = (0.95, 0.90)
RQ2_OLCUT = ("F1", "U", "Z")
RQ2_EGILIM = (("n", 9, 3), ("rho", 0.3, 0.04))          # F1 kazanç %: ilk düzey ile ikinci düzey
RQ2_KIRILIM = (("n", (3, 6, 9)), ("rho", (0.04, 0.1, 0.3)), ("N", (10, 20, 40)))

RQ3 = (
    ("SIM-R – SIM-S", ("SIM-R", None), ("SIM-S", None), "Z"),
    ("SIM-QL – SIM-R", ("SIM-QL", None), ("SIM-R", None), "Z"),
    ("SIM-QL – SIM-S", ("SIM-QL", None), ("SIM-S", None), "Z"),
    ("SIM-QL (açgözlü) – SIM-S", ("SIM-QL (açgözlü)", None), ("SIM-S", None), "Z"),
    ("TA-R – TA", ("TA-R", None), ("TA", None), "Z"),
    ("TA-QL – TA-R", ("TA-QL", None), ("TA-R", None), "Z"),
    ("TA-QL – TA", ("TA-QL", None), ("TA", None), "Z"),
    ("TA-QL – SIM-QL", ("TA-QL", None), ("SIM-QL", None), "Z"),
)
RQ3_KIRILIM = (("N", (10, 20, 40)), ("rho", (0.04, 0.1, 0.3)), ("politika", (F, O)))

PARETO = (                                                # ölçüt: HV açığı %; hücre = örnek × politika
    ("TA – TA-A", ("TA", None), ("TA-A", None), "hv_acigi"),
    ("SIM-QL – SIM-R", ("SIM-QL", None), ("SIM-R", None), "hv_acigi"),
    ("TA-QL – TA-R", ("TA-QL", None), ("TA-R", None), "hv_acigi"),
    ("TA-QL – TA", ("TA-QL", None), ("TA", None), "hv_acigi"),
)

ANOVA_CERCEVE = {"SIM-R": "SIM", "SIM-QL": "SIM", "TA-R": "TA", "TA-QL": "TA"}
ANOVA_QL = {"SIM-R": "R", "SIM-QL": "QL", "TA-R": "R", "TA-QL": "QL"}
ANOVA_TERIMLERI = (
    "cerceve", "ql", "politika", "cerceve:ql", "cerceve:politika", "ql:politika", "cerceve:ql:politika",
    "N", "M", "beta", "n", "mod",
    "N:cerceve", "N:ql", "N:politika", "M:cerceve", "M:ql", "M:politika", "mod:cerceve", "mod:ql", "mod:politika")
ETA2_ESIK = 0.01
