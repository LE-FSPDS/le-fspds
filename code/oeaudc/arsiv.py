# -*- coding: utf-8 -*-
"""Pareto archives and front metrics.

Rules:
  - The archive receives only the (F1, U) point of the plan that the policy gives for each complete sequence evaluated.
  - The dispatch front 𝒫(π*) of the reported sequence (supplementary material) is computed for all methods, policies,
    and modes after the run ends, outside the budget and the CPU time; it is stored separately.
  - Reference front: the exact front (ε-constraint) for the small instances; for the large instances, the nondominated
    points of all method archives ∪ all 𝒫(π*).
  - The hypervolume and the capture rate of a method are computed only from its own archive.

Representation of a front: [(F1, U), …] with U increasing and F1 strictly decreasing. Because F2 = cU, the (F1, U) and
(F1, F2) fronts are equivalent."""

from __future__ import annotations

import math

from .ortak import esit
from .sevkiyat import baskilanmayanlar


def arsiv_cephesi(arsiv):
    """Nondominated (F1, U) points of the array arsiv[u] = min F1 of the kernel."""
    return baskilanmayanlar([(float(F1), u) for u, F1 in enumerate(arsiv) if F1 < math.inf])


def birlestir(*cepheler):
    """Nondominated points of the union of the fronts (e.g., the three modes of one method)."""
    return baskilanmayanlar([p for cephe in cepheler for p in cephe])


def referans_cephe(yontem_arsivleri, sira_cepheleri=()):
    """Reference for the large instances: all method archives ∪ all 𝒫(π*)."""
    return birlestir(*yontem_arsivleri, *sira_cepheleri)


def hiperhacim(cephe, ornek, r=(1.1, 1.1)) -> float:
    """Area dominated relative to the reference point r in the plane x = (F1 − F̲1)/R1 and
    y = (U − U̲)/(Ū − U̲). r is fixed in the analysis of Section 5; when it exceeds 1 on both axes,
    the extreme points also contribute."""
    dU = ornek.Ubar - ornek.U_alt
    alan = 0.0
    onceki_x = r[0]
    for F1, U in baskilanmayanlar(cephe):             # U increasing, F1 decreasing
        x = (F1 - ornek.F1alt) / ornek.R1
        y = (U - ornek.U_alt) / dU
        if x < onceki_x and y < r[1]:
            alan += (onceki_x - x) * (r[1] - y)
            onceki_x = x
    return alan


def yakalama_orani(cephe, referans) -> float:
    """Proportion of the reference front points that are present in the front."""
    if not referans:
        raise ValueError("The reference front cannot be empty.")
    return sum(any(U == Ur and esit(F1, Fr) for F1, U in cephe) for Fr, Ur in referans) / len(referans)
