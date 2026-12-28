# -*- coding: utf-8 -*-
import os
import sys

KOD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if KOD not in sys.path:
    sys.path.insert(0, KOD)
