"""
s4_solver package
"""

from .s4_core import (
    P, N, G, pt_add, pt_neg, pt_mul,
    s3_eval, s3_coeffs, s3_roots, s4_eval, find_4point_signs, PointStreamHC
)
from .s4_mcguire_mueller import S4McGuireMuellerSolver
from .s4_interval_solver import S4IntervalSolver

__all__ = [
    "P", "N", "G", "pt_add", "pt_neg", "pt_mul",
    "s3_eval", "s3_coeffs", "s3_roots", "s4_eval", "find_4point_signs", "PointStreamHC",
    "S4McGuireMuellerSolver", "S4IntervalSolver"
]

