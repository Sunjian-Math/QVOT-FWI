"""Globally normalized squared Euclidean discrepancy.

Formula source: byte-identical qvvw2/core.py in all four case packages.
Choi and Alkhalifah (2012, 2013), Annunziato and Borzi (2021).
The function returns the native raw data fidelity, before stage scaling.
"""
import numpy as np
from ._common import finite_array, source_files as _sources

NAME = "NL2"

def source_files(case_root, *, verify=True):
    return _sources(case_root, NAME, verify=verify)


def normalized_l2_objective_grad(y,d):
    y=finite_array(y,name='predicted').ravel(); d=finite_array(d,name='observed').ravel()
    if y.size != d.size: raise ValueError('prediction size must match the observation.')
    ny=np.linalg.norm(y); nd=np.linalg.norm(d)
    if ny==0 or nd==0: raise ValueError('Normalized-L2 requires nonzero prediction and observation vectors.')
    uy=y/ny; ud=d/nd; r=uy-ud
    val=0.5*r@r
    gy=(r - uy*(uy@r))/ny
    return float(val),gy


def evaluate(predicted, observed):
    """Return (raw objective, derivative shaped like predicted)."""
    y = np.asarray(predicted)
    f, g = normalized_l2_objective_grad(y.ravel(), np.asarray(observed).ravel())
    return float(f), np.asarray(g).reshape(y.shape)
