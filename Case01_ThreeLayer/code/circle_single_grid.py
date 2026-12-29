"""R311 adapter: the original imports initialize an unrelated 2-D circle; only the objects the frozen layer driver actually uses are exposed here. Shape is the R311 evaluation grid, not the forward grid. The Q loss body is copied verbatim."""
import numpy as np
import cuda_common as cu
import r08 as c
from qvvw2.core import lift,frozen_objective_grad as qgrad
shape=(59,79)
def qloss(y):
    f,a=qgrad(C(y).ravel(),ref)
    return float(f),CT(a,y.shape)
