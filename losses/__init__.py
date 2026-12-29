"""Four paper data fidelities; importing this package does not start an inversion."""
from . import nl2, gsot, vuot, qvot

METHODS = {m.NAME: m for m in (nl2, gsot, vuot, qvot)}


def get_method(name):
    """Select the method module; the module never launches CUDA on import."""
    key = str(name).upper()
    if key not in METHODS:
        raise ValueError(f"Choose one of {tuple(METHODS)}")
    return METHODS[key]
