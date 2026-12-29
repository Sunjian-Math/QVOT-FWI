"""Common input checks and paths of the byte-preserved computational source.

The exposed CPU formulas are not replacements for the frozen GPU workflows.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

def finite_array(signal, *, name='signal', min_size=1):
    a=np.asarray(signal,dtype=float)
    if a.size < int(min_size) or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain at least {int(min_size)} finite sample(s).')
    return a


def positive_weights(omega, size):
    if omega is None:
        return np.ones(int(size), dtype=float)
    w=np.asarray(omega,dtype=float).ravel()
    if w.size != int(size) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('omega must have one finite positive weight per signal sample.')
    return w


SOURCE_HASHES = json.loads(r'''{
  "Case01_ThreeLayer": {
    "NL2": {
      "code/qvvw2/core.py": "6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c",
      "code/qvvw2/input_validation.py": "08f8abe0bbd7c35e88558c29a5d38358c080266ff039a663ccece5101dbaab12",
      "code/direct280.py": "56066b854b1a670cce5e0de7e38db3fccc2296f149d516e497f2e3fb0502f1c1"
    },
    "GSOT": {
      "code/direct280.py": "56066b854b1a670cce5e0de7e38db3fccc2296f149d516e497f2e3fb0502f1c1"
    },
    "VUOT": {
      "code/paper_vuot.py": "dafcf1c6371aebe93070221dde2b5eefe22dc1de8fe394b36c83654cc6beed49",
      "code/direct280.py": "56066b854b1a670cce5e0de7e38db3fccc2296f149d516e497f2e3fb0502f1c1"
    },
    "QVOT": {
      "code/qvvw2/core.py": "6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c",
      "code/qvvw2/input_validation.py": "08f8abe0bbd7c35e88558c29a5d38358c080266ff039a663ccece5101dbaab12",
      "code/direct280.py": "56066b854b1a670cce5e0de7e38db3fccc2296f149d516e497f2e3fb0502f1c1",
      "code/circle_single_grid.py": "8e0cb021f76e74e2176d466f37e778e91dcba58fae243137cfa704bbb69c8015"
    }
  },
  "Case02_Circle": {
    "NL2": {
      "code/native.py": "d9b28336b0746d40e07bd5a505bf1d7256c4af579e6319f129d275e896c2271e",
      "code/comparator.py": "707703b998ead66f8d24d34c6945be17d18e0c687579f450c4ef28530c70c91a"
    },
    "GSOT": {
      "code/native.py": "d9b28336b0746d40e07bd5a505bf1d7256c4af579e6319f129d275e896c2271e",
      "code/comparator.py": "707703b998ead66f8d24d34c6945be17d18e0c687579f450c4ef28530c70c91a"
    },
    "VUOT": {
      "code/native.py": "d9b28336b0746d40e07bd5a505bf1d7256c4af579e6319f129d275e896c2271e",
      "code/comparator.py": "707703b998ead66f8d24d34c6945be17d18e0c687579f450c4ef28530c70c91a",
      "code/vuot_reference.py": "eccd022a182e85cd51602c1d2d47df3689969346a4527cf1fac7b7ac4259668e",
      "code/sdmm.c": "b2d982c8d68ae739928c3317746fc72bda19b9321eb7e0f01f795e1fb92d8e91"
    },
    "QVOT": {
      "code/coarse.py": "f366ef7fe797c63a75c489bc6e42325b00e9c05002cb878bc82f945666af744b",
      "code/qvot_final.py": "47727457b5083d1203e4b1d4de93b3e719ec0fd45488110d69667cb833d689c6",
      "code/qvvw2/core.py": "6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c",
      "code/qvvw2/input_validation.py": "08f8abe0bbd7c35e88558c29a5d38358c080266ff039a663ccece5101dbaab12"
    }
  },
  "Case03_SquareNoise": {
    "NL2": {
      "code/runtime/base/work41/r19/package/synthetic/qvvw2/core.py": "6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c",
      "code/runtime/base/work41/r19/package/synthetic/qvvw2/input_validation.py": "08f8abe0bbd7c35e88558c29a5d38358c080266ff039a663ccece5101dbaab12",
      "code/drivers/nl2.py": "e3a63feb4df95a0d480783525c2ad3195453f4c1ab9e278da494bf9a77cc372d"
    },
    "GSOT": {
      "code/drivers/gsot.py": "63ac03443d8cb24d848d50ad6f89067a29dcd0083ac56c198dc67abb2a8490d9"
    },
    "VUOT": {
      "code/runtime/patch/paper_vuot.py": "dafcf1c6371aebe93070221dde2b5eefe22dc1de8fe394b36c83654cc6beed49",
      "code/drivers/vuot.py": "a9ccd3400603cd01e1bc1f46834eb5938c25f9d75717f2b4ac61bd709d5ce615"
    },
    "QVOT": {
      "code/runtime/base/work41/r19/package/synthetic/qvvw2/core.py": "6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c",
      "code/runtime/base/work41/r19/package/synthetic/qvvw2/input_validation.py": "08f8abe0bbd7c35e88558c29a5d38358c080266ff039a663ccece5101dbaab12",
      "code/drivers/qvot.py": "38b268ded2e94f0ace5bf83698f4e4adc84d0d1f8ce1a9e40bf940bfd2a5cbd9",
      "code/runtime/patch/circle_single_grid.py": "144bcdd76709e885ea9ebde6121b0859a1419f2e47c4571f1c8834d31d1a4e3d"
    }
  },
  "Case04_Marmousi": {
    "NL2": {
      "code/source_51813037619/r447_nl2.py": "6f40c87955b5fe4ed6be590ca2a3a19149c7b9b971d7f05b8ce03e9c1a196f71",
      "code/NL2_native_reference/qvvw2/core.py": "6b5b719055d84bae8434e289d0d5612d8cab4b583abfea84c26727c01635fb4c",
      "code/NL2_native_reference/qvvw2/input_validation.py": "08f8abe0bbd7c35e88558c29a5d38358c080266ff039a663ccece5101dbaab12"
    },
    "GSOT": {
      "code/source_51599577521/marmcomp_pure.py": "67c259611cb3c3dc51d96c0d2f7d4087ac66555f2d7e831b9a9bd724a7fded67",
      "code/source_51609826315/marmcomp_pure.py": "8e1fa1d714ffc20c9491685ed0832ec962afcd5686faa825d6b56f51efe98e27"
    },
    "VUOT": {
      "code/source_51599577521/marmcomp_pure.py": "67c259611cb3c3dc51d96c0d2f7d4087ac66555f2d7e831b9a9bd724a7fded67",
      "code/source_51609826315/marmcomp_pure.py": "8e1fa1d714ffc20c9491685ed0832ec962afcd5686faa825d6b56f51efe98e27",
      "code/source_51811302924/marmcomp_pure.py": "c0a2375c5f038e3861555d88b6941e0ac310422b805151885ba1a902a88c1bab",
      "code/source_51812174290/marmcomp_pure.py": "14f2badb384438c5561f41e09fcf211de00498489da3d2fb08d89a2bd0a1818b"
    },
    "QVOT": {
      "code/source_51245695067/r420_pure.py": "927f28633bd7f7bead69d47adc5918547c29e30b26d198eed4b6ae95817fba88"
    }
  }
}''')


def source_files(case_root, method, *, verify=True):
    """Return immutable original source files for the named method and case."""
    p = Path(case_root).resolve()
    m = str(method).upper()
    if p.name not in SOURCE_HASHES or m not in SOURCE_HASHES[p.name]:
        raise ValueError(f"Unknown frozen case or method: {p.name}/{m}")
    out = []
    for rel, wanted in SOURCE_HASHES[p.name][m].items():
        f = p / rel
        if not f.is_file():
            raise FileNotFoundError(f)
        if verify and hashlib.sha256(f.read_bytes()).hexdigest() != wanted:
            raise RuntimeError(f"Frozen source hash mismatch: {f}")
        out.append(f)
    return tuple(out)


def inputs(observed, initial=None):
    """CPU formula interface: finite nonzero 3-D acquisition data."""
    d = finite_array(observed, name="observed")
    if d.ndim != 3 or np.min(d.shape) < 1 or np.linalg.norm(d.ravel()) == 0:
        raise ValueError("Expected a nonzero (shot, receiver, time) array")
    if initial is None:
        return d
    y0 = finite_array(initial, name="initial prediction")
    if d.shape != y0.shape:
        raise ValueError("Initial prediction has a different acquisition shape")
    return d, y0
