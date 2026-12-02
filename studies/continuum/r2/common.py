"""Read the previous calculations and write the Round 2 results."""
from pathlib import Path
import json
import sys
import os
for name in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    assert os.environ.get(name) == "1", name
HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'r1'
sys.path.insert(0,str(PREV))
import polychromatic as optical
import numpy as np
from scipy.optimize import minimize
def save(name, value):
    path = HERE/name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)
