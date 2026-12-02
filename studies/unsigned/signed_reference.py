"""Replay the paper's signed slit method at four diopters."""
import argparse
import sys
from pathlib import Path
import json
import numpy as np

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.repo.resolve()/'studies/continuum/r1'))
    import passive
    passive.SPAN=4.
    trials=[]
    for t in np.arange(.2,.501,.025):
        value,_,_,_,I,_=passive.fixed_energy(t,256,85)
        trials.append(dict(lower=float(value),T=float(I.mean())))
    Path('signed_four.json').write_text(json.dumps(trials,indent=2)+'\n')
