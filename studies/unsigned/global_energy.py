"""Compile and run the continuum enclosure with the saved radial test function."""
import json
from pathlib import Path
import subprocess
import tempfile
import argparse

import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('--target',type=float,default=1.0079)
args=parser.parse_args()
base=Path(__file__).resolve().parent
data=json.loads((base/'angular_fit.json').read_text())
u=(np.arange(65536)+.5)/65536
weights=np.rint(np.interp(u,data['u'],data['J'])*1e12).astype(np.int64)
weights=np.minimum.accumulate(weights)
with tempfile.TemporaryDirectory(dir=base) as tmp:
    exe=Path(tmp)/'enclose'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',str(base/'enclose_energy.cpp'),'-o',str(exe)],check=True)
    run=subprocess.run([str(exe),str(args.target)],input='\n'.join(map(str,weights))+'\n',text=True,capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    result=json.loads(run.stdout)
    (base/'angular_upper.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
