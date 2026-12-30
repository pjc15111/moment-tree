"""Regenerate the fixed nonnegative exponential fits locally (requires SciPy)."""
import numpy as np
from scipy.optimize import nnls
import json
from fraction_plan import RULES

def fit():
    times=np.geomspace(.45,500000,14)
    decay=np.r_[0.,np.exp(-1/times),1.]
    lag=np.unique(np.geomspace(1,1000001,3000).astype(int)-1)
    matrix=decay[None,:]**lag[:,None]
    result={'decay':decay.tolist(),'weights':{}}
    for kind,a in RULES:
        if kind!='frac' or a==1:continue
        target=(lag+1.)**a-lag.astype(float)**a
        w,_=nnls(matrix/target[:,None],np.ones(len(lag)))
        w/=w.sum()
        result['weights'][str(a)]=w.tolist()
    return result

if __name__=='__main__':print(json.dumps(fit(),indent=2))
