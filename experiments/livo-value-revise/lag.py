"""局部六维增量链的压力测试，使用真实雅可比与明确标注的合成平滑先验。"""
import json
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
from embodied_navigation.localization_mapping.probability_map.local_revision import system


def trials(path, delay):
    rows = np.fromfile(path,dtype="<f8").reshape(-1,12)
    frames = np.split(rows,1+np.flatnonzero(np.diff(rows[:,0])))[1:]
    r = np.diag([1.e4]*3+[400.]*3)
    dif = np.diff(np.eye(delay+1),axis=0)
    prior = np.kron(np.eye(delay+1)+dif.T@dif*25,r)
    results = []
    for start in range(len(frames)-delay):
        h = prior.copy()
        g = np.zeros(len(h))
        for i in range(delay+1):
            block = slice(6*i,6*i+6)
            local, rhs = system(frames[start+i])
            h[block,block] += local
            g[block] = rhs
        first = frames[start]
        ids, count = np.unique(first[:,2],return_counts=True)
        bad = first[:,2] == ids[count.argmax()]
        hb, gb = system(first[bad],.05)
        g[:6] += .05*(first[bad,6:12].T @ first[bad,4])
        polluted = np.linalg.solve(h,g)
        tick = perf_counter()
        h[:6,:6] -= hb
        g[:6] -= gb
        clean = np.linalg.solve(h,g)
        elapsed = (perf_counter()-tick)*1.e6
        hh, gg = system(first[~bad])
        h[:6,:6] = prior[:6,:6]+hh
        g[:6] = gg
        direct = np.linalg.solve(h,g)
        results.append([np.linalg.norm((polluted-direct)[3:6])*1000,
                        np.linalg.norm((polluted-direct)[-3:])*1000,
                        max(abs(direct-clean)), elapsed])
    return dict(n=len(results), quantiles=np.percentile(results,[50,95],axis=0).tolist(),
                worst=float(np.max(np.array(results)[:,2])))


if __name__ == "__main__":
    output = {n:trials(sys.argv[1],n) for n in (1,3,6)}
    Path(sys.argv[2]).write_text(json.dumps(output,indent=2))
