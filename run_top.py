"""Samples of the top 12 eigenvalues of M and of max h (the Berezin symbol h(x) = <c_x,M c_x>).

usage: run_top.py config config ...      config = model:k:nsamples:maxseconds[:h]
model = cp1, cp2, p2 ((CP^1)^2), p3 ((CP^1)^3).  Stops at once if a file STOP exists.
Writes out/top_<model>_k<k>_s<seed>.npz, saved every 30 s.
"""
import sys, os, time, subprocess, re
import numpy as np
from model import *

KIND = {'cp1': ('cp', 1), 'cp2': ('cp', 2), 'p2': ('pr', 2), 'p3': ('pr', 3)}


def free_gb():
    try:  # memory guard, macOS only
        s = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return float('inf')
    page = int(re.search(r'page size of (\d+)', s).group(1))
    get = lambda n: int(re.search(n + r':\s+(\d+)', s).group(1))
    return (get('Pages free') + get('Pages inactive') + get('Pages speculative')) * page / 1e9


def build(model, k):
    if model == 'cp1':
        return CP1(k)
    if model == 'cp2':
        return CPn2(k)
    return Prod(k, KIND[model][1])


def seeds_from_random(coh, K, rng, S):
    pts, cs = [], []
    done = 0
    while done < S:
        x = coh.rand(min(4000, S - done), rng)
        pts.append(x)
        cs.append(coh.vec(x).astype(np.complex64))
        done += len(x)
    return np.concatenate(pts), np.concatenate(cs)


def h_max(coh, M, V, pool, poolvec, nvec=6):
    """ascend h from the nearest coherent points of the top eigenvectors (and of h on the pool)."""
    Md = M if isinstance(M, np.ndarray) else M.toarray()
    ov = np.abs(poolvec.conj() @ V[:, :nvec].astype(np.complex64)) ** 2       # (S,nvec)
    starts = []
    for j in range(nvec):
        best = np.argsort(ov[:, j])[-3:]
        x, _ = coh.ascend(pool[best], V[:, j], iters=25, tol=1e-4)
        starts.append(x)
    x = np.concatenate(starts)
    x, val = coh.ascend(x, Md, iters=60, tol=1e-6)
    return float(val.max()), x[np.argmax(val)]


def main(cfg):
    model, k, nmax, tmax = cfg.split(':')[:4]
    k, nmax, tmax = int(k), int(nmax), float(tmax)
    want_h = cfg.endswith(':h')
    kind, n = KIND[model]
    seed = int(os.environ.get('SEED', '1'))
    out = 'out/top_%s_k%d%s_s%d.npz' % (model, k, '_h' if want_h else '', seed)
    if os.path.exists(out):
        return
    while free_gb() < 2.0:
        print('waiting for memory', free_gb(), flush=True)
        time.sleep(30)
    rng = np.random.default_rng([seed, k, n, len(model), int(want_h)])
    t0 = time.time()
    obj = build(model, k)
    if want_h:
        coh = Coh(kind, k, n)
        pool, poolvec = seeds_from_random(coh, obj.K, rng, min(30000, max(2000, 30 * obj.K)))
    build_s = time.time() - t0
    eig, hm = [], []
    last = t0 = time.time()
    while len(eig) < nmax and time.time() - t0 < tmax and not os.path.exists('STOP'):
        M = obj.sample(rng)
        w, V = top_eigs(M, 12 if obj.K > 12 else obj.K)
        eig.append(w[:12])
        if want_h:
            hm.append(h_max(coh, M, V, pool, poolvec)[0])
        if time.time() - last > 30:
            np.savez(out, eig=np.array(eig), hmax=np.array(hm), K=obj.K, k=k, s2=obj.s2)
            last = time.time()
    np.savez(out, eig=np.array(eig), hmax=np.array(hm), K=obj.K, k=k, s2=obj.s2)
    print('%s k=%d K=%d h=%d n=%d build %.0fs, %.3f s/sample, mean top %.4f sd %.4f' % (
        model, k, obj.K, want_h, len(eig), build_s, (time.time() - t0) / len(eig),
        np.mean([e[0] for e in eig]), np.std([e[0] for e in eig])), flush=True)


if __name__ == '__main__':
    os.makedirs('out', exist_ok=True)
    for cfg in sys.argv[1:]:
        if os.path.exists('STOP'):
            break
        try:
            main(cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
