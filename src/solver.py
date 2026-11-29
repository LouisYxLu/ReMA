"""Optional exact C acceleration; the original NumPy solver remains the fallback."""
import ctypes, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import geometry

def install():
    root=Path(__file__).resolve().parent.parent
    compiler=shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if compiler is None or os.name=="nt":
        return "numpy"
    suffix=".dylib" if sys.platform=="darwin" else ".so"
    target=root/"cache"/("assignment"+suffix)
    target.parent.mkdir(exist_ok=True)
    source=root/"src/assignment.c"
    if not target.exists() or target.stat().st_mtime<source.stat().st_mtime:
        run=subprocess.run([compiler,"-O3","-shared","-fPIC",str(source),"-o",str(target)],capture_output=True,text=True)
        if run.returncode:
            return "numpy"
    lib=ctypes.CDLL(str(target))
    lib.solve.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
    lib.solve.restype=ctypes.c_int
    original=geometry._hungarian_rectangular
    def fast(cost):
        c=np.ascontiguousarray(cost,dtype=np.float64);n,m=c.shape
        if n>m or not np.isfinite(c).all():raise ValueError("Assignment requires finite n <= m costs")
        out=np.full(n,-1,np.int32)
        if lib.solve(c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),n,m,out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))!=0:
            raise RuntimeError("Assignment solver failed")
        return np.arange(n),out
    rng=np.random.default_rng(20261014)
    for k in range(1200):
        n=int(rng.integers(1,18));m=int(rng.integers(n,n+18))
        a=rng.integers(-4,5,(n,m)).astype(float) if k%2 else rng.normal(size=(n,m))
        x,y=original(a),fast(a)
        if not all(np.array_equal(a,b) for a,b in zip(x,y)):
            raise RuntimeError("Native assignment changed tie order")
    geometry._hungarian_rectangular=fast
    return "native (1200 exact tie-order checks)"
