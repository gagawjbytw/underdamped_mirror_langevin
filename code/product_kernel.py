"""Scalar transport and flight routines for the product targets."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import logit, ndtri

from intrinsic import arc, inverse_arc

HERE = Path(__file__).resolve().parent

def midpoint(n): return (np.arange(n)+.5)/n
def box_q(t): return arc(2*np.arctanh(t))
def box_t(q): return np.tanh(inverse_arc(q)/2)
def scale_box(d=100,idx=1):
    k=d*d/4 if idx==1 else np.exp(d/4)
    return np.array([np.sqrt(d-1+k**-2),np.sqrt(d)])
def factors(case):
    return dict(newton=np.array([np.sqrt(5050),10.]),box=scale_box(),identity=np.ones(2))[case]
# target bin means for squared scalar transport. For exact Gaussian this includes
# the residual variance within quantile bins when requested by the caller.
@lru_cache(32)
def normal_bins(n):
    b=np.arange(n+1)/n
    v=-np.exp(-.5*ndtri(b)**2)/np.sqrt(2*np.pi)
    return n*np.diff(v)
@lru_cache(32)
def box_bins(n):
    # integrate Q(2u-1) using the primitive in t: t Q(t)-integral t Q'(t)dt
    # Stable via one 8-point Gauss rule per bin with the log singularity removed.
    from scipy.special import roots_legendre
    b=np.arange(n+1)/n
    from scipy.special import xlogy
    v=xlogy(b,b)+xlogy(1-b,1-b)
    val=n*np.diff(v)
    x,w=roots_legendre(8)
    for s,a in zip(x,w):
        u=(np.arange(n)+(.5+.5*s))/n
        z=logit(u)
        val+=.5*a*(arc(z)-z)
    return val

@lru_cache(None)
def engine():
    so=HERE/'flights.so'
    if not so.exists(): raise RuntimeError('Build flights.cpp first')
    lib=ct.CDLL(str(so))
    vec=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    ui=np.ctypeslib.ndpointer(np.uint32,flags='C_CONTIGUOUS')
    lib.step.argtypes=[ct.c_int]*3+[vec,vec]+[ct.c_double]*4+[vec,ct.c_int,ui,ui,vec]
    lib.step.restype=ct.c_longlong
    lib.freefly.argtypes=[ct.c_int,vec,vec,vec,ct.c_double,vec,ct.c_int]
    lib.freefly.restype=ct.c_int
    return lib

def build():
    subprocess.run([os.environ.get('CXX', 'c++'),'-std=c++14','-O3','-fPIC','-shared',str(HERE/'flights.cpp'),'-o',str(HERE/'flights.so')],check=True)

def potential(z,case):
    if case!='box': return .5*z*z
    a=inverse_arc(z)
    log4w=-2*np.log(np.cosh(.5*a))
    return -log4w+.5*np.log(2.-np.exp(log4w))
def field(dx,case):
    m=int(np.ceil(42/dx))
    return -np.diff(potential(np.arange(-m,m+1)*dx,case))/dx,m
BITS=20
@lru_cache(1)
def normals(): return ndtri(midpoint(2**BITS))
