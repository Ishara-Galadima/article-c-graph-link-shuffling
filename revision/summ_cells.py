"""All cells for one set. shared cell list"""
import sys; from evalc import *; from multiprocessing import Pool
KEY=('Counts','Graph','Full','Graph rewired','G no learned','Graph+H','G no state')
def cells(z,d):
    S=lambda n:sup(rk(d,z[n])); V=S('V'); Z=S('Personal z') if 'Personal z' in z else None
    for n in [k[:-2] for k in z if k.endswith('|P')]:
        P,a=S(n+'|P'),S(n+'|A'); yield n+' | P',P; yield n+' | A',a; yield n+' | P+A',P+a; yield n+' | P+A+V',P+a+V; 
        if n in KEY: yield n+' | P+V',P+V; yield n+' | A+V',a+V
        if Z is not None and n in KEY: yield n+' | P+A+own',P+a+Z
        for m in('GBT','RF','MLP','P1','P2','Pshuffled'):
            if f'{n}|{m}' in z: q=S(f'{n}|{m}'); yield f'{n} | {m}',q; yield f'{n} | {m}+A+V',q+a+V
    for n in z:
        if n not in('day','user','y') and '|' not in n: yield n,S(n)
