# Moc warunku trafności E1 (ii): p_kor = PPV*p̂ + (1-NPV)(1-p̂), V1 po 50 na warstwę na ramię.
import numpy as np
rng=np.random.default_rng(20261206)
sens,spec=0.89,0.91           # walidacja wersji wąskiej (n=97)
runs={'q':(36,6.8,0.60),'n':(24,4.4,0.39)}   # przebiegi na ramię, rundy z D na przebieg, wierność kontroli (przekątna M)
tau=0.15                      # SD efektu przebiegu na skali prawdopodobieństwa
def arm(eff):
    t=[];det=[]
    for k,(nr,m,p0) in runs.items():
        for _ in range(nr):
            n=max(1,rng.poisson(m)); p=np.clip(p0+eff+rng.normal(0,tau),0.01,0.99)
            truth=rng.random(n)<p; d=np.where(truth,rng.random(n)<sens,rng.random(n)>spec)
            t.append(truth);det.append(d)
    return t,det
def pk(t,det,ns=50):
    T=np.concatenate(t);D=np.concatenate(det)
    pos=np.flatnonzero(D);neg=np.flatnonzero(~D)
    sp=rng.choice(pos,min(ns,len(pos)),replace=False);sn=rng.choice(neg,min(ns,len(neg)),replace=False)
    ppv=T[sp].mean();npv=1-T[sn].mean()
    phat=np.mean([d.mean() for d in det])
    return phat,ppv,npv,T[sp],T[sn],[d.mean() for d in det]
def sim(eff,ns,R=400,B=400):
    hit=0
    for _ in range(R):
        a=pk(*arm(eff),ns); c=pk(*arm(0),ns)
        diffs=[]
        for _ in range(B):
            v=[]
            for (ph,ppv,npv,tp,tn,rs) in (a,c):
                ph_b=np.mean(rng.choice(rs,len(rs))); ppv_b=rng.choice(tp,len(tp)).mean(); npv_b=1-rng.choice(tn,len(tn)).mean()
                v.append(ppv_b*ph_b+(1-npv_b)*(1-ph_b))
            diffs.append(v[0]-v[1])
        hit+= np.quantile(diffs,0.05)>0
    return hit/R
for eff in (0.10,0.15,0.20):
    for ns in (50,100):
        print(f"efekt {eff:.2f}  V1 {ns}/warstwę  moc {sim(eff,ns):.2f}",flush=True)
