"""Generates SIMULATED clinical-trial operations data: 60 sites, monthly enrollment, patient screening log. Seeded."""
import numpy as np, pandas as pd, os
H=os.path.dirname(os.path.abspath(__file__)); rng=np.random.default_rng(11); N=60; M=14
ctry=['USA','Germany','Spain','Poland','Brazil','Japan','Canada','UK']
S=pd.DataFrame({'site_id':[f"S{i:02d}" for i in range(1,N+1)],'country':rng.choice(ctry,N),'patient_pool':rng.integers(200,2000,N),'pi_prior_trials':rng.integers(0,15,N),'coordinators':rng.integers(1,5,N),'activation_month':rng.integers(1,9,N)})
S['planned_activation_month']=np.minimum(S.activation_month,rng.integers(1,5,N)); S['activation_delay']=(S.activation_month-S.planned_activation_month).clip(lower=0)
lam=0.25+0.0006*S.patient_pool+0.03*S.pi_prior_trials+0.15*S.coordinators-0.08*S.activation_delay; S["true_rate"]=(0.78*lam*rng.lognormal(0,.25,N)).clip(.05)
S['screen_fail_rate']=rng.uniform(.25,.55,N).round(3)
rows=[];pts=[]
for _,s in S.iterrows():
    for m in range(int(s.activation_month),M+1):
        ramp=.5 if m-s.activation_month<2 else 1.0; e=rng.poisson(s.true_rate*ramp); sc=e+rng.binomial(max(e,1)*2,s.screen_fail_rate/ (1-s.screen_fail_rate)/2) if e>0 else rng.poisson(.6)
        rows.append((s.site_id,m,int(sc),int(e)))
        for k in range(int(sc)): pts.append((s.site_id,m,'Enrolled' if k<e else 'Screen fail'))
E=pd.DataFrame(rows,columns=['site_id','month','screened','enrolled']); L=pd.DataFrame(pts,columns=['site_id','month','outcome']); L['patient_id']=np.arange(1,len(L)+1)
L['dropped_out']=((L.outcome=='Enrolled')&(rng.random(len(L))<0.12)).astype(int)
S.drop(columns='true_rate').to_csv(os.path.join(H,'data','sites.csv'),index=False); E.to_csv(os.path.join(H,'data','site_month.csv'),index=False); L.to_csv(os.path.join(H,'data','screening_log.csv'),index=False)
print(len(S),len(E),len(L),E.enrolled.sum())
