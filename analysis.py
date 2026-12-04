"""P09 - Clinical-trial operations: enrollment tracking, forecast scenarios, site-underperformance ML (SIMULATED data)."""
import sys, os, numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt, plotly.graph_objects as go
from kit import theme, dash, xl, readme
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__)); dd=lambda n:os.path.join(HERE,'data',n); SRC="SIMULATED trial data: 60 sites, 635 site-months, 1,300+ screened patients (generate_data.py, seed 11)"
TARGET=900; PLAN_MONTHS=18; M=14
con=duckdb.connect()
for v,f in [('sites','sites.csv'),('site_month','site_month.csv'),('log','screening_log.csv')]: con.execute(f"CREATE VIEW {v} AS SELECT * FROM read_csv('{dd(f)}')")
Q={b.split('\n')[0].strip():b.split('\n',1)[1] for b in open(os.path.join(HERE,'queries.sql')).read().split('-- name: ')[1:]}
site=con.sql(Q['site_snapshot']).df(); cum=con.sql(Q['cumulative']).df(); recent=con.sql(Q['recent_rate']).fetchall()[0][0]; drop=con.sql(Q['dropout']).df().iloc[0]
cum['planned']=(TARGET*cum.month/PLAN_MONTHS).clip(upper=TARGET).round(0); enr=int(cum.cumulative.iloc[-1]); plan_now=cum.planned.iloc[-1]; gap=enr-plan_now; pct=enr/TARGET
site['underperform']=(site.enroll_per_month<0.5*1.0).astype(int); print(f"enrolled {enr}/{TARGET}; plan {plan_now:.0f}; recent {recent:.1f}/mo; underperf {site.underperform.sum()}/{len(site)}; dropout {drop.dropout_pct}%")
# scenarios: months from M to complete
rem=TARGET-enr; base=recent; avg_site=site[site.underperform==0].enroll_per_month.mean(); under=site[site.underperform==1]
def finish(new_sites=0,lift_share=0.0,act_delay=3,rescue_delay=2):
    """Month-by-month projection: current pace + new sites after activation delay + share of underperformers' gap to target (1.0/mo) closed after rescue delay."""
    gain_rescue=lift_share*float((1.0-under.enroll_per_month).clip(lower=0).sum()); c=0.0; t=0
    while c<rem and t<60:
        t+=1; r=base+(new_sites*avg_site if t>act_delay else 0)+(gain_rescue if t>rescue_delay else 0); c+=r
    return t-1+(1-(c-rem)/r)
scen=pd.DataFrame({'scenario':['Status quo','Add 12 average sites (3-month activation)','Add 12 sites and lift underperformers halfway to target'],'months_to_complete':[finish(),finish(12),finish(12,0.5)]})
scen['finish_month']=(M+scen.months_to_complete).round(1); scen['months_vs_plan']=(scen.finish_month-PLAN_MONTHS).round(1); print(scen)
# ML
feats=['patient_pool','pi_prior_trials','coordinators','activation_delay']; X=site[feats]; y=site.underperform.values
cv=StratifiedKFold(5,shuffle=True,random_state=0); mods={"Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),"Random forest":RandomForestClassifier(300,min_samples_leaf=3,random_state=0)}
P={k:cross_val_predict(m,X,y,cv=cv,method='predict_proba')[:,1] for k,m in mods.items()}; auc={k:roc_auc_score(y,p) for k,p in P.items()}; best=max(auc,key=auc.get); print(auc)
site['risk_score']=P[best].round(3); lr=mods["Logistic regression"].fit(X,y); coefs=pd.Series(lr[-1].coef_[0],index=feats).sort_values(); print(coefs.round(2))
top=site.nlargest(15,'risk_score'); cap=top.underperform.sum()/max(site.underperform.sum(),1)
site['tier']=pd.cut(site.enroll_per_month,[-1,.5,1.0,99],labels=['Underperforming','On track','Top performer']).astype(str)
for n,x in dict(site_snapshot=site,cumulative=cum,scenarios=scen).items(): x.to_csv(dd(n+'.csv'),index=False)
# charts
fig,ax=plt.subplots(figsize=(8.5,5)); ax.plot(cum.month,cum.planned,color=theme.GREY,ls='--',lw=2,label='Plan'); ax.plot(cum.month,cum.cumulative,color=theme.BLUE,lw=2.8,label='Actual'); ax.set_xlabel("Study month"); ax.set_ylabel("Patients enrolled (cumulative)"); ax.legend()
theme.titled(fig,f"Enrollment is {enr} of {TARGET} patients, {abs(gap):.0f} {'behind' if gap<0 else 'ahead of'} plan at month {M}","Cumulative enrollment versus plan",SRC); theme.save(fig,os.path.join(HERE,'charts','01_enrollment_vs_plan.png'))
fig,ax=plt.subplots(figsize=(8.5,4.8)); ss=site.sort_values('enroll_per_month'); ax.bar(range(len(ss)),ss.enroll_per_month,color=[theme.RED if u else theme.BLUE for u in ss.underperform]); ax.axhline(.5,color=theme.NAVY,ls='--'); ax.set_xlabel("Sites, ranked"); ax.set_ylabel("Patients per active month")
theme.titled(fig,f"{int(site.underperform.sum())} of {len(site)} sites enroll below half the target rate","Enrollment rate by site (red = underperforming; dashed = 0.5 per month)",SRC); theme.save(fig,os.path.join(HERE,'charts','02_site_performance.png'))
fig,ax=plt.subplots(figsize=(8.5,4.6)); ax.barh(scen.scenario[::-1],scen.finish_month[::-1],color=theme.BLUE); ax.axvline(PLAN_MONTHS,color=theme.RED,ls='--'); ax.text(PLAN_MONTHS+.1,2.4,"Plan",color=theme.RED); ax.set_xlabel("Projected study month when enrollment completes")
theme.titled(fig,f"Even adding sites and rescuing underperformers only recovers about {scen.finish_month.iloc[0]-scen.finish_month.iloc[2]:.1f} months; completion still lands near month {scen.finish_month.iloc[2]:.0f}","Enrollment completion under three scenarios (simple rate projection)",SRC); theme.save(fig,os.path.join(HERE,'charts','03_scenarios.png'))
fig,ax=plt.subplots(figsize=(8.5,4.4)); cc=coefs; ax.barh(cc.index,cc.values,color=[theme.RED if v>0 else theme.BLUE for v in cc.values]); ax.axvline(0,color='black',lw=.8); ax.set_xlabel("Effect on underperformance risk (standardised weight; negative = protective)")
theme.titled(fig,"Larger patient pools and more coordinators protect against underperformance; activation delay raises risk","Logistic regression weights on site features known at activation",SRC); theme.save(fig,os.path.join(HERE,'charts','04_site_risk_drivers.png'))
# dashboard
f1=go.Figure([go.Scatter(x=cum.month,y=cum.planned,name='Plan',line=dict(dash='dash',color=theme.GREY)),go.Scatter(x=cum.month,y=cum.cumulative,name='Actual',line=dict(color=theme.BLUE))]); f1.update_xaxes(title="Month"); f1.update_yaxes(title="Enrolled")
f2=go.Figure(go.Bar(y=ss.site_id,x=ss.enroll_per_month,orientation='h',marker_color=[theme.RED if u else theme.BLUE for u in ss.underperform])); f2.update_layout(height=900)
f3=go.Figure(go.Bar(y=scen.scenario,x=scen.finish_month,orientation='h',marker_color=theme.BLUE)); f3.update_xaxes(title="Completion month")
dash.page(os.path.join(HERE,'dashboard.html'),"Clinical Trial Operations: Enrollment on Track?",f"{enr} of {TARGET} enrolled ({pct:.0%}) at month {M}, {abs(gap):.0f} {'behind' if gap<0 else 'ahead of'} plan. (Simulated data.)",
 [("Enrolled",f"{enr}",f"of {TARGET} ({pct:.0%})"),("Gap to plan",f"{gap:+.0f}","patients"),("Underperforming sites",f"{int(site.underperform.sum())}",f"of {len(site)}"),("Dropout rate",f"{drop.dropout_pct:.0f}%","of enrolled")],
 [("Enrollment vs plan",f1,1),("Site enrollment rates",f2,1),("Completion scenarios",f3,1)],
 ["Reset the timeline with the sponsor now, and add sites plus a rescue plan in parallel to limit the slip.","Use the site-risk score in feasibility to pick better sites.","Review recruitment support weekly until the gap to plan closes."],SRC)
n=len(site); cols=['site_id','country','enrolled','screened','enroll_per_month','screen_fail_pct','tier','underperform']
xl.build(os.path.join(HERE,'excel','P09_Executive_Dashboard.xlsx'),"Clinical trial operations (simulated)","Formula-driven KPIs over 60 simulated sites.",
 [("Sites",f"=COUNTA(Data!A2:A{n+1})","0"),("Patients enrolled",f"=SUM(Data!C2:C{n+1})","0"),("Underperforming sites",f"=SUM(Data!H2:H{n+1})","0"),("Average enrollment / site-month",f"=AVERAGE(Data!E2:E{n+1})","0.00"),("Average screen-fail %",f"=AVERAGE(Data!F2:F{n+1})","0.0")],
 {"Data":site[cols],"Cumulative":cum,"Scenarios":scen},
 [dict(table="Cumulative",type="line",cat="month",vals=["planned","cumulative"],title="Enrollment vs plan",anchor="B10",w=560,h=320),dict(table="Scenarios",type="bar",cat="scenario",vals=["finish_month"],title="Completion month by scenario",anchor="J10",w=520,h=320)],
 ["Add sites and rescue underperformers.","Use site-risk score in feasibility.","Weekly recruitment review."],SRC)
xl.pivot_workbook(os.path.join(HERE,'excel','P09_Pivot_Analysis.xlsx'),site[['country','tier','enrolled','screened','enroll_per_month']],[
  dict(name="Sites by country and tier",rows=["country"],cols=["tier"],data=[("enrolled","count")],row=0,col=0),
  dict(name="Patients enrolled by country and tier",rows=["country"],cols=["tier"],data=[("enrolled","sum")],row=14,col=0),
  dict(name="Average enrollment per site-month by country and tier",rows=["country"],cols=["tier"],data=[("enroll_per_month","avg")],row=28,col=0)])
readme.write(os.path.join(HERE,'README.md'),"Clinical trial operations: is enrollment on track, and what closes the gap?",
 f"**Enrollment is {enr} of {TARGET} ({pct:.0%}) at month {M}, {abs(gap):.0f} patients {'behind' if gap<0 else 'ahead of'} plan. On the current path completion lands at month {scen.finish_month.iloc[0]:.0f} versus {PLAN_MONTHS} planned; the best scenario (12 new sites plus rescuing underperformers) recovers only about {scen.finish_month.iloc[0]-scen.finish_month.iloc[2]:.1f} months, so the timeline or target needs to be reset with the sponsor.**",
 [f"**{int(site.underperform.sum())} of {len(site)} sites** enroll below half the target rate of 1 patient per active month.",
  f"**Recent pace:** {recent:.0f} patients per month over the last three months.",
  f"**Site risk is predictable at activation:** cross-validated AUC {auc[best]:.2f} ({best}); the 15 highest-risk sites contain {cap:.0%} of the underperformers.",
  f"**Retention:** {drop.dropout_pct:.0f}% of enrolled patients dropped out."],
 ["Reset the timeline with the sponsor now, and add sites plus a rescue plan in parallel to limit the slip.","Use the site-risk score in feasibility to choose better sites.","Review recruitment support weekly until the gap to plan closes."],
 "1. Generate a reproducible simulated trial (`generate_data.py`).\n2. Compute site metrics, cumulative enrollment and dropout with SQL (DuckDB).\n3. Project completion under three transparent scenarios.\n4. Predict site underperformance from activation-time features with 5-fold CV (see `ML_EXPLAINED.md`).",
 SRC,[("generate_data.py","Builds the simulated data"),("analysis.py","Pipeline"),("queries.sql","SQL"),("ML_EXPLAINED.md","Plain-English guide + interview Q&A"),("dashboard.html","Interactive dashboard"),("charts/","Four charts"),("excel/","Formula dashboard + native PivotTables"),("data/","Inputs and outputs")],
 "pip install pandas numpy scikit-learn matplotlib plotly xlsxwriter duckdb\npython generate_data.py && python analysis.py",synthetic=True,
 caveat="Simulated. Site traits were linked to enrollment in the generator, so the model shows the method, not real drivers. Scenario projections are month-by-month rate arithmetic with stated assumptions: 12 new sites at the average rate after a 3-month activation, and underperformers closing half their gap to target after 2 months.")
print("DONE")
