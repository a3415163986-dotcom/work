import pandas as pd,json
from sklearn.metrics import f1_score
t=pd.read_parquet('ailsntua/QEvasion/test.parquet')
p=pd.read_csv('run1/predictions.csv');p=p[p.model=='MiniLM + features'].set_index('id')
for g in [t.interview_answer.str.split().str.len()<=300,t.interview_answer.str.split().str.len()>300]:
 z=p[g];print(len(z),f1_score(z.gold,z.prediction,average='macro'),(z.gold==z.prediction).mean())
for k,m in json.load(open('run1/metrics.json')).items():print(k,[round(v['f1-score'],4) for i,v in m['report'].items() if i.isnumeric()])
for i,r in p[p.gold!=p.prediction].iterrows():
 x=t.loc[i]
 if len(x.interview_answer)<240:print(i,r.gold,r.prediction,x.question,'/',x.interview_answer)

