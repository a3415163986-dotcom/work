from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
root=Path(__file__).resolve().parent
eff=root/'efficiency'
if not (eff/'summary.csv').exists():
    eff=root/'checked_results'
data=pd.read_csv(eff/'predictions.csv')
assert len(data)==5463*14
for seed in [42,43,44]:
    subset=lambda k:set(np.loadtxt(eff/f'ids_{k}_{seed}.txt',dtype=int))
    assert subset(10)<subset(30)
metrics=json.loads((eff/'metrics.json').read_text())
for rec in metrics:
    for name in ('base','adapt'):
        x=data[(data.share==rec['share'])&(data.seed==rec['seed'])&(data.model==name)]
        assert x.id.nunique()==5463 and np.allclose(x.p0+x.p1,1)
        assert np.isclose(rec[name+'_f1'],f1_score(x.gold,x.prediction,average='macro'))
        assert np.isclose(rec[name+'_acc'],accuracy_score(x.gold,x.prediction))
def paired(d,by):
    z=d.pivot(index='id',columns=by,values='prediction')
    y=d.drop_duplicates('id').set_index('id').gold
    print(pd.crosstab(z.iloc[:,0]==y,z.iloc[:,1]==y))
print('100% adapted (rows) and baseline (columns)')
paired(data[data.share==100],'model')
print('Seed 42: 30% (rows) and 100% (columns)')
paired(data[(data.share>10)&(data.seed==42)&(data.model=='adapt')],'share')
a,b=[pd.read_parquet(root/'ailsntua'/'QEvasion'/(s+'.parquet')) for s in ('train','test')]
z=pd.read_csv(root/'results'/'predictions.csv')
p=z[z.model=='MiniLM + features'].reset_index(drop=True)
for g in [b.interview_answer.str.split().str.len()<=300,b.url.isin(a.url)]:
    for sel in [g,~g]:
        x=p[sel];print(len(x),int((x.gold==2).sum()),accuracy_score(x.gold,x.prediction),f1_score(x.gold,x.prediction,average='macro'))
print('All predictions and reported scores verified.')
