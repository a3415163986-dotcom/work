import os,sys,time,json,random,re,platform,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OPENBLAS_NUM_THREADS="2",HF_HUB_OFFLINE="1")
import numpy as np,pandas as pd,sklearn,onnxruntime as ort
from datasets import load_dataset
from tokenizers import Tokenizer
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize,StandardScaler
from scipy.sparse import hstack,csr_matrix
start=time.perf_counter()
out=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
out.mkdir(exist_ok=True)
cfg=json.load(open('config.json'))
seed=cfg['seed']
random.seed(seed); np.random.seed(seed); ort.set_seed(seed)
def log(*x):
    with (out/'training.log').open('a',encoding='utf8') as f:
        print(*x,file=f)
(out/'training.log').write_text('')
print('QEvasion  |  load_dataset("ailsntua/QEvasion")',flush=True)
env=f"Python {platform.python_version()}   sklearn {sklearn.__version__}   ONNX Runtime {ort.__version__}   CPU"
log(env)
dataset = load_dataset("ailsntua/QEvasion")
names = ["Clear Reply","Ambivalent","Clear Non-Reply"]
mapping = {name:i for i,name in enumerate(names)}
def adapt(d,qe=True):
    return pd.DataFrame(dict(text_a=d.question,text_b=d.interview_answer if qe else d.sentence,
        label=d.clarity_label.map(mapping) if qe else d.label,group=d.url if qe else d.question))
raw=[dataset[k].to_pandas() for k in ('train','test')]
a,b=map(adapt,raw)
c,d=[adapt(pd.read_parquet('data/q'+k),False) for k in ('train','validation')]
audit=[]
for x in (a,b,c,d):
    lens=x[['text_a','text_b']].apply(lambda z:z.str.split().str.len())
    audit.append([len(x),int((x.isna().any(axis=1)|(lens==0).any(axis=1)).sum()),*lens.mean().round(2),int(x.duplicated(['text_a','text_b']).sum())])
log(audit)
for x in raw:
    log(x.rename(columns={x.columns[7]:'summary',x.columns[8]:'prediction'}).isna().mean().to_dict())
log('URL overlap',len(set(a.group)&set(b.group)),'pairs',len(a.merge(b,on=['text_a','text_b'])))
log(raw[0].president.value_counts())
lines=['>>> dataset = load_dataset("ailsntua/QEvasion")',f'train {raw[0].shape}   test {raw[1].shape}   |   question + interview_answer','>>> mapping = {name:i for i,name in enumerate(names)}','ID  clarity_label       train    test']
for i,n in enumerate(names):lines.append(f'{i}   {n:<18}{(a.label==i).sum():>6}{(b.label==i).sum():>8}')
lines+=['>>> len(set(a.group) & set(b.group))',str(len(set(a.group)&set(b.group)))+' shared interview URLs']
(out/'load.txt').write_text('\n'.join(lines));log('\n'.join(lines))
print(env)
print(f'Train {a.shape[0]}   Test {b.shape[0]}   |   question + interview_answer')
print('\n'.join(lines[3:7]))
print(lines[-1])
print('Training TF-IDF and MiniLM ...',flush=True)
stats={};preds=[];listing=[env,'Model                 Acc.   Macro-P Macro-R Macro-F1    sec   iter']
def result(tag,x,p,t,it=0,dim=0):
    y=x.label.to_numpy();z=p.argmax(1);r=classification_report(y,z,output_dict=True,zero_division=0)
    m=r['macro avg'];vals=[accuracy_score(y,z),m['precision'],m['recall'],m['f1-score']]
    cm=confusion_matrix(y,z).tolist()
    stats[tag]=dict(scores=vals,report=r,cm=cm,dim=dim,seconds=round(time.perf_counter()-t,2),iters=int(it))
    row=f"{tag:<20}"+''.join(f"{v:8.4f}" for v in vals)+f" {stats[tag]['seconds']:7.2f} {it:5d}"
    listing.append(row);log(row,cm,dim)
    f=pd.DataFrame(dict(model=tag,id=x.index,gold=y,prediction=z))
    for i in range(p.shape[1]):f['p'+str(i)]=p[:,i]
    preds.append(f)
def fit(tag,X,Y,u,v,t):
    clf=LogisticRegression(alpha=1/cfg['C'],class_weight='balanced',random_state=seed,max_iter=500).fit(X,u.label)
    result(tag,v,clf.predict_proba(Y),t,clf.n_iter_[0],X.shape[1])
    return clf
for tag,u,v in [('Majority',a,b),('QNLI-majority',c,d)]:
    result(tag,v,np.tile(np.eye(u.label.nunique())[u.label.mode()[0]],(len(v),1)),time.perf_counter())
def pair(x):return x.text_a+' [SEP] '+x.text_b
for k in (1,2):
    t=time.perf_counter();vec=TfidfVectorizer(ngram_range=(1,k),min_df=2,sublinear_tf=True)
    X=vec.fit_transform(pair(a));Y=vec.transform(pair(b))
    clf=fit('TF-IDF 1-'+str(k),X,Y,a,b,t)
    for w in clf.coef_:log(vec.get_feature_names_out()[w.argsort()[-10:]])
t=time.perf_counter()
prob=clf.predict_proba(vec.transform(pair(d)))
result('Direct',d,np.c_[prob[:,0],prob[:,1:].sum(1)],t)
t=time.perf_counter()
tok=Tokenizer.from_file('data/tokenizer')
tok.enable_truncation(max_length=cfg['max_length']);tok.enable_padding()
opt=ort.SessionOptions();opt.intra_op_num_threads=6
session=ort.InferenceSession('data/model',opt,providers=['CPUExecutionProvider'])
def encode(text):
    uniq=sorted(set(text),key=lambda s:(len(s),s));emb={}
    batch=cfg['batch']
    for i in range(0,len(uniq),batch):
        part=uniq[i:i+batch];enc=tok.encode_batch(part)
        ids,mask,typ=[np.array([getattr(e,key) for e in enc],dtype='int64') for key in ['ids','attention_mask','type_ids']]
        h=session.run(None,dict(input_ids=ids,attention_mask=mask,token_type_ids=typ))[0]
        emb.update(zip(part,normalize((h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None])))
        if i%800==0:log('encoded',i,len(uniq))
    return np.stack([emb[s] for s in text])
allx=pd.concat([a,b]);q=encode(allx.text_a);ans=encode(allx.text_b)
Z=np.c_[q,ans];fit('MiniLM',Z[:len(a)],Z[len(a):],a,b,t)
def features(x):
    rows=[]
    for u,v in zip(x.text_a,x.text_b):
        u,v=u.lower(),v.lower()
        A,B=[set(re.findall(r'\w+',s))-ENGLISH_STOP_WORDS for s in (u,v)]
        rows.append([np.log1p(len(u.split())),np.log1p(len(v.split())),len(A&B)/max(len(A),1),len(A&B)/max(len(A|B),1),int('?' in v),int(bool(re.search(r"\b(yes|no|absolutely|certainly)\b",v[:80]))),int(bool(re.search(r"don't know|not going to|can't comment|cannot comment|no comment|not sure|won't comment",v)))])
    return np.array(rows)
F=features(allx);F=StandardScaler().fit(F[:len(a)]).transform(F)
Z=np.c_[Z,abs(q-ans),q*ans,F]
fit('MiniLM + features',Z[:len(a)],Z[len(a):],a,b,t)
t=time.perf_counter();vec=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=60000,sublinear_tf=True)
X=vec.fit_transform(pair(c));Y=vec.transform(pair(d))
fit('QNLI-TFIDF',X,Y,c,d,t)
t=time.perf_counter()
def match(x):
    return np.array([[len(A&B)/max(1,len(A)),len(A&B)/max(1,len(B)),len(A&B)/max(1,len(A|B))] for A,B in ((set(re.findall(r'\w+',u.lower()))-ENGLISH_STOP_WORDS,set(re.findall(r'\w+',v.lower()))-ENGLISH_STOP_WORDS) for u,v in zip(x.text_a,x.text_b))])
f,g=match(c),match(d)
fit('QNLI-adapted',hstack([X,f]),hstack([Y,g]),c,d,t)
pred=pd.concat(preds);pred.to_csv(out/'predictions.csv',index=False,float_format='%.9f')
digest=hashlib.sha256((out/'predictions.csv').read_bytes()).hexdigest()
listing.extend([f'Elapsed {time.perf_counter()-start:.2f} s   |   metrics.json   predictions.csv',f'SHA256 {digest[:32]}...'])
(out/'metrics.json').write_text(json.dumps(stats,indent=2))
(out/'results.txt').write_text('\n'.join(listing))
log(listing[-2:],digest)

print('\n'.join(listing[:-1]))
print('Predictions match run1:',digest==hashlib.sha256(Path('run1/predictions.csv').read_bytes()).hexdigest())
