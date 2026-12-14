import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,pandas as pd,numpy as np
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,'axes.edgecolor':'#bac8cd','text.color':'#152d46'})
a,b=[pd.read_parquet('ailsntua/QEvasion/'+s+'.parquet') for s in ['train','test']]
names=['Clear Reply','Ambivalent','Clear Non-Reply']
colors=['#21689b','#16857a','#cc7332']
fig,(l,r)=plt.subplots(1,2,figsize=(10.6,4.1),layout='constrained',gridspec_kw={'width_ratios':[1,1.14]})
for ax in l,r:
    ax.grid(axis='x',alpha=.25);ax.tick_params(length=0);ax.invert_yaxis()
for i,s in enumerate([a,b]):
    f=s.clarity_label.value_counts()[names]
    bars=l.barh(np.arange(3)+i*.33,f*100/len(s),.31,color=colors[i],label=['train','test'][i])
    l.bar_label(bars,fmt='%.1f%%',padding=4,fontsize=11)
l.set(yticks=np.arange(3)+.165,yticklabels=names,xlim=(0,87),xlabel='Share of split (%)')
l.legend(loc='lower right',frameon=False);l.set_title('Clarity label',fontweight='bold',pad=12)
f=a.evasion_label.value_counts()
bars=r.barh(f.index,f,color=[colors[names.index(a.loc[a.evasion_label==s,'clarity_label'].iloc[0])] for s in f.index])
r.bar_label(bars,padding=4);r.set(xlim=(0,1280),xlabel='Training samples')
r.set_title('Evasion label  /  train only',fontweight='bold',pad=12)
fig.savefig('labels.png')
fig,axes=plt.subplots(1,2,figsize=(10.6,3.6),layout='constrained')
for ax,k,title in zip(axes,['question','interview_answer'],['Question','Interview answer']):
    data=[a.loc[a.clarity_label==s,k].str.split().str.len() for s in names]
    print(k,[(round(x.mean(),2),x.median(),x.max()) for x in data])
    bp=ax.boxplot(data,orientation='horizontal',patch_artist=True,showfliers=True,flierprops=dict(markersize=2,alpha=.45),widths=.54,medianprops=dict(color='black',linewidth=1.8))
    for patch,color in zip(bp['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.7)
    ax.set(yticks=[1,2,3],yticklabels=names,xlabel='Words (whitespace split)')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.25);ax.set_title(title+'  /  train',fontweight='bold')
fig.savefig('lengths.png')
