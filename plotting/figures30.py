from common30 import *
import os,shutil
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Patch
from matplotlib.lines import Line2D
from PIL import Image
F=O/'reproduced_figures';F.mkdir(exist_ok=True)
OLD=O/'plotting_inputs'
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':9.2,'axes.titlesize':9.2,'axes.labelsize':9.2,'xtick.labelsize':8.3,'ytick.labelsize':8.3,'legend.fontsize':8.2,'axes.linewidth':.7,'lines.linewidth':1.15,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
blue='#276b8b';gold='#aa7845';green='#48856d';gray='#737d85';purple='#8b5c87';W=190/25.4
pro=[];ann_checks=[]
ERR={'elinewidth':1.05,'capsize':3.2,'capthick':1.0}
def rows(stem):
 src=OLD/(stem+'.csv');dst=F/src.name;shutil.copy2(src,dst)
 return list(csv.DictReader(dst.open(encoding='utf8')))
def finish(fig,name,kind='RESULT',source_extra=None):
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 for ax,text,lines,label in getattr(fig,'_audit_annotations',[]):
  box=text.get_window_extent(renderer).expanded(1.04,1.12)
  hits=[line.get_label() for line in lines if line.get_path().transformed(line.get_transform()).intersects_bbox(box,filled=False)]
  assert not hits,(label,hits)
  ann_checks.append({'label':label,'text_does_not_intersect_any_data_curve':True,'text_bbox_display_pixels':list(map(float,box.bounds))})
 for ext in ['svg','pdf']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',pad_inches=.035)
 for dpi,suffix in [(600,'.png'),(1000,'_1000dpi.png')]:fig.savefig(F/(name+suffix),dpi=dpi,bbox_inches='tight',pad_inches=.035)
 # A small internal view supports actual visual QA without changing delivered plots.
 fig.savefig(R/(name+'_review.png'),dpi=160,bbox_inches='tight',pad_inches=.035)
 plt.close(fig)
 src=OLD/(name+'.csv');dst=F/(name+'.csv');assert sha(src)==sha(dst)
 outputs={x:sha(F/(name+x)) for x in ['.svg','.pdf','.png','_1000dpi.png']}
 pro.append({'figure':name,'class':kind,'source_CSV':str(src.relative_to(P)),'source_CSV_SHA256':sha(src),'copied_CSV_SHA256':sha(dst),'experimental_data_changes':0,'outputs':outputs,'script':'figures30.py','script_SHA256':sha(__file__),'vector_delivery':'PDF with embedded fonts; editable text SVG; not raster-in-SVG','target_width_mm':190,'error_bar_policy':'unchanged recorded ranges; SD and paired bootstrap intervals kept distinct','new_training':0,'new_forward':0,'new_scoring':0})
# 1. The same filled array branches into two paths; complete history only supplies moments.
name='figure1_normalization_paths';a=rows(name);fig,ax=plt.subplots(figsize=(W,3.35));ax.set(xlim=(-.1,13),ylim=(-.12,6.08));ax.axis('off')
nodes=[(q['node'],float(q['x']),float(q['y'])) for q in a]
labels={
 0:'Available history\n'+r'$x,m$',1:'Shared filled input\n'+r'$x_{\mathrm{imp}}$',2:'Complete history\nOFFLINE only',
 3:'Actual statistics\n'+r'$\mu_1,\sigma_1$',4:'Reference statistics\n'+r'$\mu_0,\sigma_0$',
 5:'Normalize\n'+r'$z_1=(x_{\mathrm{imp}}-\mu_1)/\sigma_1$',6:'Normalize\n'+r'$z_0=(x_{\mathrm{imp}}-\mu_0)/\sigma_0$',
 7:'Frozen backbone\n'+r'$q_1=f_\theta(z_1)$',8:'Frozen backbone\n'+r'$q_0=f_\theta(z_0)$',
 9:'Inverse transform\n'+r'$p_1=\sigma_1q_1+\mu_1$',10:'Inverse transform\n'+r'$p_0=\sigma_0q_0+\mu_0$'}
for i,(_,x,y) in enumerate(nodes):
 w=2.60 if x==4.9 else 2.35;h=.84
 ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.045',facecolor='white',edgecolor=blue,lw=.75));ax.text(x,y,labels[i],ha='center',va='center',fontsize=9)
def arr(p,q,style='-'):ax.annotate('',xy=q,xytext=p,arrowprops={'arrowstyle':'->','lw':.85,'color':blue,'linestyle':style,'connectionstyle':'arc3,rad=0'})
arr((1.25,5.02),(1.25,3.48));ax.text(.03,4.18,'Window-local\nLOCF',fontsize=8.3)
arr((2.48,3),(3.52,4.1));arr((2.48,3),(3.52,1.9))
for y in [4.1,1.9]:arr((6.27,y),(6.9,y));arr((9.4,y),(10.16,y))
arr((2.48,5.5),(3.52,5.5));arr((2.48,.5),(3.52,.5));arr((4.9,5.05),(4.9,4.57),'--');arr((4.9,.95),(4.9,1.43),'--')
for y in [5.5,.5]:ax.plot([6.25,11.4],[y,y],ls='--',lw=.75,color=gray);arr((11.4,y),(11.4,4.57 if y>3 else 1.43),'--')
ax.plot([8.15,8.15],[2.37,3.63],ls=':',lw=.7,color=gray);ax.text(8.29,3,'Same frozen\nweights '+r'$\theta$',fontsize=8.8,va='center');fig.tight_layout(pad=.15);finish(fig,name,'EXPLANATORY')
# 2. SD of three path-norm seed summaries versus the saved paired-block intervals.
name='figure2_error_cancellation';a=rows(name);fig,axes=plt.subplots(1,2,figsize=(W,2.9),layout='constrained');keys=['A','B','C','delta_p']
axes[0].bar(range(4),[np.mean([float(q[k]) for q in a]) for k in keys],yerr=[np.std([float(q[k]) for q in a],ddof=1) for k in keys],color=[blue,gold,green,'#243e50'],edgecolor='black',linewidth=.35,error_kw=ERR)
axes[0].set_xticks(range(4),[r'$A$',r'$B$',r'$C_{\mathrm{path}}$',r'$\Delta p$']);axes[0].set(title='(a) Path magnitudes (mean ± SD)',ylabel='Mean sample-channel horizon L2 norm')
y=np.array([float(q['extra_MSE']) for q in a]);lo=np.array([float(q['CI_low']) for q in a]);hi=np.array([float(q['CI_high']) for q in a]);axes[1].errorbar(range(3),y,yerr=[y-lo,hi-y],fmt='o',color=blue,markersize=4.3,**ERR);axes[1].set_xticks(range(3),[q['seed'] for q in a]);axes[1].set(title='(b) Signed forecast-loss difference',xlabel='Seed',ylabel=r'Signed $\Delta\mathrm{MSE}$');axes[1].axhline(0,color=gray,lw=.7);axes[1].set_xlim(-.4,2.4);finish(fig,name)
# 3. Identical categorical x positions, no artificial vertical displacement.
name='figure3_matched_forecasts';a=rows(name);conds=['clean','point30','block30','early','middle','late'];styles=[('M0',gray,'o','-'),('M1',gold,'s','--'),('M2',blue,'^','-'),('M3',green,'D',':'),('M4',purple,'v','-.')]
fig,axs=plt.subplots(2,2,figsize=(W,4.7));handles=[]
for ax,(ds,bb),letter in zip(axs.ravel(),[(d,b) for d in ['ETTh1','Weather'] for b in ['DLinear','PatchTST']],'abcd'):
 for z,(method,col,mark,ls) in enumerate(styles):
  q=[[float(v['MSE']) for v in a if (v['dataset'],v['backbone'],v['method'],v['condition'])==(ds,bb,method,c)] for c in conds];assert all(len(v)==3 for v in q)
  h=ax.errorbar(range(6),[np.mean(v) for v in q],yerr=[np.std(v,ddof=1) for v in q],label=method,marker=mark,color=col,ls=ls,markersize=4.0,markerfacecolor='white' if method in ['M3','M4'] else col,zorder=3+z,**ERR)
  if letter=='a':handles.append(h)
 ax.set(title=f'({letter}) {ds} / {bb}',ylabel='Forecast MSE');ax.set_xticks(range(6),['Clean','Point','Block','Early','Middle','Late'],rotation=20)
fig.legend(handles,[v[0] for v in styles],loc='upper center',ncol=5,bbox_to_anchor=(.5,1.005),frameon=False);fig.tight_layout(rect=(0,0,1,.94),pad=.5);finish(fig,name)
# 4. Random-mask sample variance and fixed-location moment error are separate rows.
name='figure4_statistic_reliability';a=rows(name);ratios={'ETTh1':4.229935045081266,'Weather':13.559212834393739,'ETTm2':9.4488097617911};fig,axs=plt.subplots(2,3,figsize=(W,4.1))
for j,ds in enumerate(['ETTh1','Weather','ETTm2']):
 q=[next(v for v in a if v['dataset']==ds and v['condition']==c) for c in conds[1:]];ax=axs[0,j]
 for off,key,label,col,hatch in [(-.18,'mu_variance','Mean',blue,''),(.18,'scale_variance','Scale',gold,'//')]:ax.bar(np.arange(2)+off,[float(v[key]) for v in q[:2]],.36,color=col,label=label,hatch=hatch,edgecolor='black',linewidth=.3)
 ax.set_xticks(range(2),['Point','Block']);ax.set(title=f'({chr(97+j)}) {ds}',ylabel='Within-window estimate variance');ax.set_ylim(0,ax.get_ylim()[1]*1.60);ax.text(.97,.96,f'Mean variance ratio\n{ratios[ds]:.2f}'+r'$\times$',transform=ax.transAxes,ha='right',va='top',fontsize=8.4)
 ax=axs[1,j]
 for off,key,col,hatch in [(-.18,'mu_MSE',blue,''),(.18,'scale_MSE',gold,'//')]:ax.bar(np.arange(5)+off,[float(v[key]) for v in q],.36,color=col,hatch=hatch,edgecolor='black',linewidth=.3)
 ax.set_xticks(range(5),['Point','Block','Early','Middle','Late'],rotation=25);ax.set(title=f'({chr(100+j)}) Estimation error',ylabel='Statistic estimation MSE')
fig.legend(handles=[Patch(facecolor=blue,edgecolor='black',lw=.3,label='Mean'),Patch(facecolor=gold,edgecolor='black',lw=.3,hatch='//',label='Scale')],loc='upper center',ncol=2,bbox_to_anchor=(.5,1.015),frameon=False);fig.tight_layout(rect=(0,0,1,.94),pad=.45);finish(fig,name)
# 5. Place annotation text in genuinely blank space; retain every gain and SD.
name='figure5_objective_selection';a=rows(name);fig=plt.figure(figsize=(W,5.1),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1,1.25]);axes=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])];fig._audit_annotations=[]
for ax,obj in zip(axes[:2],['moment','forecast DLinear H96']):
 curves=[]
 for ds,col,mark,ls in zip(['ETTh1','Weather','ETTm2'],[blue,gold,green],['o','s','^'],['-','--','-.']):
  q=[v for v in a if v['source']==ds and v['objective']==obj];line,=ax.plot(range(4),[float(v['score']) for v in q],marker=mark,ls=ls,color=col,markersize=4,label=ds);curves.append(line)
 ax.set_xticks(range(4),['0','8','32','96']);ax.set(xlabel=r'$\kappa$',ylabel='Validation risk')
 if obj=='moment':ax.set_yscale('log');ax.legend(loc='upper left',frameon=False,fontsize=8)
 else:ax.legend(loc='center right',frameon=False,fontsize=8)
 val=float(next(v['score'] for v in a if v['source']=='ETTm2' and v['objective']==obj and v['kappa']=='0'))
 t=ax.text(.64,.20,r'ETTm2: $\kappa=0$ selected',transform=ax.transAxes,ha='center',va='center',color=green,fontsize=8.3)
 ax.annotate('',xy=(0,val),xytext=(.45,.17),textcoords='axes fraction',arrowprops={'arrowstyle':'->','lw':.7,'color':green})
 fig._audit_annotations.append((ax,t,curves,'Figure5 '+obj))
axes[0].set_title('(a) Moment-estimation risk');axes[1].set_title('(b) Downstream forecast risk\nDLinear H96')
g=[v for v in a if v['objective']=='paired actual six-condition gain vs kappa0']
for i,v in enumerate(g):
 value=float(v['score'])*100;sd=float(v['seed_SD'])*100;col=blue if v['stage']=='Historical exploration' else gold
 axes[2].barh(i,value,xerr=sd,color=col,edgecolor=col,linewidth=.4,height=.72,error_kw=ERR)
 if value==0:axes[2].plot(0,i,'o',color=gold,markersize=4);axes[2].text(-.22,i,r'$\kappa=0$: same checkpoint',ha='right',va='center',fontsize=8.1)
axes[2].set_yticks(range(len(g)),[v['source'] for v in g]);axes[2].invert_yaxis();axes[2].axvline(0,color='black',lw=.7);axes[2].axvline(2,color=gray,ls='--',lw=.8);axes[2].set(xlabel='Paired relative MSE improvement (%)',title=r'(c) Forecast-selected M4 versus $\kappa=0$');axes[2].legend(handles=[Patch(color=blue,label='Historical exploration'),Patch(color=gold,label='Prospective ETTm2')],loc='lower right',frameon=False,fontsize=8);finish(fig,name)
# 6. No additional error bars or trend lines; original seed effects only.
name='figure6_independent_confirmation';a=rows(name);fig,axes=plt.subplots(1,2,figsize=(W,3.15),layout='constrained');labels=['DLinear H96\nPrimary','DLinear H192\nSecondary','PatchTST H96\nSecondary']
for j,(bb,horizon) in enumerate([('DLinear',96),('DLinear',192),('PatchTST',96)]):
 q=[v for v in a if v['backbone']==bb and int(v['H'])==horizon];assert len(q)==3
 for i,v in enumerate(q):
  for ax,key in zip(axes,['H1_relative_extra','H2_relative_gain']):ax.scatter(j+(i-1)*.09,100*float(v[key]),color=blue if j==0 else gold,marker='o' if j==0 else 'D',s=19,zorder=4)
for ax in axes:
 ax.axhline(2,color=gray,ls='--',lw=.8,label='2% practical-effect criterion');ax.axhline(0,color='black',lw=.65);ax.axvspan(-.42,.42,color='#f1f5f7',zorder=0);ax.set_xticks(range(3),labels);ax.legend(loc='upper left',frameon=False,fontsize=7.9);ax.set_xlim(-.5,2.35)
axes[0].set(title='(a) Terminal statistic-path effect',ylabel='Relative extra MSE (%)');axes[1].set(title=r'(b) Selected M4 versus $\kappa=0$',ylabel='Relative MSE improvement (%)')
axes[1].text(.28,.36,'DLinear zeros:\nsame checkpoint',transform=axes[1].transAxes,ha='center',va='center',fontsize=8.3)
for target,start in [(0,(.22,.29)),(1,(.40,.29))]:axes[1].annotate('',xy=(target,0),xytext=start,textcoords='axes fraction',arrowprops={'arrowstyle':'->','lw':.7,'color':'black'})
finish(fig,name)
# S1. Historical pressure, not matched-training or additional confirmation.
name='supplementary_pressure';a=rows(name);fig,axs=plt.subplots(2,2,figsize=(W,4.6))
for ax,(ds,bb),letter in zip(axs.ravel(),[(d,b) for d in ['ETTh1','Weather'] for b in ['DLinear','PatchTST']],'abcd'):
 for method,col,mark,ls in [('N0',gray,'o','-'),('N1',gold,'s','--'),('N2',blue,'^','-'),('N3',green,'D',':')]:
  q=sorted([v for v in a if v['dataset']==ds and v['backbone']==bb and v['normalization']==method],key=lambda v:float(v['rate']));ax.plot([float(v['rate']) for v in q],[float(v['MSE']) for v in q],label=method,color=col,marker=mark,ls=ls,markersize=3.8)
 ax.axvspan(30,90,color='#eeeeee',zorder=-1);ax.set(title=f'({letter}) {ds} / {bb}',xlabel='Nominal timeline missingness (%)',ylabel='Forecast MSE');ax.legend(frameon=False,fontsize=7.8)
fig.tight_layout(pad=.5);finish(fig,name)
save(F/'provenance.json',pro);save(R/'annotation_geometry_validation.json',ann_checks)
shutil.copy2(__file__,F/'figures30.py');shutil.copy2(R/'common30.py',F/'common30.py')
save(F/'file_hashes.json',{f.name:sha(f) for f in F.iterdir() if f.is_file() and f.name!='file_hashes.json'})
print('SEVEN_FIGURES_RENDERED',len(pro),'CSV_CHANGES',0,'ANNOTATION_DATA_INTERSECTIONS',0)
