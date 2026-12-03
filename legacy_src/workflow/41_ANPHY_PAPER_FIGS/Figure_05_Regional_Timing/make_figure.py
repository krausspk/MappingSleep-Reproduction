"""28-night extension of the original lag procedure, using one fixed R1."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import ast,sys,json,hashlib,csv
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(os.path.abspath(__file__)).parent
BASE=ROOT.parent.parent/'40_ANPHY_VORARBEITEN'
sys.path.insert(0,str(BASE/'09_BESTAETIGUNG_STARTBEREIT'));import analyze as a
OLD=BASE/'03_R1_ZEITVERLAEUFE/r1_temporal.py'
# Reuse unchanged computational functions, without old module's import/main work.
functions={'regional_curves','design','affine','correlation','lag_analysis'}
tree=ast.parse(OLD.read_text(encoding='utf-8'))
namespace={'np':np,'MAX_LAG':10}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in functions],type_ignores=[]),str(OLD),'exec'),namespace)
regional_curves=namespace['regional_curves'];lag_analysis=namespace['lag_analysis']
DEV={'EPCTL11','EPCTL14','EPCTL25','EPCTL29','EPCTL07','EPCTL18','EPCTL05'}
COLORS={'development':'#cb7d20','confirmation':'#256b9c'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    refpath=BASE/'09_BESTAETIGUNG_STARTBEREIT/Referenz.npz'
    with np.load(refpath) as z:channels=z['channels'].tolist();loading=z['loading'].copy();xyz=z['xyz'].copy()
    people=[];curves={};profiles=[];diffprofiles=[]
    for path in sorted(a.INPUT.glob('EPCTL*/C1_frozen.npz')):
        subject=path.parent.name;x,stages=a.load_person(subject,channels)
        front,temp,wn,wp=regional_curves(x,loading)
        primary=lag_analysis(front,temp)
        da=np.r_[np.nan,np.diff(front)];db=np.r_[np.nan,np.diff(temp)]
        difference=lag_analysis(da,db)
        scored=lag_analysis(front,temp,eligible=np.isin(stages,a.STAGES))
        people.append(dict(subject=subject,cohort='development' if subject in DEV else 'confirmation',
            primary=primary,first_differences=difference,scored_only=scored,input_sha256=sha(path)))
        if not primary.get('insufficient'):profiles.append(primary['correlations'])
        if not difference.get('insufficient'):diffprofiles.append(difference['correlations'])
        curves[subject+'_front']=front;curves[subject+'_temp']=temp
    assert len(people)==28
    # Known delays verify polarity and the unchanged temporal holdout pipeline.
    rng=np.random.default_rng(42);controls=[]
    for shift in [-2,0,2]:
        driver=lfilter([1],[1,-.8],rng.normal(size=1200))
        response=np.full(1200,np.nan)
        if shift>0:response[shift:]=1.3*driver[:-shift]
        elif shift<0:response[:shift]=1.3*driver[-shift:]
        else:response=2.7+1.3*driver
        response+=rng.normal(0,.02,1200)
        r=lag_analysis(driver,response)
        assert r['in_sample_best_lag_seconds']==shift*30
        assert all(f['selected_lag_seconds']==shift*30 for f in r['folds'] if not f.get('skipped'))
        controls.append(dict(embedded_seconds=shift*30,recovered_seconds=r['in_sample_best_lag_seconds']))
    # A missing epoch must remove nearby complete search windows; never concatenate.
    driver=np.arange(60,dtype=float);driver[30]=np.nan
    targets,_,_,_=namespace['design'](driver,driver)
    assert not np.any((targets>=20)&(targets<=40))
    profiles=np.array(profiles);diffprofiles=np.array(diffprofiles);lags=np.arange(-10,11)*.5
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(10,8.4))
    axmap=fig.add_axes([.055,.555,.27,.30]);axcorr=fig.add_axes([.43,.56,.535,.31])
    axlag=fig.add_axes([.09,.335,.875,.13]);axgain=fig.add_axes([.09,.14,.875,.13])
    center=np.linalg.lstsq(np.column_stack([2*xyz,np.ones(len(xyz))]),(xyz**2).sum(1),rcond=None)[0][:3]
    rel=xyz-center;theta=np.arccos(np.clip(rel[:,2]/np.linalg.norm(rel,axis=1),-1,1))
    pos=np.column_stack([-rel[:,1],rel[:,0]])*(theta/np.maximum(np.linalg.norm(rel[:,:2],axis=1),1e-9))[:,None]
    pos/=np.max(np.linalg.norm(pos,axis=1))
    signed=wp-wn;limit=np.ceil(np.max(np.abs(signed))*100)/100
    im,_=mne.viz.plot_topomap(signed,pos,axes=axmap,show=False,vlim=(-limit,limit),cmap='PRGn',
        sensors=True,contours=0,extrapolate='head',sphere=(0,0,0,1.05))
    # Restore positions after MNE's layout changes.
    axmap.set_position([.055,.555,.27,.30]);axcorr.set_position([.43,.56,.535,.31])
    axlag.set_position([.09,.335,.875,.13]);axgain.set_position([.09,.14,.875,.13])
    ca=fig.add_axes([.075,.525,.23,.012]);cb=fig.colorbar(im,cax=ca,orientation='horizontal')
    cb.set_label('Signed regional weight',fontsize=8,labelpad=2);cb.ax.tick_params(labelsize=7)
    axmap.set_title('Fixed regional weights',fontsize=11,pad=5)
    for p in people:
        r=p['primary']
        if not r.get('insufficient'):axcorr.plot(lags,r['correlations'],color=COLORS[p['cohort']],alpha=.28,lw=.7)
    axcorr.plot(lags,np.median(profiles,axis=0),color='#172c42',lw=2,label='Median: original curves')
    axcorr.plot(lags,np.median(diffprofiles,axis=0),color='black',ls='--',lw=1.5,label='Median: first differences')
    axcorr.axvline(0,color='.5',lw=.7);axcorr.set(xlim=(-5,5),ylim=(-1.02,1.02),xlabel='Lag (min); positive = temporal follows frontal',ylabel='Pearson correlation',title='Cross-correlation across nights')
    axcorr.legend(fontsize=8,loc='lower left',frameon=False);axcorr.grid(alpha=.15)
    skipped=0;folds=[];gains=[]
    for i,p in enumerate(people):
        color=COLORS[p['cohort']];marker='^' if p['cohort']=='development' else 'o'
        for j,f in enumerate(p['primary'].get('folds',[])):
            if f.get('skipped'):skipped+=1;continue
            axlag.scatter(i+(j-1.5)*.14,f['selected_lag_seconds']/60,c=color,marker=marker,s=18,zorder=3)
            folds.append(f['selected_lag_seconds'])
        gain=p['primary'].get('blocked_test_error_reduction')
        if gain is not None:axgain.scatter(i,gain*100,c=color,marker=marker,s=27,zorder=3);gains.append(gain)
    axlag.axhline(0,color='.5',lw=.7);axlag.set(ylim=(-5.3,5.3),ylabel='Selected lag (min)',title='Time-block validation: four held-out quarters per night')
    axgain.axhline(0,color='.5',lw=.7);axgain.set(ylabel='Test error reduction (%)',xlabel='Person / night')
    if gains and np.max(np.abs(gains))<.005:axgain.set_ylim(-1,1)
    for ax in [axlag,axgain]:ax.set_xlim(-.6,27.6);ax.grid(axis='y',alpha=.15)
    axlag.set_xticks(range(28));axlag.set_xticklabels([])
    axgain.set_xticks(range(28));axgain.set_xticklabels([p['subject'].replace('EPCTL','') for p in people],rotation=90,fontsize=8)
    for label,left,top in [('a',.04,.895),('b',.405,.895),('c',.04,.485)]:fig.text(left,top,'('+label+')',fontsize=14,fontweight='bold')
    handles=[Line2D([],[],color=COLORS[k],marker=marker,ls='',label=text) for k,marker,text in [('development','^','Development (7)'),('confirmation','o','Confirmation (21)')]]
    fig.legend(handles=handles,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,.985))
    fig.text(.53,.29,str(len(folds))+' evaluated blocks; '+str(skipped)+' skipped for insufficient valid data',ha='center',fontsize=8)
    fig.text(.5,.033,'Each lag uses identical valid target epochs within a night. Offset and gain are fitted in training blocks.',ha='center',fontsize=8)
    for suffix in ['pdf','svg','png']:fig.savefig(ROOT/('Figure_05_ANPHY.'+suffix),dpi=300)
    plt.close(fig)
    summary=dict(people=people,original_eligible_nights=len(profiles),difference_eligible_nights=len(diffprofiles),
        original_zero_peak_nights=int(sum(np.argmax(p['primary'].get('correlations',[-1]))==10 for p in people)),
        original_zero_best_affine_nights=sum(p['primary'].get('in_sample_best_lag_seconds')==0 for p in people),
        difference_zero_best_affine_nights=sum(p['first_differences'].get('in_sample_best_lag_seconds')==0 for p in people),
        evaluated_folds=len(folds),skipped_folds=skipped,zero_selected_folds=sum(v==0 for v in folds),
        median_block_test_gain=float(np.median(gains)),control_results=controls,
        fixed_reference_sha256=sha(refpath),original_functions_sha256=sha(OLD),script_sha256=sha(Path(__file__)))
    (ROOT/'Provenance.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    np.savez_compressed(ROOT/'Figure_05_data.npz',subjects=np.array([p['subject'] for p in people]),channels=channels,
        frontal_weights=wn,temporal_weights=wp,profiles=profiles,difference_profiles=diffprofiles,lags_seconds=lags*60,**curves)
    print(json.dumps({k:v for k,v in summary.items() if k!='people'},indent=2))

if __name__=='__main__':main()
