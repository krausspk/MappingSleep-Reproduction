"""First relative spatial PCA component of each of the 28 recordings."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT=Path(os.path.abspath(__file__)).parent
BASE=ROOT.parent.parent/'40_ANPHY_VORARBEITEN'
sys.path.insert(0,str(BASE/'09_BESTAETIGUNG_STARTBEREIT'))
import analyze as a
DEV={'EPCTL11','EPCTL14','EPCTL25','EPCTL29','EPCTL07','EPCTL18','EPCTL05'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    refpath=BASE/'09_BESTAETIGUNG_STARTBEREIT/Referenz.npz'
    with np.load(refpath,allow_pickle=False) as ref:
        channels=ref['channels'].tolist();xyz=ref['xyz'].copy();loading=ref['loading'].copy()
    people=[];patterns=[];fractions=[];means=[];eigenvalues=[]
    for path in sorted(a.INPUT.glob('EPCTL*/C1_frozen.npz')):
        subject=path.parent.name;x,stages=a.load_person(subject,channels)
        valid=np.isfinite(x).all(axis=1)&np.isin(stages,a.STAGES)
        x=x[valid];relative=x-x.mean(axis=1,keepdims=True)
        assert len(x)>63
        model=a.weighted_pca([relative])
        v=model['basis'][:,0].copy()
        # Sign only: PCA eigenvectors have arbitrary polarity. Always component 1.
        if v@loading<0:v=-v
        centered=relative-relative.mean(axis=0)
        covariance=centered.T@centered/len(centered)
        np.testing.assert_allclose(v@v,1,atol=1e-12)
        np.testing.assert_allclose(v.sum(),0,atol=1e-10)
        np.testing.assert_allclose(covariance@v,model['eigenvalues'][0]*v,atol=1e-10)
        np.testing.assert_allclose(np.var(centered@v)/np.sum(np.var(centered,axis=0)),model['variance_fraction'][0],atol=1e-12)
        people.append(dict(subject=subject,cohort='development' if subject in DEV else 'confirmation',
            complete_scored_maps=len(x),first_relative_variance_fraction=float(model['variance_fraction'][0]),
            first_second_eigenvalue_ratio=float(model['eigenvalues'][0]/model['eigenvalues'][1]),
            cosine_with_fixed_R1=float(v@loading),input_path=str(path),input_sha256=sha(path)))
        patterns.append(v);fractions.append(model['variance_fraction']);eigenvalues.append(model['eigenvalues']);means.append(model['mean'])
    assert len(people)==28
    patterns=np.array(patterns)
    # Coordinates: source x anterior, y left. Display x right, y anterior.
    center=np.linalg.lstsq(np.column_stack([2*xyz,np.ones(len(xyz))]),(xyz**2).sum(axis=1),rcond=None)[0][:3]
    relative=xyz-center;theta=np.arccos(np.clip(relative[:,2]/np.linalg.norm(relative,axis=1),-1,1))
    pos=np.column_stack([-relative[:,1],relative[:,0]])*(theta/np.maximum(np.linalg.norm(relative[:,:2],axis=1),1e-9))[:,None]
    pos/=np.max(np.linalg.norm(pos,axis=1))
    assert pos[channels.index('Fp1'),1]>pos[channels.index('O1'),1]
    assert pos[channels.index('T7'),0]<pos[channels.index('T8'),0]
    limit=float(np.ceil(np.max(np.abs(patterns))*20)/20)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(7,4,figsize=(8.6,12.0))
    fig.subplots_adjust(left=.035,right=.965,bottom=.085,top=.895,wspace=.12,hspace=.28)
    for ax,p,v in zip(axes.flat,people,patterns):
        mne.viz.plot_topomap(v,pos,axes=ax,show=False,vlim=(-limit,limit),cmap='PRGn',sensors=True,
            contours=0,extrapolate='head',sphere=(0,0,0,1.05),res=128)
        color='#cb7d20' if p['cohort']=='development' else '#256b9c'
        ax.set_title(p['subject'].replace('EPCTL','')+' | '+format(100*p['first_relative_variance_fraction'],'.1f')+'%',fontsize=10,pad=3,color=color)
    # MNE may apply tight_layout while drawing; restore reserved header/footer.
    fig.subplots_adjust(left=.035,right=.965,bottom=.085,top=.895,wspace=.12,hspace=.28)
    fig.text(.5,.974,'Leading relative spatial PCA pattern in each night',ha='center',fontsize=13,fontweight='bold')
    fig.text(.5,.948,'7 rows x 4 columns | Nose up | Each map: the first component',ha='center',fontsize=10)
    fig.text(.33,.927,'Development: 7 nights',ha='center',fontsize=9,color='#cb7d20')
    fig.text(.67,.927,'Confirmation: 21 nights',ha='center',fontsize=9,color='#256b9c')
    ca=fig.add_axes([.28,.051,.44,.012])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-limit,limit),cmap='PRGn'),cax=ca,orientation='horizontal')
    cb.set_label('Unit-norm PCA weight (common scale)',fontsize=9,labelpad=2);cb.ax.tick_params(labelsize=8)
    fig.text(.5,.008,'Percentages refer to spatial variance remaining after instantaneous global-mean subtraction.',ha='center',fontsize=8)
    for suffix in ['pdf','svg','png']:fig.savefig(ROOT/('Figure_04_ANPHY.'+suffix),dpi=300)
    plt.close(fig)
    np.savez_compressed(ROOT/'Figure_04_data.npz',subjects=np.array([p['subject'] for p in people]),channels=np.array(channels),
        patterns=patterns,all_variance_fractions=fractions,all_eigenvalues=eigenvalues,mean_relative_maps=means,xyz=xyz,plot_positions=pos,fixed_R1=loading)
    with (ROOT/'Personen.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(people[0]));writer.writeheader();writer.writerows(people)
    provenance=dict(people=people,reference_sha256=sha(refpath),script_sha256=sha(Path(__file__)),
        analysis='Per night: all complete 63-channel maps with W/N1/N2/N3/REM labels; subtract each map arithmetic mean, center each channel over time, eigendecompose covariance. Always highest eigenvalue component; no stage balancing, whitening, channel rescaling or pattern selection.',
        polarity='Align eigenvector sign to fixed development R1 only; no change to component, variance or common regional analysis.',
        plot='Scalp top view, nose up, left electrodes on left; common symmetric PRGn scale; continuous surface is interpolation of 63 electrode weights, not anatomical source localization.',
        color_limit=limit,median_variance_fraction=float(np.median(np.array(fractions)[:,0])),
        variance_fraction_range=[float(np.min(np.array(fractions)[:,0])),float(np.max(np.array(fractions)[:,0]))])
    (ROOT/'Provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps({key:provenance[key] for key in ['color_limit','median_variance_fraction','variance_fraction_range']},indent=2))

if __name__=='__main__':main()
