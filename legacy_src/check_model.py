"""Check the frozen numeric model and refit it from the development features."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,numpy as np
from sklearn.decomposition import PCA
HERE=Path(os.path.abspath(__file__)).parent
with np.load(HERE/'development_training_features.npz') as z:features=z['features'].copy()
with np.load(HERE/'frozen_spectral_model.npz') as z:reference={k:z[k].copy() for k in z.files}
filt=np.exp(-reference['frequency_Hz']/20)/features.mean(axis=0)
model=PCA(n_components=2,random_state=20261008).fit(features*filt)
dif=model.components_[1];f0=-1
for f in range(999,1,-1):
    if (dif[f]<0 and dif[f-1]>0) or (dif[f]>0 and dif[f-1]<0):f0=f;break
if dif[:f0].sum()>0:model.components_[1]*=-1
np.testing.assert_allclose(filt,reference['frequency_filter'],rtol=0,atol=1e-12)
np.testing.assert_allclose(model.mean_,reference['mean'],rtol=0,atol=1e-12)
np.testing.assert_allclose(model.components_,reference['components'],rtol=0,atol=1e-8)
scores=model.transform(features*filt)[:,1]
numeric=(features*reference['frequency_filter']-reference['mean'])@reference['components'][1]
error=float(np.max(np.abs(scores-numeric)))
np.testing.assert_allclose(scores,numeric,rtol=0,atol=1e-7)
print(json.dumps({'development_feature_rows':len(features),'spectral_bins':features.shape[1],
    'max_refitted_C1_error':error,'model_refit':'passed'},indent=2))
