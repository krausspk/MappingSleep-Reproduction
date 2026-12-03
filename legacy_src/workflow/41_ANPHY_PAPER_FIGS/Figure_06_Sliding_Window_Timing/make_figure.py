"""Reproduce development test 12, then promote its figure and data exports."""
import os,runpy,shutil
from pathlib import Path
ROOT=Path(os.path.abspath(__file__)).parent
SOURCE=ROOT.parent.parent/'40_ANPHY_VORARBEITEN/12_GLEITENDE_C1_FENSTER'
if __name__=='__main__':
    runpy.run_path(str(SOURCE/'run_test.py'),run_name='__main__')
    for suffix in ['pdf','svg','png']:
        shutil.copy2(SOURCE/'Ergebnisse'/('Gleitende_C1_Fenster.'+suffix),ROOT/('Figure_06_ANPHY.'+suffix))
    shutil.copy2(SOURCE/'Ergebnisse/local_C1.npz',ROOT/'Figure_06_data.npz')
    shutil.copy2(SOURCE/'Ergebnisse/Resultate.json',ROOT/'Provenance.json')
