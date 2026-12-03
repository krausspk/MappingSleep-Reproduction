"""Reproduce the current three-panel Figure7 from existing EEG result data."""
import os,runpy
from pathlib import Path
ROOT=Path(os.path.abspath(__file__)).parent
if __name__=='__main__':
    runpy.run_path(str(ROOT/'compose_stage_figure.py'),run_name='__main__')
