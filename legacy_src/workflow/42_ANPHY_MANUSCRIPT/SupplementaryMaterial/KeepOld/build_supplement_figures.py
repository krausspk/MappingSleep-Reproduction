"""Regenerate supplementary figure assets from existing analysis code/results.

Writes vector PDFs and analysis replay data here, never changes source results.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
import importlib.util
import csv
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure

HERE = Path(os.path.abspath(__file__)).parent
SUP = HERE.parent
HNO = SUP.parent.parent
BASE = HNO / '40_ANPHY_VORARBEITEN'
ORIGINAL_SAVE = Figure.savefig
MAPPING = {
    '01_Pearson_Stadien_Uebersicht.png': 'SupFig1.pdf',
    '02_Pearson_Einzelpersonen.png': 'SupFig2.pdf',
    '03_Sensitivitaeten.png': 'SupFig3.pdf',
    '04_Individuelle_Korrelationsfunktionen.png': 'SupFig4.pdf',
    'EPCTL06_Verlauf_und_Autokorrelation.png': 'SupFig5.pdf',
    'EPCTL09_Verlauf_und_Autokorrelation.png': 'SupFig6.pdf',
    'EPCTL11_Verlauf_und_Autokorrelation.png': 'SupFig7.pdf',
}


def save_vector(self, destination, *args, **kwargs):
    destination = Path(destination)
    output = SUP / MAPPING[destination.name]
    kwargs['format'] = 'pdf'
    kwargs['dpi'] = 300
    return ORIGINAL_SAVE(self, output, *args, **kwargs)


def load_module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main():
    Figure.savefig = save_vector
    folder14 = BASE / '14_C1_EOG_EMG_STADIEN_KORRELATIONEN'
    a = load_module('correlations14', folder14 / 'analyze_correlations.py')
    result = json.loads((a.OUT / 'Ergebnisse.json').read_text(encoding='utf-8'))
    with (a.OUT / 'Personen_Stadien_Korrelationen.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['r'] = float(row['r']) if row['r'] else None
        row['n_epochs'] = int(row['n_epochs'])
    a.plots(rows, result['summaries'])
    b = load_module('autocorrelations15', BASE / '15_C1_AUTOKORRELATION_KONSTANTE_STADIEN' / 'analyze_autocorrelation.py')
    b.OUT = HERE / 'figure_replay'
    b.main()
    Figure.savefig = ORIGINAL_SAVE
    print('Seven vector figure PDFs created in ' + str(SUP))


if __name__ == '__main__':
    main()
