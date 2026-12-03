"""Download the 28 study archives into a separate PRIVATE directory."""
import argparse, importlib.util, json, os
from pathlib import Path
HERE=Path(os.path.abspath(__file__)).parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--directory',type=Path,required=True)
args=parser.parse_args()
target=Path(os.path.abspath(args.directory))
if os.path.commonpath([str(HERE),str(target)])==str(HERE):
    parser.error('Download recordings outside the public reproduction package')
spec=importlib.util.spec_from_file_location('downloader',HERE/'workflow/ANPHY_Pilot/ANPHY_download_remaining.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
expected=json.loads((HERE/'workflow/ANPHY_Pilot/anphy_verified_downloads.json').read_text())
discover=m.discover
def study_files():
    found={v['name']:v for v in discover()}
    files=[]
    for name,record in sorted(expected.items()):
        if name not in found:raise RuntimeError('Study archive no longer listed by OSF: '+name)
        item=found[name]
        if item['sha256']!=record['sha256'] or item['size']!=record['bytes']:
            raise RuntimeError('OSF version differs from study snapshot: '+name)
        files.append(item)
    return files
m.discover=study_files
m.run(target)
