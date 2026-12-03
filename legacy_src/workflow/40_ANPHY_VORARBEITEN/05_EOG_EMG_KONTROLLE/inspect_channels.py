from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1] / 'ANPHY_Pilot'
SUBJECTS = ['EPCTL11','EPCTL14','EPCTL25','EPCTL29','EPCTL07','EPCTL18','EPCTL05']


def header(path):
    with path.open('rb') as f:
        fixed = f.read(256)
        n = int(fixed[252:256])
        block = f.read(n*256)
    columns, offset = [], 0
    for width in [16,80,8,8,8,8,8,80,8,32]:
        columns.append([block[offset+i*width:offset+(i+1)*width].decode('ascii').strip() for i in range(n)])
        offset += width*n
    return {'header_bytes': int(fixed[184:192]), 'records': int(fixed[236:244]),
            'record_duration': float(fixed[244:252]), 'labels': columns[0], 'transducers': columns[1],
            'units': columns[2], 'physical_min': [float(v) for v in columns[3]],
            'physical_max': [float(v) for v in columns[4]], 'digital_min': [int(v) for v in columns[5]],
            'digital_max': [int(v) for v in columns[6]], 'prefilter': columns[7],
            'samples_per_record': [int(v) for v in columns[8]]}


if __name__ == '__main__':
    info = {}
    for s in SUBJECTS:
        path = next((PILOT/s).rglob('*.edf'))
        info[s] = header(path)
        print(s, info[s]['labels'])
    (ROOT/'channel_inventory.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
