"""EDF helpers extracted unchanged from the original pilot module."""
import numpy as np
ALIAS={"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}

def canonical_channel(label):
    name=label.upper()
    if name.endswith('-REF'):name=name[:-4]
    # EPCTL05 label at the nominal F4 position is 'F4-'; reference is unspecified.
    if name=='F4-':name='F4'
    return ALIAS.get(name,name)

def read_header(path):
    with path.open('rb') as f:
        h=f.read(256);ns=int(h[252:256]);b=f.read(ns*256)
    widths=[16,80,8,8,8,8,8,80,8,32];cols=[];offset=0
    for width in widths:
        cols.append([b[offset+i*width:offset+(i+1)*width].decode('ascii').strip() for i in range(ns)])
        offset+=ns*width
    return dict(header_bytes=int(h[184:192]),reserved=h[192:236].decode().strip(),records=int(h[236:244]),duration=float(h[244:252]),labels=cols[0],units=cols[2],pmin=np.array(cols[3],float),pmax=np.array(cols[4],float),dmin=np.array(cols[5],float),dmax=np.array(cols[6],float),samples=np.array(cols[8],int))
