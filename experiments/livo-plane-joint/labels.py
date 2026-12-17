"""对原版每帧的去畸变回波冻结真实人像代理和已知横穿面板的点序号。"""
import argparse
import csv
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def people(x, lab, r, t, f, c):
    camera = x@r.T + t
    index = np.flatnonzero((camera[:,2]>.7) & (camera[:,2]<10))
    uv = np.rint(camera[index,:2]*f/camera[index,2:] + c).astype(int)
    ok = ((uv>=0) & (uv<np.array([640,480]))).all(axis=1)
    index = index[ok]
    u,v = uv[ok].T
    instance = lab[v,u]
    selected = np.zeros(len(x),bool)
    for obj in np.unique(instance[instance>0]):
        group = index[instance==obj]
        if len(group)>=8:
            z = camera[group,2]
            selected[group[z<=np.quantile(z,.20)+.65]]=True
    return selected, len(index), int((instance>0).sum())


def panel(x, origins, rotations, times, i, approach=False):
    elapsed = times[i]
    start = 2+6*np.floor((elapsed-2)/6)
    if not (2<=start<=20 and elapsed-start<5):
        return np.zeros(len(x),bool), np.empty((0,3))
    k = np.argmin(np.abs(times-start))
    forward = rotations[k,:,0].copy()
    forward[2]=0
    forward /= np.linalg.norm(forward)
    tangent = np.array([-forward[1],forward[0],0])
    distance = 2.55-.30*(elapsed-start) if approach else 1.8
    center = origins[k]+distance*forward + (.6*(elapsed-start)-1.5)*tangent
    offset = center-origins[i]
    rays = x@rotations[i].T
    den = rays@forward
    fraction = np.divide(offset@forward,den,out=np.zeros(len(x)),where=np.abs(den)>1e-9)
    hit = rays*fraction[:,None]
    delta = hit-offset
    take = ((fraction>0) & (fraction<1) & (np.abs(delta@tangent)<=.4) &
            (np.abs(delta[:,2])<=.9) & (np.linalg.norm(hit,axis=1)>.5))
    return take, x[take]*fraction[take,None]


def write(stream, head, take, coords):
    rows=np.empty(take.sum(),dtype=[('index','<u4'),('xyz','<f4',(3,))])
    rows['index']=np.flatnonzero(take)
    rows['xyz']=coords
    stream.write(head+struct.pack('<I',len(rows)))
    rows.tofile(stream)


def generate(root, seq, approach=False):
    suffix="-N" if approach else ""
    folder=root/'matrix'/seq/'capture'
    masks=root/'masks'
    def params(name):
        return yaml.safe_load((folder/name).read_text())['/**']['ros__parameters']
    p=params('camera.yaml')
    ext=params('frontend.yaml')['extrin_calib']
    f=np.array([p['cam_fx'],p['cam_fy']])
    c=np.array([p['cam_cx'],p['cam_cy']])
    r=np.array(ext['Rcl']).reshape(3,3)
    t=np.array(ext['Pcl'])
    trace=np.loadtxt(folder/'aft_mapped_to_init.tum')
    times=trace[:,0]-trace[0,0]
    imu=Rotation.from_quat(trace[:,4:]).as_matrix()
    origins=trace[:,1:4]+imu@np.array(ext['extrinsic_T'])
    rotations=imu@np.array(ext['extrinsic_R']).reshape(3,3)
    with np.load(masks/(seq+'.npz')) as fz:
        stamps=fz['time_ns']*1e-9
        labs=fz['labels']
    with (folder/'xyz.bin').open('rb') as file, (masks/(seq+suffix+'-R.bin')).open('wb') as real, \
         (masks/(seq+('-N.bin' if approach else '-S.bin'))).open('wb') as sim, (masks/(seq+suffix+'.csv')).open('w') as log:
        out=csv.writer(log)
        out.writerow(['frame','time','offset_ms','raw','in_fov','mask','people','panel'])
        for i,ts in enumerate(trace[:,0]):
            head=file.read(20)
            stamp,n,_=struct.unpack('<dIQ',head)
            x=np.fromfile(file,dtype='<f4',count=n*3).reshape(n,3)
            k=np.argmin(np.abs(stamps-stamp))
            diff=abs(stamps[k]-stamp)
            if abs(ts-stamp)>.00001 or diff>.002 or not np.isfinite(x).all():
                raise ValueError((seq,i,stamp,ts,diff))
            active,count,marked=people(x,labs[k],r,t,f,c)
            take,coords=panel(x,origins,rotations,times,i,approach)
            write(real,head,active,0.)
            write(sim,head,take,coords)
            out.writerow((i+1,times[i],diff*1e3,n,count,marked,active.sum(),take.sum()))
        if file.read(1):
            raise ValueError('extra frames')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument("--approach",action="store_true")
    args=parser.parse_args()
    for sequence in ('Dynamic01','Dynamic03'):
        generate(args.root,sequence,args.approach)
        if args.approach:
            folder=args.root/"masks"
            if (folder/(sequence+"-N-R.bin")).read_bytes() != (folder/(sequence+"-R.bin")).read_bytes():
                raise ValueError("different reference")
