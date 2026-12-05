"""Read-only bridge for existing DynaNav file publications. Never starts ROS or writes a run."""
import copy, hashlib, json, math, threading, time
from pathlib import Path
import numpy as np

ROOTS = [Path('/media/hyh001/新加卷/6.project_data/embodied-navigation/experiments'),
 Path('/home/hyh001/Documents/Codex/2026-11-12/task-2/pipeline_v1/data/embodied-navigation/experiments'),
 Path('/home/hyh001/projects/1.Project/embodied-navigation/.dsh-subagents/pipeline-runtime-20261112/embodied-navigation/experiments')]

def tail_lines(path, limit=262144):
    with path.open('rb') as f:
        f.seek(0, 2); size=f.tell(); f.seek(max(0,size-limit)); b=f.read(limit)
    lines=b.splitlines()
    if size>limit: lines=lines[1:]
    return [json.loads(l) for l in lines if l.strip()]

def signature(p):
    s=p.stat(); return (s.st_mtime_ns,s.st_size)

def points(a, maximum):
    a=np.asarray(a)
    if a.ndim!=2 or a.shape[1]!=3: raise ValueError('Invalid XYZ array')
    step=max(1,math.ceil(len(a)/maximum)); a=a[::step];return a[np.isfinite(a).all(axis=1)].tolist(),step

class LiveReader:
    def __init__(self, run=None, roots=None, clock=time.time):
        self.explicit=Path(run).resolve() if run else None
        self.roots=ROOTS if roots is None else list(roots); self.clock=clock
        self.run=None;self.discovery_at=-float('inf');self.lock=threading.RLock()
        self.cloud_cache=None;self.cloud_sig=None;self.history=[];self.seen=set();self.last_poll=0;self.assets={}
    def discover(self):
        if self.explicit:return self.explicit
        if self.clock()-self.discovery_at<5:return self.run
        self.discovery_at=self.clock();files=[]
        for root in self.roots:
            for f in root.glob('*/capture/interactive/observation.json'):
                try:files.append((f.stat().st_mtime_ns,f.parents[2]))
                except OSError:pass
        return max(files,key=lambda x:x[0])[1] if files else None
    def read_cloud(self,path):
        sig=signature(path)
        if self.cloud_sig!=sig:
            with np.load(path,allow_pickle=False) as z:
                xyz=z['points_xyz_m'];p,stride=points(xyz,12000)
                trace,_=points(z['trajectory_body_xyz_m'],3000) if 'trajectory_body_xyz_m' in z else ([],1)
                source=z['point_source_stamp_ns'] if 'point_source_stamp_ns' in z else []
                prov=json.loads(str(z['provenance_json'])) if 'provenance_json' in z else {}
                value=dict(points=p,trajectory=trace,source_interval_ns=[int(np.min(source)),int(np.max(source))] if len(source) else None,
                  original_points=len(xyz),stride=stride,metadata=prov,publication_utc_s=path.stat().st_mtime)
            if signature(path)!=sig:raise ValueError('Map publication changed during read')
            self.cloud_cache=value;self.cloud_sig=sig
        return self.cloud_cache
    def poll(self):
        with self.lock:
            started=time.perf_counter();now=self.clock();run=self.discover()
            if not run:return dict(state='unavailable',message='没有找到观测源；未启动机器人或仿真',frame=None,history=[])
            if run!=self.run:
                self.run=run;self.cloud_sig=None;self.cloud_cache=None;self.seen=set();self.last_poll=0
            errors=[];box=run/'capture/interactive';obs_path=box/'observation.json'
            try:
                obs=json.loads(obs_path.read_text());age=max(0,now-obs_path.stat().st_mtime)
            except (OSError,ValueError) as e:
                return dict(state='unavailable',message='观测源暂不可读: '+type(e).__name__,frame=None,history=self.history,run=str(run))
            terminal=obs.get('status')=='terminal' or bool(obs.get('terminal_reason'))
            state='ended' if terminal else ('live' if age<=3 else 'stale')
            # Keep several recent immutable image versions for in-flight browser requests.
            recent=[k for k in self.assets if k.startswith('/live/image/')][-32:]
            self.assets={k:v for k,v in self.assets.items() if k.startswith('/live/history/') or k in recent}
            cameras=[]
            try:
                folder=run/'capture/interactive_frames';records=tail_lines(folder/'index.jsonl');record=records[-1]
                img=Path(record['path']).resolve()
                if not img.is_relative_to(folder.resolve()):raise ValueError('Image outside source allowlist')
                sig=signature(img);key='/live/image/'+hashlib.sha256((str(img)+str(sig)).encode()).hexdigest()+'.png'
                self.assets[key]=img.read_bytes();stamp=record.get('stamp_s',record.get('source_time_s'))
                cameras=[dict(id='front',label='前视 · 仅此一路',url=key,stamp_ns=int(stamp*1e9) if stamp is not None else None,
                 publication_age_s=max(0,now-img.stat().st_mtime),source_time_s=stamp)]
            except (OSError,ValueError,KeyError,IndexError):errors.append('前视相机暂无完整可读发布')
            # Optional real, independently timestamped multi-camera archives from this generation.
            multi=run/'capture/multicamera'
            if (multi/'calibration.json').exists():
                try:
                    cal=json.loads((multi/'calibration.json').read_text())
                    if Path(cal['generation']).resolve()!=(run/'capture').resolve():
                        raise ValueError('Camera calibration generation mismatch')
                    latest={}
                    for record in tail_lines(multi/'index.jsonl'):
                        if Path(record['generation']).resolve()!=(run/'capture').resolve():
                            raise ValueError('Camera record generation mismatch')
                        latest[record['camera_id']]=record
                    observed=[]
                    for spec in cal['cameras']:
                        cid=spec['camera_id'];record=latest.get(cid)
                        if record is None:continue
                        img=(multi/record['rgb_path']).resolve()
                        if not img.is_relative_to(multi.resolve()):raise ValueError('Camera outside archive')
                        sig=signature(img);key='/live/image/'+hashlib.sha256((str(img)+str(sig)).encode()).hexdigest()+'.png'
                        self.assets[key]=img.read_bytes();stamp=record['source_time_s']
                        yaw=float(spec['yaw_base_rad'])%(2*math.pi)
                        labels=['前','左','后','右'];index=round(yaw/(math.pi/2))%4
                        observed.append(dict(id=cid,label=labels[index]+'视 · 观测相机',url=key,
                            stamp_ns=record['stamp_ns'],source_time_s=stamp,
                            publication_age_s=max(0,now-img.stat().st_mtime),
                            calibration=spec,slam_input=record['slam_input']))
                    if observed:cameras=observed
                except (OSError,ValueError,KeyError,TypeError):errors.append('多路相机发布不完整或代身份校验失败')
            cloud=None
            try:cloud=self.read_cloud(box/'planner_measured_map.npz')
            except (OSError,ValueError,KeyError,EOFError):errors.append('规划测量地图暂不可读；不填充未知区域')
            pose=obs.get('pose') or {}
            f=dict(id='live:'+run.name+':'+str(obs.get('source_ns',obs.get('sim_s'))),sim_s=obs.get('current_sim_s',obs.get('sim_s')),
             pose=pose,points=cloud['points'] if cloud else [],trajectory=cloud['trajectory'] if cloud else [],cameras=cameras,grid=None,
             provenance=dict(generation=run.name,observation_source=str(obs_path),historical=False,control_enabled=False,
              cross_projection_available=False,live_state=state,observation_publication_age_s=age,
              pose_source=pose.get('source'),pose_source_s=pose.get('stamp_s'),camera_sources=cameras,
              cloud_source_interval_ns=cloud['source_interval_ns'] if cloud else None,
              cloud_publication_age_s=max(0,now-cloud['publication_utc_s']) if cloud else None,
              cloud_points_original=cloud['original_points'] if cloud else 0,display_stride=cloud['stride'] if cloud else None,
              trajectory_source='planner retained measured trajectory; see map provenance',cloud_metadata=cloud['metadata'] if cloud else None,
              limitations='File publication polling, not direct ROS subscription. Camera/map/pose independent timestamps. No cross-view projection. No inferred free cells.',
              errors=errors),waypoints=obs.get('waypoints'),pipeline=obs.get('pipeline'))
            # Capture only newly observed real receipt boundaries, not old receipts at initial attach.
            try:
                events=tail_lines(box/'receipts.jsonl')
                for e in events:
                    key=(run.name,e.get('event'),e.get('seq'))
                    if key in self.seen:continue
                    self.seen.add(key)
                    if self.last_poll and age<=3 and e.get('event') in ('waypoint_passed','waypoint_reached','waypoint_failed'):
                        snap=copy.deepcopy(f);snap['id']='event:'+run.name+':'+str(e.get('seq'))+':'+e['event']
                        snap['event']=e;snap['provenance'].update(historical=True,capture_kind='first_poll_after_receipt_not_exact_event_frame',captured_utc_s=now)
                        for c in snap['cameras']:
                            old=c['url'];new='/live/history/'+hashlib.sha256((snap['id']+old).encode()).hexdigest()+'.png'
                            self.assets[new]=self.assets[old];c['url']=new
                        self.history.append(snap)
                self.history=self.history[-40:]
                keep={c['url'] for h in self.history for c in h['cameras']}
                self.assets={k:v for k,v in self.assets.items() if not k.startswith('/live/history/') or k in keep}
            except (OSError,ValueError):errors.append('回执暂不可读')
            self.last_poll=now
            return dict(state=state,frame=f,history=self.history,run=str(run),server_utc_s=now,
             poll_compute_ms=round((time.perf_counter()-started)*1000,2),control_enabled=False,
             message={'live':'观测文件正在更新','stale':'源已断流 / 离线，保留最后发布数据','ended':'运行已结束，显示最后发布数据'}[state])
