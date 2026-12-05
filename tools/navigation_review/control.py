"""Explicit localhost, fixed-run simulation commands via the existing native client."""
import importlib.util,json,math,secrets,sys,threading,time,uuid
from pathlib import Path

class ControlError(ValueError):pass

def xyz(value):
    if not isinstance(value,list) or len(value)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in value):
        raise ControlError('XYZ must be three finite numbers')
    return value

def target(value):
    if not isinstance(value,dict) or not isinstance(value.get('id'),str) or not 0<len(value['id'])<=100:raise ControlError('target id required')
    return dict(id=value['id'],goal_xyz_m=xyz(value.get('goal_xyz_m')))

class SimulationControl:
    def __init__(self,config,checkout,log_dir,client=None,clock=time.time,mono=time.monotonic):
        self.config=json.loads(Path(config).read_text());self.run=Path(self.config['run_dir']).resolve();self.checkout=Path(checkout).resolve()
        launcher=self.config.get('commands',{}).get('launcher',[])
        if self.config.get('backend')!='pct_scan' or self.config.get('four_camera_mode')!='off' or len(launcher)!=3 or launcher[0]!='bash' or Path(launcher[1]).resolve()!=self.checkout/'scripts/run_dynanav_native_exploration.sh' or Path(launcher[2]).resolve()!=self.run:
            raise ControlError('Not an explicitly configured single-front Isaac simulation')
        speed=self.config.get('configured_nominal_and_native_limit_mps')
        if type(speed) not in (int,float) or not 0<speed<=1:raise ControlError('Invalid configured simulation limit')
        if not self.run.name.startswith('pipeline_v1_'):raise ControlError('Unsupported simulation generation')
        self.box=self.run/'capture/interactive';self.log_dir=Path(log_dir).resolve();self.log_dir.mkdir(parents=True,exist_ok=True)
        self.clock=clock;self.mono=mono;self.nonce=secrets.token_urlsafe(32);self.lock=threading.RLock();self.seen={};self.views={}
        if client is None:
            sys.path.insert(0,str(self.checkout/'scripts'));sys.path.insert(0,str(self.checkout/'src'))
            spec=importlib.util.spec_from_file_location('web_native_waypoint_client',self.checkout/'scripts/explore_waypoint_client.py');client=importlib.util.module_from_spec(spec);spec.loader.exec_module(client)
        self.client=client
    def observation(self):
        p=self.box/'observation.json'
        try:return json.loads(p.read_text()),max(0,self.clock()-p.stat().st_mtime)
        except (OSError,ValueError):return {},float('inf')
    def receipts(self):
        try:return self.client.tail_receipts(self.box,60)
        except (OSError,ValueError):return []
    def status(self):
        with self.lock:
            o,age=self.observation();live=age<=3 and o.get('run_id')=='capture' and not o.get('terminal_reason') and o.get('status')!='terminal' and bool(o.get('pose',{}).get('fresh'))
            view=str(uuid.uuid4());self.views={k:v for k,v in self.views.items() if self.mono()-v['at']<8};self.views[view]=dict(at=self.mono(),source=o.get('source_ns'),sim=o.get('current_sim_s'))
            return dict(simulation_only=True,generation=self.run.name,run=str(self.run),nonce=self.nonce,view_token=view,actionable=live,publication_age_s=age if math.isfinite(age) else None,sim_s=o.get('current_sim_s'),pipeline=o.get('pipeline'),waypoints=o.get('waypoints'),receipts=self.receipts(),speed_limit_mps=self.config['configured_nominal_and_native_limit_mps'])
    def record(self,kind,**fields):
        with (self.log_dir/'web_commands.jsonl').open('a') as f:f.write(json.dumps(dict(event=kind,utc_unix_s=self.clock(),monotonic_ns=round(self.mono()*1e9),generation=self.run.name,**fields),ensure_ascii=False)+'\n')
    def execute(self,payload):
        if not isinstance(payload,dict):raise ControlError('JSON object required')
        action=payload.get('action');rid=payload.get('request_id')
        if action not in ('goto','pipeline_prepare','cancel','stop'):raise ControlError('Unsupported action')
        if not isinstance(rid,str) or not 1<=len(rid)<=100:raise ControlError('request_id required')
        with self.lock:
            if payload.get('nonce')!=self.nonce or payload.get('generation')!=self.run.name:raise ControlError('Wrong generation or control session')
            if payload.get('view_mode')!='live':raise ControlError('Historical view cannot send commands')
            if rid in self.seen:return self.seen[rid]
            if not str(payload.get('frame_id','')).startswith('live:'+self.run.name+':'):raise ControlError('Historical or wrong-generation frame')
            o,age=self.observation()
            if o.get('terminal_reason') or o.get('status')=='terminal':raise ControlError('Generation ended')
            if action not in ('stop','cancel'):
                if payload.get('paused') is not False:raise ControlError('Resume live view before movement')
                v=self.views.get(payload.get('view_token'))
                if not v or self.mono()-v['at']>5 or age>3 or not o.get('pose',{}).get('fresh'):raise ControlError('Stale/missing live observation')
                if o.get('run_id')!='capture':raise ControlError('Wrong native run')
                try:source=int(payload['frame_id'].rsplit(':',1)[1]);delta=(int(o['source_ns'])-source)/1e9
                except (KeyError,TypeError,ValueError):raise ControlError('Missing displayed frame source time')
                if not 0<=delta<=3:raise ControlError('Displayed frame is old or future')
            extra={}
            if action=='goto':extra['goal_xyz_m']=xyz(payload.get('goal_xyz_m'))
            elif action=='pipeline_prepare':
                p=payload.get('pipeline')
                if not isinstance(p,dict):raise ControlError('Pipeline proposal required')
                current=o.get('pipeline') or {};active=current.get('active') or {}
                if p.get('generation')!=self.run.name or p.get('active_id')!=active.get('id') or p.get('active_seq')!=active.get('seq') or p.get('version')!=current.get('version',0)+1:raise ControlError('Active target/version changed; refresh, do not replay')
                if type(p.get('update_only')) is not bool or p.get('auto_prepare') is not True:raise ControlError('Explicit pipeline update mode/automatic selected-target preparation required')
                extra['pipeline']=dict(p,next=target(p.get('next')),later=target(p['later']) if p.get('later') is not None else None)
            # Only the fixed official client can write the fixed simulation mailbox.
            self.seen[rid]=dict(state='uncertain_submission',request_id=rid,action=action)
            try:request=self.client.submit(self.box,action=action,goal=extra.pop('goal_xyz_m',None),pose_source='livo_post_vio',extra=extra)
            except Exception as error:
                self.record('web_submission_exception',request_id=rid,action=action,error_type=type(error).__name__)
                return self.seen[rid]
            result=dict(state='submitted_ack_pending',request_id=rid,action=action,native_seq=request['seq'],request=request)
            self.seen[rid]=result;self.record('web_request_submitted',request_id=rid,action=action,native_seq=request['seq'],request=request,view_token=payload.get('view_token'),view_source='browser_explicit_button')
        deadline=self.mono()+5
        closing={'waypoint_accepted','pipeline_locked','pipeline_updated','cancel_accepted','stop_accepted','request_rejected'}
        while self.mono()<deadline:
            for r in self.receipts():
                if r.get('run_id')=='capture' and r.get('seq')==request['seq'] and r.get('event') in closing:
                    result=dict(result,state='rejected' if r['event']=='request_rejected' else 'acknowledged',receipt=r)
                    with self.lock:self.seen[rid]=result;self.record('web_native_ack',request_id=rid,native_seq=request['seq'],receipt=r)
                    return result
            time.sleep(.02)
        with self.lock:self.record('web_ack_uncertain',request_id=rid,native_seq=request['seq'])
        return result
