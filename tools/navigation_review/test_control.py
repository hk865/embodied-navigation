import unittest,tempfile,json,time
from pathlib import Path
from control import SimulationControl,ControlError
class Client:
    def __init__(self):self.calls=[];self.events=[]
    def submit(self,box,**kw):
        self.calls.append(kw);seq=len(self.calls);self.events.append(dict(run_id='capture',seq=seq,event={'goto':'waypoint_accepted','pipeline_prepare':'pipeline_locked','cancel':'cancel_accepted','stop':'stop_accepted'}[kw['action']]));return dict(seq=seq,action=kw['action'])
    def tail_receipts(self,box,n):return self.events[-n:]
class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.r=Path(self.tmp.name);self.run=self.r/'pipeline_v1_test';self.box=self.run/'capture/interactive';self.box.mkdir(parents=True);self.checkout=self.r/'checkout';self.now=100.;self.client=Client();self.cfg=dict(run_dir=str(self.run),backend='pct_scan',four_camera_mode='off',configured_nominal_and_native_limit_mps=.35,commands=dict(launcher=['bash',str(self.checkout/'scripts/run_dynanav_native_exploration.sh'),str(self.run)]));self.config=self.r/'config.json';self.config.write_text(json.dumps(self.cfg));self.obs=dict(run_id='capture',status='tracking',pose=dict(fresh=True),source_ns=20_000_000_000,current_sim_s=20,pipeline=dict(version=0,active=dict(id='goal:1',seq=1)));self.save();self.c=SimulationControl(self.config,self.checkout,self.r/'log',client=self.client,clock=time.time,mono=lambda:self.now);self.state=self.c.status()
    def save(self):(self.box/'observation.json').write_text(json.dumps(self.obs))
    def payload(self,**kw):return dict(action='goto',request_id='id1',generation=self.run.name,nonce=self.state['nonce'],view_token=self.state['view_token'],frame_id='live:'+self.run.name+':20000000000',view_mode='live',paused=False,goal_xyz_m=[1,2,0],**kw)
    def test_actual_fixed_client_ack_idempotence(self):
        p=self.payload();r=self.c.execute(p);self.assertEqual(r['state'],'acknowledged');self.assertEqual(self.client.calls[0]['goal'],[1,2,0]);self.c.execute(p);self.assertEqual(len(self.client.calls),1)
    def test_history_wrong_generation_old_frame_pause_token_and_nonfinite(self):
        for changes in [dict(view_mode='history'),dict(generation='old'),dict(frame_id='event:old'),dict(frame_id='live:'+self.run.name+':1'),dict(paused=True),dict(view_token='bad'),dict(goal_xyz_m=[float('nan'),0,0]),dict(goal_xyz_m=[True,0,0])]:
            p=self.payload();p.update(changes)
            with self.assertRaises(ControlError):self.c.execute(p)
        self.assertFalse(self.client.calls)
    def test_stale_view_rejects_motion_but_still_allows_explicit_stop(self):
        self.now+=6
        with self.assertRaises(ControlError):self.c.execute(self.payload())
        p=self.payload();p.update(action='stop',paused=True);self.assertEqual(self.c.execute(p)['receipt']['event'],'stop_accepted')
    def test_terminal_rejects_and_simulation_configuration_required(self):
        self.obs['terminal_reason']='done';self.save()
        with self.assertRaises(ControlError):self.c.execute(self.payload())
        self.cfg['four_camera_mode']='joint';self.config.write_text(json.dumps(self.cfg))
        with self.assertRaises(ControlError):SimulationControl(self.config,self.checkout,self.r/'log2',client=self.client)
    def test_pipeline_identity_and_coordinates_cannot_silently_rebind(self):
        p=self.payload();p.update(action='pipeline_prepare',pipeline=dict(generation=self.run.name,active_id='old',active_seq=1,version=1,next=dict(id='B',goal_xyz_m=[2,0,0]),later=None,update_only=False,auto_prepare=True))
        with self.assertRaises(ControlError):self.c.execute(p)
        p['pipeline']['active_id']='goal:1';self.assertEqual(self.c.execute(p)['state'],'acknowledged');self.assertEqual(self.client.calls[-1]['extra']['pipeline']['next']['id'],'B')
    def test_uncertain_submission_never_auto_replays(self):
        def fail(*a,**k):self.client.calls.append(k);raise OSError('write uncertain')
        self.client.submit=fail;p=self.payload();self.assertEqual(self.c.execute(p)['state'],'uncertain_submission');self.c.execute(p);self.assertEqual(len(self.client.calls),1)
if __name__=='__main__':unittest.main()

class HttpControlTests(unittest.TestCase):
    setUp=ControlTests.setUp
    save=ControlTests.save
    payload=ControlTests.payload
    def test_local_origin_nonce_and_read_only_default(self):
        import threading,urllib.request,urllib.error
        from http.server import ThreadingHTTPServer
        from server import handler
        cls=handler({'frames':[]},{},control=self.c);cls.log_message=lambda *a:None
        srv=ThreadingHTTPServer(('127.0.0.1',0),cls);threading.Thread(target=srv.serve_forever,daemon=True).start();self.addCleanup(srv.server_close);self.addCleanup(srv.shutdown)
        url='http://127.0.0.1:'+str(srv.server_port)
        def post(origin,nonce):
            req=urllib.request.Request(url+'/api/control',data=json.dumps(self.payload()).encode(),headers={'Origin':origin,'Content-Type':'application/json','X-Navigation-Control':nonce})
            return urllib.request.urlopen(req)
        with self.assertRaises(urllib.error.HTTPError) as e:post('http://other.invalid',self.c.nonce)
        self.assertEqual(e.exception.code,403);self.assertFalse(self.client.calls)
        with self.assertRaises(urllib.error.HTTPError) as e:post(url,'wrong')
        self.assertEqual(e.exception.code,409);self.assertFalse(self.client.calls)
        with post(url,self.c.nonce) as response:self.assertEqual(json.load(response)['state'],'acknowledged')
        self.assertEqual(len(self.client.calls),1)
