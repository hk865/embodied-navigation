import json, os, tempfile, unittest
from pathlib import Path
import numpy as np
from live import LiveReader
class LiveTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.run=Path(self.tmp.name)/'real-format-fixture';self.box=self.run/'capture/interactive';self.box.mkdir(parents=True)
  self.now=1000.;self.r=LiveReader(self.run,clock=lambda:self.now);self.publish()
 def tearDown(self):self.tmp.cleanup()
 def publish(self,x=1):
  p=self.box/'observation.json';p.write_text(json.dumps({'status':'tracking','source_ns':x*1000000000,'sim_s':x,'pose':{'position_xyz_m':[x,0,0],'stamp_s':x}}));os.utime(p,(self.now,self.now))
 def test_updates_stale_resume_terminal(self):
  a=self.r.poll();self.assertEqual(a['state'],'live');self.publish(2);self.assertEqual(self.r.poll()['frame']['pose']['position_xyz_m'][0],2)
  self.now+=4;self.assertEqual(self.r.poll()['state'],'stale');self.publish(3);self.assertEqual(self.r.poll()['state'],'live')
  (self.box/'observation.json').write_text('{"status":"terminal"}');self.assertEqual(self.r.poll()['state'],'ended')
 def test_partial_no_fake_data(self):
  (self.box/'observation.json').write_text('{');self.assertIsNone(self.r.poll()['frame']);self.publish();self.assertEqual(self.r.poll()['frame']['points'],[])
 def test_event_boundary_not_existing_events(self):
  p=self.box/'receipts.jsonl';p.write_text('{"event":"waypoint_reached","seq":1}\n');self.assertEqual(self.r.poll()['history'],[])
  p.write_text(p.read_text()+'{"event":"waypoint_failed","seq":2}\n');h=self.r.poll()['history'];self.assertEqual(len(h),1);self.assertEqual(h[0]['event']['seq'],2)
  self.publish(4);self.assertEqual(self.r.poll()['history'][0]['pose']['position_xyz_m'][0],1);self.assertEqual(len(self.r.poll()['history']),1)
 def test_cloud_cache_sampling_and_no_mutation(self):
  p=self.box/'planner_measured_map.npz';np.savez(p,points_xyz_m=np.ones((25000,3)),trajectory_body_xyz_m=np.ones((5000,3)),point_source_stamp_ns=np.arange(25000))
  before=p.read_bytes();f=self.r.poll()['frame'];self.assertLessEqual(len(f['points']),12000);self.assertLessEqual(len(f['trajectory']),3000)
  a=self.r.cloud_cache;self.r.poll();self.assertIs(a,self.r.cloud_cache);self.assertEqual(p.read_bytes(),before)
 def test_camera_path_escape_rejected(self):
  f=self.run/'capture/interactive_frames';f.mkdir();(f/'index.jsonl').write_text('{"path":"/etc/passwd"}\n');self.assertEqual(self.r.poll()['frame']['cameras'],[])
if __name__=='__main__':unittest.main()
