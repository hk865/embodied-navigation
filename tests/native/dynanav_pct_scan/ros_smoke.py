"""Opt-in synthetic ROS integration test, no simulator or scene assets.

Source ROS + the newly-built SCAN overlay, then set DYNANAV_SCAN_TEST_PREFIX
and a free isolated ROS_DOMAIN_ID before executing this file with system Python.
Set DYNANAV_SCAN_TEST_CANCEL=1 to also exercise stale-request cancellation.
Set DYNANAV_SCAN_TEST_EMERGENCY=1 to inject a synthetic obstacle after three
motion revisions and verify an actual native emergency hold publication.
"""
import json, math, os, subprocess, tempfile, time
from pathlib import Path
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud
from std_msgs.msg import Header
from rosgraph_msgs.msg import Clock

from embodied_navigation.simulation.dynanav.planner_map_bridge import PlannerMapBridge


def publish_smoke_slice(bridge, run_id, stamp_ns, end_offset, *, wall_obstacle=False):
    """向测试邮箱发布合成三态地图切片与位姿健康状态。"""
    voxel_m = 0.15
    ring = ((-3.0, -3.0, 0.0), (3.0, -3.0, 0.0), (3.0, 3.0, 0.0), (-3.0, 3.0, 0.0))
    floor = dict(
        surface_id="smoke_floor",
        anchor_id="world",
        role="floor",
        state="verified",
        local_polygon=ring,
        holes=(),
        normal_W=(0.0, 0.0, 1.0),
        offset_W=0.0,
        support_bounds_W=((-3.0, -3.0, 0.0), (3.0, 3.0, 0.0)),
    )
    # 覆盖路径起终点及悬垂包络上方净空，并在注入障碍后切换为已验证墙体体素。
    wall_cells = set()
    if wall_obstacle:
        for ix in range(math.floor(0.05 / voxel_m + 1e-10), math.floor(0.80 / voxel_m + 1e-10) + 1):
            for iy in range(math.floor(-0.35 / voxel_m + 1e-10), math.floor(0.35 / voxel_m + 1e-10) + 1):
                for iz in range(math.floor(0.20 / voxel_m + 1e-10), math.floor(0.60 / voxel_m + 1e-10) + 1):
                    wall_cells.add((ix, iy, iz))
    voxels = []
    for ix in range(-20, 21):
        for iy in range(-20, 21):
            for iz in range(1, 5):
                cell = (ix, iy, iz)
                if cell in wall_cells:
                    voxels.append(dict(cell=cell, occupancy="occupied", state="verified"))
                else:
                    voxels.append(dict(cell=cell, occupancy="free", state=None))
    key = dict(
        map_id="smoke_map",
        session_id="smoke_session",
        epoch=0,
        end_offset=end_offset,
        as_of_ns=stamp_ns,
        pose_revision=0,
        config_digest="smoke_config",
    )
    snapshot = dict(
        key=key,
        run_id=run_id,
        frame_id="smoke_map",
        clock_id="sim",
        grid_origin_W=(0.0, 0.0, 0.0),
        voxel_m=voxel_m,
        anchors={"world": np.eye(4).tolist()},
        surfaces=[floor],
        voxels=voxels,
        objects=[],
        rays=[],
        dynamic_tracks=[],
        changed_bounds_W=[],
        coverage={},
    )
    pose_health = dict(
        stamp_ns=stamp_ns,
        available_ns=stamp_ns,
        valid_until_ns=None,
        epoch=0,
        pose_revision=0,
        frame_id="smoke_map",
        source_snapshot_key=key,
        T_world_body=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.4], [0.0, 0.0, 0.0, 1.0]],
        reference_point_B=(0.0, 0.0, 0.0),
        tangent_order="rot_B_trans_W",
        perturbation_side="right",
        scale_l0_m=1.0,
        covariance_6x6=[0.0] * 36,
        covariance_valid=True,
        normalized_eigenvalues=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        weak_directions=(),
        permanent_geometry_status="well_conditioned",
        tracking_status_after_aid="tracked",
        aid_gains={},
    )
    bridge.publish(snapshot, pose_health=pose_health)


def main():
    root=Path(__file__).resolve().parents[3]
    prefix=os.environ.get('DYNANAV_SCAN_TEST_PREFIX')
    if not prefix or not os.environ.get('ROS_DOMAIN_ID'):
     raise RuntimeError('Set DYNANAV_SCAN_TEST_PREFIX and an isolated ROS_DOMAIN_ID; never run on a live domain')
    run=Path(tempfile.mkdtemp(prefix='dynanav-scan-smoke-'))
    mail=run/'interactive'; mail.mkdir()
    bridge = PlannerMapBridge(mail)
    publish_smoke_slice(bridge, run.name, 100_000_000_000, end_offset=1, wall_obstacle=False)
    req=dict(version=1,run_id=run.name,seq=1,goal_xyz_m=[1.5,0,.4],frame_id='smoke_map',child_frame_id='imu',pose_source='livo_post_vio')
    (mail/'planner_request.json').write_text(json.dumps(req))
    (mail/'observation.json').write_text(json.dumps(dict(run_id=run.name,waypoints=dict(active_seq=1))))
    log=(run/'worker.log').open('w')
    proc=subprocess.Popen(['/usr/bin/python3',str(root/'scripts/run_dynanav_pct_scan.py'),'--run-dir',str(run),'--scan-prefix',prefix,'--body-support-offset','.4'],stdout=log,stderr=subprocess.STDOUT)
    rclpy.init(); node=rclpy.create_node('synthetic_scan_test_source')
    clockpub=node.create_publisher(Clock,'/clock',10)
    liopub=node.create_publisher(Odometry,'/dynanav/rtx_livo/aft_mapped_to_init',10)
    viopub=node.create_publisher(Odometry,'/dynanav/rtx_livo/post_vio_odometry',10)
    cloudpub=node.create_publisher(PointCloud2,'/dynanav/rtx_livo/cloud_registered_full',10)
    x,y=np.meshgrid(np.arange(-3,3.01,.04),np.arange(-3,3.01,.04))
    points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size),np.linspace(0,50,x.size)].astype('float32')
    fields=[PointField(name=name,offset=i*4,datatype=7,count=1) for i,name in enumerate(['x','y','z','curvature'])]
    started=time.monotonic(); result={}; revisions=set(); child_pid=None
    emergency=bool(os.environ.get("DYNANAV_SCAN_TEST_EMERGENCY")); blocked=False; saw_hold=False
    try:
     for i in range(250):
      stamp=100_000_000_000+i*100_000_000
      clock=Clock(); clock.clock.sec=stamp//10**9;clock.clock.nanosec=stamp%10**9;clockpub.publish(clock)
      odom=Odometry();odom.header.frame_id='smoke_map';odom.child_frame_id='imu';odom.header.stamp=clock.clock;odom.pose.pose.position.z=.4;odom.pose.pose.orientation.w=1.
      liopub.publish(odom);viopub.publish(odom)
      cloudpub.publish(create_cloud(odom.header,fields,points))
      rclpy.spin_once(node,timeout_sec=.01)
      time.sleep(.09)
      if proc.poll() is not None: raise RuntimeError('worker exited '+str(proc.returncode))
      try: result=json.loads((mail/'planner_path.json').read_text())
      except (OSError,ValueError): continue
      if result.get('status')=='tracking':
       revisions.add(result['revision']); child_pid=result['provenance']['scan_process_id']
       if len(revisions)>=3:
        if not emergency: break
        if not blocked:
         wx,wy,wz=np.meshgrid(np.arange(.05,.81,.04),np.arange(-.35,.36,.04),np.arange(.2,.61,.04))
         wall=np.c_[wx.ravel(),wy.ravel(),wz.ravel(),np.linspace(0,50,wx.size)].astype('float32')
         points=np.vstack([points,wall]);blocked=True
         publish_smoke_slice(bridge, run.name, stamp, end_offset=2, wall_obstacle=True)
      if blocked and result.get('status')=='hold':
       saw_hold=True;break
     print('RUN',run,'STATUS',result.get('status'),'REASON',result.get('reason'),'REVISIONS',sorted(revisions),'CHILD',child_pid)
     assert len(revisions)>=3, result
     if emergency:
      assert saw_hold, ('no native emergency hold from synthetic obstacle',result)
      assert result['revision'] > max(revisions)
      print('NATIVE_OBSTACLE_HOLD_OK',result['revision'])
     # Optional cancellation check; default exercises SIGTERM with an active child.
     if os.environ.get('DYNANAV_SCAN_TEST_CANCEL'):
      # Cancel is authoritative despite a leftover request.
      (mail/'observation.json').write_text(json.dumps(dict(run_id=run.name,waypoints=dict(active_seq=None))))
      time.sleep(.4)
      before=(mail/'planner_path.json').read_bytes();time.sleep(.3)
      assert before==(mail/'planner_path.json').read_bytes()
    finally:
     proc.terminate(); proc.wait(timeout=10)
     node.destroy_node();rclpy.shutdown();log.close()
     if child_pid:
      assert not Path('/proc/%s'%child_pid).exists(), 'orphan child'
     print('EXIT',proc.returncode,'CLEANUP_OK',not child_pid or not Path('/proc/%s'%child_pid).exists())
     print((run/'worker.log').read_text()[-1500:])

if __name__ == "__main__":
    main()
