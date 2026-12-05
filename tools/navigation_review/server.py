#!/usr/bin/env python3
"""Local history/live viewer; control writes require explicit fixed-run simulation mode."""
import argparse, hashlib, json, mimetypes, threading, time, gzip, math
from live import LiveReader
from control import SimulationControl, ControlError
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
import numpy as np

DEFAULT = Path('/home/hyh001/Documents/Codex/2026-11-12/task/multicamera_explore/main/evidence')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_grid(directory):
    manifest = directory / 'height_chart_000.json'
    payload = directory / 'height_chart_000.npz'
    metadata = json.loads(manifest.read_text())
    if metadata.get('schema') != 'operator_grid_export/v1':
        raise ValueError('Unsupported grid schema')
    if digest(payload) != metadata.get('npz_sha256'):
        raise ValueError('Grid source hash mismatch')
    resolution = metadata.get('resolution_m')
    if not isinstance(resolution, (float, int)) or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('Invalid grid resolution')
    with np.load(payload, allow_pickle=False) as grid:
        arrays = [grid[k] for k in ('ix', 'iy', 'code')]
        if any(a.ndim != 1 or a.dtype.kind not in 'iu' for a in arrays) or len({len(a) for a in arrays}) != 1:
            raise ValueError('Invalid grid arrays')
        cells = np.column_stack(arrays)
        if not np.isin(arrays[2], [0, 1]).all():
            raise ValueError('Invalid stored grid code; unknown must remain absent')
        if len(np.unique(cells[:, :2], axis=0)) != len(cells):
            raise ValueError('Duplicate grid cells')
    return dict(resolution_m=resolution, cells=cells.tolist(), metadata=metadata,
                sha256_verified=True, unknown_semantics='absent cells remain unknown',
                manifest_sha256=digest(manifest))

def load_data(root):
    frames, assets = [], {}
    for directory in sorted(root.glob('s[0-9][0-9]')):
        cloud_path = directory / 'measured_partial_cloud.npz'
        snapshot_path = directory / 'multicamera/snapshot.json'
        if not cloud_path.exists() or not snapshot_path.exists():
            continue
        observation = json.loads((directory / 'observation.json').read_text())
        snapshot = json.loads(snapshot_path.read_text())
        multicamera = json.loads((directory / 'multicamera_observation.json').read_text())
        archive = Path(snapshot['generation']) / 'multicamera'
        calibration=json.loads((archive/'calibration.json').read_text())
        mounts={c['camera_id']:c for c in calibration['cameras']}
        cameras = []
        for source in snapshot['source_frames']:
            path = (archive / source['rgb_path']).resolve()
            if not path.is_relative_to(archive.resolve()) or not path.is_file():
                raise ValueError('Invalid or missing camera source')
            key = f'/assets/{directory.name}/{source["camera_id"]}.png'
            assets[key] = path
            mount=mounts.get(source['camera_id'],{});yaw=mount.get('yaw_base_rad')
            direction='方向未核验'
            if isinstance(yaw,(float,int)):
                labels=['前 +X','左 +Y','后 −X','右 −Y'];quadrant=round(yaw/(math.pi/2))
                if abs(yaw-quadrant*math.pi/2)<.05: direction=labels[quadrant%4]
            cameras.append(dict(id=source['camera_id'], label=direction, yaw_base_rad=yaw,
                direction_frame='机器人机体坐标 +X前/+Y左/+Z上，不是地图固定方向',
                calibration_sha256=digest(archive/'calibration.json'),url=key, stamp_ns=source['stamp_ns'], sha256=digest(path)))
        with np.load(cloud_path, allow_pickle=False) as cloud:
            xyz = cloud['xyz']; stride = max(1, int(np.ceil(len(xyz) / 12000)))
            points = xyz[::stride]; points = points[np.isfinite(points).all(axis=1)]
            trajectory = cloud['lio_pose_xyz']; trajectory = trajectory[np.isfinite(trajectory).all(axis=1)]
            provenance = dict(generation=str(cloud['run_id']), frame=str(cloud['cloud_map_frame']),
                cloud_stage=str(cloud['cloud_stage']), cloud_source_interval_ns=[int(cloud['source_stamp_ns'].min()),int(cloud['source_stamp_ns'].max())],
                cloud_points_original=len(xyz), cloud_points_displayed=len(points), display_stride=stride,
                cloud_sha256=digest(cloud_path), snapshot_sha256=digest(snapshot_path),
                trajectory_source='exact-paired LIO poses, not post-VIO or ground truth',
                pose_source='post-VIO snapshot; historical freshness flag is not current freshness',
                camera_pose_skew_ns=multicamera['pose_minus_camera_ns'],
                cross_projection_available=False,
                cross_projection_reason='No verified same-time camera-to-map pose in this frozen observation; pixel clicks remain 2D. Depth/calibration existence alone is insufficient.',
                historical=True, control_enabled=False, observation_source=str(directory))
        frames.append(dict(id=directory.name, pose=observation['pose'], sim_s=observation['sim_s'],
            points=points.tolist(), trajectory=trajectory.tolist(), cameras=cameras, provenance=provenance,
            grid=load_grid(directory)))
    if not frames:
        raise ValueError('No supported frozen evidence snapshots')
    return dict(schema='navigation-review/v1', mode='historical-read-only', frames=frames), assets

def handler(data, assets, live=None, control=None):
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/api/control' and control is not None:
                body,content_type=json.dumps(control.status(),allow_nan=False,ensure_ascii=False).encode(),'application/json; charset=utf-8'
            elif route == '/control.js' and control is not None:
                body,content_type=Path(__file__).with_name('control.js').read_bytes(),'application/javascript; charset=utf-8'
            elif route == '/api/live' and live is not None:
                result=live.poll(); history=result.get('history',[]); after=parse_qs(urlsplit(self.path).query).get('after',[''])[0]
                if after:
                    found=next((i for i,h in enumerate(history) if h['id']==after),None)
                    if found is not None: result['history']=history[found+1:]
                body, content_type = json.dumps(result, allow_nan=False, ensure_ascii=False).encode(), 'application/json; charset=utf-8'
            elif live is not None and route.startswith('/live/'):
                with live.lock: body = live.assets.get(route)
                if body is None: self.send_error(404); return
                content_type = 'image/png'
            elif route == '/api/data':
                body, content_type = payload, 'application/json; charset=utf-8'
            elif route in ('/', '/index.html'):
                body, content_type = Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8'
                if control is not None:body=body.replace(b'</body>',b'<script src="/control.js"></script></body>')
            elif route in assets:
                body, content_type = assets[route].read_bytes(), 'image/png'
            else:
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            if route == '/api/control' and control is not None:
                body,content_type=json.dumps(control.status(),allow_nan=False,ensure_ascii=False).encode(),'application/json; charset=utf-8'
            elif route == '/control.js' and control is not None:
                body,content_type=Path(__file__).with_name('control.js').read_bytes(),'application/javascript; charset=utf-8'
            elif route == '/api/live' and 'gzip' in self.headers.get('Accept-Encoding',''):
                body=gzip.compress(body,compresslevel=1); self.send_header('Content-Encoding','gzip')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            if control is None or urlsplit(self.path).path!='/api/control':
                self.send_error(405, 'Read-only review; no robot commands');return
            host=self.headers.get('Host','');port=self.server.server_address[1]
            if host not in (f'127.0.0.1:{port}',f'localhost:{port}') or self.headers.get('Origin')!=f'http://{host}':
                self.send_error(403,'Same-origin localhost only');return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16384 or self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ControlError('Bounded JSON required')
                value=json.loads(self.rfile.read(length))
                if self.headers.get('X-Navigation-Control')!=control.nonce:raise ControlError('Missing local control session')
                result=control.execute(value);code=200
            except (ValueError,ControlError) as error:result={'state':'not_submitted','error':str(error)};code=409
            body=json.dumps(result,ensure_ascii=False,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    return Handler

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=DEFAULT)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--live-run', type=Path, help='Explicit existing run; otherwise discover recent run in known roots')
    p.add_argument('--control-config',type=Path,help='Explicit trusted run_case simulation config; default remains read-only')
    p.add_argument('--pipeline-checkout',type=Path)
    p.add_argument('--control-log',type=Path)
    args = p.parse_args()
    control=None
    if any((args.control_config,args.pipeline_checkout,args.control_log)):
        if not all((args.control_config,args.pipeline_checkout,args.control_log)):p.error('All three explicit control options required')
        control=SimulationControl(args.control_config,args.pipeline_checkout,args.control_log)
        if args.live_run and args.live_run.resolve()!=control.run:p.error('Live source must match bound simulation')
        args.live_run=control.run
    data, assets = load_data(args.evidence.resolve())
    live = LiveReader(args.live_run)
    def watch():
        while True:
            try: live.poll()
            except Exception as e: print('Live read unavailable:',type(e).__name__,flush=True)
            time.sleep(1)
    threading.Thread(target=watch,daemon=True).start()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(data, assets, live, control))
    print(f'Navigation review: http://127.0.0.1:{args.port} | {len(data["frames"])} historical snapshots | '+('explicit bound simulation control' if control else 'read-only; no control'), flush=True)
    server.serve_forever()
if __name__ == '__main__': main()
