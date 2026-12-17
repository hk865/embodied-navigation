"""固定解析运动。位姿只供渲染和离线评估，机体系比力与角速度单独生成。"""
import json
from pathlib import Path

import numpy as np

ROUTES = json.loads((Path(__file__).resolve().parents[1]/"routes.json").read_text())
START, STOP = 1, 14
RATE = 200


class Course:
    def __init__(self, zone):
        o, target, self.left, self.right = np.asarray(ROUTES[zone], dtype=float)
        self.sign = np.sign(target[0]-o[0])
        self.center = o + [.66*self.sign, 0, 0]
        if zone == "stairs":
            self.left[2] = self.right[2] = .01

    def state(self, t):
        """用五次时间律驱动闭合椭圆，首尾速度和加速度为零。"""
        u = np.clip((t-2.5)/10., 0., 1.)
        a = 2*np.pi*u**3*(10-15*u+6*u*u)
        v = 2*np.pi*3*u*u*(1-u)**2
        w = 2*np.pi*.6*u*(1-u)*(1-2*u)
        c, s = np.cos(a), np.sin(a)
        dx, dy = .54*self.sign, 1.45
        p = self.center + [dx*s, -dy*c, 0.]
        yaw = .23*s+.05*np.sin(2*a)
        gyro = (.23*c+.10*np.cos(2*a))*v
        ax = dx*(c*w-s*v*v)
        ay = dy*(s*w+c*v*v)
        cy, sy = np.cos(yaw), np.sin(yaw)
        return p, yaw, np.array([0.,0.,gyro,cy*ax+sy*ay,-sy*ax+cy*ay,9.81])

    def walker(self, t):
        """在平台完成两次方向相反的穿越，间隔留出静态复查。"""
        for start, a, b in [(3.65,self.right,self.left),(8.15,self.left,self.right)]:
            speed = 1.08
            elapsed = t-start
            fraction = elapsed*speed/np.linalg.norm(b-a)
            if 0. <= fraction <= 1.:
                return a+fraction*(b-a), np.arctan2(b[1]-a[1],0.), elapsed, speed
        return (0.,0.,-500.), 0., 0., 0.

    def export(self, root):
        imu_noise = [.0015]*3+[.025]*3
        rng = np.random.default_rng(1742)
        with (root/"imu.csv").open("x") as imu, (root/"truth.tum").open("x") as truth:
            print("stamp_ns,wx,wy,wz,ax,ay,az", file=imu)
            for k in range(START*RATE-4,STOP*RATE+5):
                p, yaw, values = self.state(k/RATE)
                noise = rng.normal(0,imu_noise)
                print(k*(10**9//RATE),*(values+noise),sep=",",file=imu)
                print(f"{k/RATE:.9f}",*p,0.,0.,np.sin(.5*yaw),np.cos(.5*yaw),file=truth)
        m = self.sign
        calib = dict(fx=384.,fy=384.,cx=384.,cy=216.,width=768,height=432,
                     Rcl=[0.,-m,0.,0.,0.,-1.,m,0.,0.],Pcl=[0.,0.,0.],
                     lens="pinhole",distortion=[0.]*5,imu_T_lidar=np.eye(4).ravel().tolist(),
                     imu_noise_per_sample=imu_noise,seed=1742,gravity_mps2=9.81)
        (root/"calib.json").write_text(json.dumps(calib,indent=2))
