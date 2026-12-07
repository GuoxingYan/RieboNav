"""用固定相机的高斯 RGB-D 和逐像素射线求交生成柱后行人短片。"""
import argparse
from pathlib import Path
import json, math
import sys
import imageio.v2 as io
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.recording.mcap import NavigationMcapWriter



def main():
    """读取固定机位 RGB-D，输出合成人物和无人对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/ackermann-50/route_0047"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dynamic-pedestrians/occlusion"))
    args = parser.parse_args()
    source, out = args.source, args.output
    if any((out / name).exists() for name in ("control.mcap", "walker.mcap", "control.mp4", "walker.mp4", "visibility.json")):
        raise FileExistsError(f"输出目录已有演示结果，拒绝覆盖：{out}")
    out.mkdir(parents=True, exist_ok=True)
    bg=np.array(Image.open(source/'rgb_0000.png').convert('RGB')); scene=np.array(Image.open(source/'depth_0000.tiff'))
    pose=json.loads((source/'navigation_poses.json').read_text())['frames'][0]
    h,w=scene.shape; f=w/(2*math.tan(math.radians(69/2))); cy=(h-1)/2; cx=(w-1)/2
    v,u=np.mgrid[:h,:w]; rays=np.stack([(u-cx)/f,(cy-v)/f,np.ones_like(u)],axis=-1)
    cam=dict(width=w,height=h,fx=f,fy=f,cx=cx,cy=cy)

    def actor(t):
        """按交替步态构造椭球肢段，计算每像素最近交点和漫反射颜色。"""
        depth=np.full((h,w),np.inf); color=bg.copy(); phase=t*5.7; z=12.; center=(421-cx)*z/f+(t-3)*1.02
        def part(a,b,r1,r2,paint):
            """将相机射线变换到椭球局部空间并求前表面。"""
            a,b=np.array(a),np.array(b); axis=b-a; length=np.linalg.norm(axis); axis/=length; normal=np.cross(axis,[0,0,1]); normal/=np.linalg.norm(normal); cross=np.cross(axis,normal); mid=(a+b)/2+[center,-1.5,z]; basis=np.stack([normal/r1,cross/r2,axis/(length/2+.025)],axis=1); px=int(cx+f*mid[0]/mid[2]); py=int(cy-f*mid[1]/mid[2]); radius=int(f*(max(length/2+.025,r1,r2)+.04)/(z-.5)*1.5)+4; sl=np.s_[max(0,py-radius):min(h,py+radius),max(0,px-radius):min(w,px+radius)]; q=rays[sl]@basis; o=mid@basis; A=np.sum(q*q,axis=-1); B=q@o; disc=B*B-A*(o@o-1); hit=(B-np.sqrt(np.maximum(0,disc)))/A; keep=(disc>=0)&(hit<depth[sl]); n=(q*hit[...,None]-o)@basis.T; n/=np.maximum(1e-8,np.linalg.norm(n,axis=-1,keepdims=True)); shade=.76+.23*np.maximum(0,n@np.array([-.3,.5,-.8])); color[sl][keep]=(shade[keep,None]*paint).astype('uint8'); depth[sl][keep]=hit[keep]
        blue=np.array([49,77,91]); skin=np.array([192,147,118]); shirt=np.array([176,101,67]); shoe=np.array([52,48,45]); bob=.023*np.cos(phase*2)
        for sign in [-1,1]:
            s=np.sin(phase)*sign; zz=sign*.105; hip=[0,.9+bob,zz]; knee=[.14*s+.045,.5+.05*max(s,0),zz]; foot=[.29*s,.085+.11*max(0,sign*np.cos(phase)),zz]; part(hip,knee,.11,.1,blue);part(knee,foot,.075,.07,blue);part([foot[0]-.04,foot[1],zz],[foot[0]+.14,foot[1]-.012,zz],.055,.073,shoe)
        part([0,.83+bob,0],[0,1.45+bob,0],.145,.225,shirt);part([.01,1.46+bob,0],[.01,1.71+bob,0],.105,.093,skin);part([0,1.60+bob,0],[-.01,1.73+bob,0],.107,.096,shoe);part([.092,1.579+bob,0],[.122,1.566+bob,0],.023,.025,skin)
        for sign in [-1,1]:
            s=-np.sin(phase)*sign; zz=sign*.19; elbow=[.13*s-.02,1.18+bob,zz];part([0,1.42+bob,zz],elbow,.075,.07,shirt);part(elbow,[.24*s+.055,.97+bob,zz],.05,.048,skin)
        return depth,color

    counts=[]
    for active,name in [(False,'control'),(True,'walker')]:
        writer=NavigationMcapWriter(out/(name+'.mcap'),name,cam,dict(rgb=dict(encoding='h264',fps=10),depth=dict(encoding='16UC1',scale_m=.01),depth_preview=dict(enabled=False)),start_time_ns=1795500000000000000)
        try:
            with io.get_writer(str(out/(name+'.mp4')),fps=10,macro_block_size=2) as movie:
                for i in range(61):
                    rgb=bg.copy(); depth=scene.copy()
                    if active:
                        body,col=actor(i/10); mask=np.isfinite(body)&(body<scene); rgb[mask]=col[mask];depth[mask]=body[mask];counts.append(int(mask.sum()));assert np.array_equal(rgb[~mask],bg[~mask]);assert np.array_equal(depth[~mask],scene[~mask],equal_nan=True)
                    movie.append_data(rgb);writer.add_frame(writer.timestamp_ns(i/10),rgb,depth,pose['position'],pose['xyzw'],i)
            writer.finish()
        except BaseException:
            writer.abort();raise
    print(counts);(out/'visibility.json').write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
