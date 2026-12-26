import sys,pickle,io,numpy as np,cv2
from pathlib import Path
from PIL import Image
from rosbags.highlevel import AnyReader
class S(pickle.Unpickler):
    def find_class(s,m,n):
        if m.split('.')[0]=='numpy' or (m,n)==('_codecs','encode'): return super().find_class(m,n)
        raise pickle.UnpicklingError((m,n))
def yaw(q): return np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y**2+q.z**2))
def cut(p,rate=4.):                                   # NoMaD get_images_and_odom + filter_backwards
    im=od=None; I=[]; O=[]
    with AnyReader([p]) as r:
        c=[x for x in r.connections if x.topic in('/fisheye_image/compressed','/odometry')]; last=r.start_time/1e9
        for con,t,raw in r.messages(c):
            if con.topic=='/odometry': od=raw,con.msgtype
            else: im=raw,con.msgtype
            if t/1e9-last>=1/rate:
                if im and od: I.append(im); O.append(od); last=t/1e9
        P=[]
        for b,mt in O: x=r.deserialize(b,mt).pose.pose; P.append([x.position.x,x.position.y,yaw(x.orientation)])
        J=[bytes(r.deserialize(b,mt).data) for b,mt in I]
    P=np.array(P); T=[]; start=True; new=[]
    for i in range(1,len(P)):
        d=P[i,:2]-P[i-1,:2]; back=d@np.array([np.cos(P[i-1,2]),np.sin(P[i-1,2])])<1e-5
        if not back:
            if start: new=[i-1]; start=False
            elif i==len(P)-1: T.append(new)
            else: new.append(i-1)
        elif not start: T.append(new); start=True
    return P,J,T
R=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for p in sorted((R/'data/downloads/sacson_bags').rglob('*.bag')):
        P,J,T=cut(p); base=p.parent.name+'_'+p.stem; print(base,'samples',len(P),'segments',len(T))
        for k,ix in enumerate(T):
            h=R/'data/robot_nwm/sacson'/f'{base}_{k}'; m=f'   _{k} frames {len(ix)}'
            if h.exists():
                q=S(open(h/'traj_data.pkl','rb')).load()['position']; m+=f' | ours {len(q)}'
                if len(q)==len(ix): m+=' max position diff %.4f m'%np.abs(np.asarray(q,float)-P[ix,:2]).max(); a=np.asarray(Image.open(h/'0.jpg').convert('RGB'),float); b=cv2.cvtColor(cv2.imdecode(np.frombuffer(J[ix[0]],np.uint8),1),cv2.COLOR_BGR2RGB); m+=f' raw image {b.shape}'+(' image diff %.2f'%np.abs(a-b).mean() if a.shape==b.shape else '')
            else: m+=' | NEW'
            print(m)
