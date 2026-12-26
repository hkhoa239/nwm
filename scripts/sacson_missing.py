import sys,json,re,io,pickle,urllib.request as U,numpy as np; sys.path.insert(0,str(__import__("pathlib").Path(__file__).parent))
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from pathlib import Path
from sacson_cut import cut,S,R,cv2,Image
P=re.compile(r'(.+)_(\d{8})_\d+$'); rd=lambda o,s:(R/f'external/{o}/data_splits/sacson/{s}/traj_names.txt').read_text().split()
OWN=R/'data/robot_nwm/sacson'; NEW=R/'data/downloads/sacson_missing'; D=R/'data/downloads/sacson_bags'; want={n for o in('nwm','raenwm') for s in('train','test') for n in rd(o,s)}; miss={n for n in want if not (OWN/n).exists()}
f=lambda n:'%s/%s.bag'%P.match(n).groups()
def dl(b):
    p=D/b
    if p.exists() and p.stat().st_size==F[b]: return
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.part'); U.urlretrieve('https://huggingface.co/datasets/franciszzj/SACSoN/resolve/main/'+b,t); assert t.stat().st_size==F[b],b; t.rename(p)
def work(b):
    out=dict(new=[],bad=[],chk=0,diff=[])
    try: X,J,T=cut(D/b)
    except Exception as e: out['bad'].append((b,repr(e)[:150])); return out
    base=b[:-4].replace('/','_')
    for k,ix in enumerate(T):
        n=f'{base}_{k}'; g=lambda i:Image.fromarray(cv2.cvtColor(cv2.imdecode(np.frombuffer(J[i],np.uint8),1),cv2.COLOR_BGR2RGB))
        if (OWN/n).exists():
            q=np.asarray(S(open(OWN/n/'traj_data.pkl','rb')).load()['position'],float); ok=len(q)==len(ix) and np.abs(q-X[ix,:2]).max()<1e-6; out['chk']+=ok
            if not ok: out['bad'].append((n,len(q),len(ix)))
            if k==0: h=io.BytesIO(); g(ix[0]).save(h,'JPEG'); out['diff'].append(float(np.abs(np.asarray(Image.open(h),float)-np.asarray(Image.open(OWN/n/'0.jpg').convert('RGB'),float)).mean()))
        elif n in miss:
            d=NEW/n; d.mkdir(parents=True,exist_ok=True)
            for j,i in enumerate(ix): g(i).save(d/f'{j}.jpg')
            pickle.dump({'position':X[ix,:2],'yaw':X[ix,2]},open(d/'traj_data.pkl','wb')); out['new'].append(n)
    return out
if __name__=='__main__':
    F={x['path']:x['size'] for x in json.load(U.urlopen('https://huggingface.co/api/datasets/franciszzj/SACSoN/tree/main?recursive=true&limit=1000')) if x['path'].endswith('.bag')}
    B=sorted({f(n) for n in miss}&set(F)); print('missing names',len(miss),'bags',len(B),'GB',round(sum(F[b] for b in B)/1e9,1),flush=True)
    with ThreadPoolExecutor(6) as e: list(e.map(dl,B))
    print('downloaded',flush=True)
    with ProcessPoolExecutor(6) as e: r=list(e.map(work,B))
    new={n for x in r for n in x['new']}; print('rebuilt',len(new),'still missing',sorted(miss-new)); print('own recordings re-checked, exact positions:',sum(x['chk'] for x in r),'problems',[y for x in r for y in x['bad']]); d=[y for x in r for y in x['diff']]; print('image diff after saving as JPEG: median %.3f max %.3f'%(np.median(d),max(d)))
    for o,w in (('raenwm',3416),('nwm',None)):
        n=c=0
        for t in rd(o,'test'):
            p=next((q/t/'traj_data.pkl' for q in(OWN,NEW) if (q/t/'traj_data.pkl').exists()),None)
            if p: c+=1; n+=len(range(3,len(S(open(p,'rb')).load()['position'])-64,8))
        print(o,'test recordings',c,'of',len(rd(o,'test')),'windows',n,'MatNWM' if w else '',w or '')
    it=S(open(R/'external/nwm/data_splits/sacson/test/navigation_eval.pkl','rb')).load(); ok=lambda x:any(all((q/str(x[0])/f'{i}.jpg').exists() for i in range(int(x[1])-3,int(x[1])+9)) for q in(OWN,NEW)); print('NWM 100 items complete:',sum(ok(x) for x in it))
