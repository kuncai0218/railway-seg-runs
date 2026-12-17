"""Post-training DEN8 tests. Separate from the immutable training code and outputs."""
import csv,io,sys,os,json,time,datetime,hashlib,argparse,msvcrt,subprocess,traceback
from pathlib import Path as P
from functools import lru_cache
from collections import defaultdict
def j(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def save(p,v):
    if p.exists():assert j(p)==v,p;return
    t=p.with_suffix('.tmp.'+str(os.getpid()))
    with t.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False,ensure_ascii=False)
    t.rename(p)
def log(*s):print(now(),*s,flush=True)
def prepare(r,arm,seed):
    c=j(r/'config_snt.json');a=c['args'];stat=j(r/'status.json');h=j(r/'epochs.json')
    assert stat['phase']=='complete' and len(h)==120 and stat['epoch']==120 and [x['epoch'] for x in h]==list(range(1,121))
    assert a['seed']==seed and a['head']=='h3_nos0' and not any(a[k] for k in ('smoke_steps','causal','scpc','rad_aug'))
    assert a['dataset']=='planet' and a['backbone_norm']=='gn' and c['params']['total']==1734897 and a['select_metric']=='miou'
    if arm!='H3':
        assert c['arm']==a['arm']==arm and c['counts']==[3300,110,640]
        assert c['sources']=={f.name:sha(f) for f in code.glob('*.py')}
        assert all(z['updates']==1650 and z['val_out']['trajectory']['multi']==2652593 for z in h)
    for dom in ['in','out']:
        assert stat['best'][dom]['epoch']==max(h,key=lambda z:z['val_'+dom]['miou'])['epoch']
    bi,bo=[stat['best'][x]['epoch'] for x in ('in','out')]
    jobs={'test_in':{'fixed120':120,'best_in':bi},'test_out':{'fixed120':120,'best_out':bo,'best_in_transfer':bi}}
    saved=sorted(int(f.stem[5:]) for f in r.glob('epoch[0-9][0-9][0-9].pth'))
    assert all(1<=n<=120 for n in saved) and set(range(10,121,10))<=set(saved)
    for x in jobs.values():
        assert set(x.values())<=set(saved)
        x.update({f'ep{n:03d}':n for n in saved})
    hashes={str(n):sha(r/f'epoch{n:03d}.pth') for v in jobs.values() for n in v.values()}
    out=dest/f'{arm}{seed}';out.mkdir(exist_ok=True)
    plan=dict(primary='test miou by domain',tie='earliest epoch',saved=saved,arm=arm,seed=seed,jobs=jobs,weights=hashes,config=sha(r/'config_snt.json'),epochs=sha(r/'epochs.json'),split=ref['split'],yaml=ref['yaml'],evaluator=sha(P(__file__)))
    save(out/'plan.json',plan)
    return out,plan,a

def evaluate(r,arm,seed):
    out,plan,a=prepare(r,arm,seed)
    if (out/'complete.json').exists():
        done=j(out/'complete.json')
        assert done['files']=={n:sha(out/n) for n in done['files']} and done['files']['plan.json']==sha(out/'plan.json')
        log('already verified',out);return
    log('start',arm,seed,'pid',os.getpid(),plan['jobs'])
    import train_count as T
    import torch,numpy as np
    torch.set_num_threads(2);T.seed_everything(seed)
    t34,here,up,data,cache=T.resolve_paths('planet')
    os.environ.update(ST3D_REPO=str(up),ST3D_DATA=str(data.parent),ST3D_CACHE=str(cache))
    for x in (t34,here,up,code):sys.path.insert(0,str(x))
    assert sha(data/'split.json')==plan['split'] and sha(up/'configs/dynamicearthnet.yaml')==plan['yaml']
    from data.datamodule import ImageDataModule
    import st3d_repro
    from pse_net import make_pse
    from utils.wrapper import load_yaml
    from snt_model import SNTNet
    cfg=load_yaml(up/'configs/dynamicearthnet.yaml')
    cfg['dataset'].update(path=str(data),split_file=str(data/'split.json'))
    cfg['computer']['accelerator']='cuda:0';cfg['run']['seed']=seed
    def net(ep):
        m=SNTNet(backbone=make_pse(cfg,a['backbone_opts']),in_channels=int(cfg['model']['num_channels']),num_classes=6,
          head_mode=a['head'],use_scpc=False,use_rad_aug=False,freeze_backbone=False,causal=False,
          ignore_index=int(cfg['dataset'].get('ignore_index',6)),drop=float(a['drop']))
        ck=torch.load(r/f'epoch{ep:03d}.pth',map_location='cpu',weights_only=True)
        assert ck['epoch']==ep
        m.load_state_dict(ck['model'],strict=True)
        return m.to('cuda:0').eval()
    summaries={};files=['plan.json']
    for part,jobs in plan['jobs'].items():
        epochs=sorted(set(jobs.values()))
        paths={n:out/f'{part}_ep{n:03d}.json' for n in epochs}
        prior=home/('official_tests_'+a_side)/f'{arm}{seed}'
        if (prior/'complete.json').is_file():
            done=j(prior/'complete.json')
            for n,f in paths.items():
                old=prior/f.name
                if f.name in done['files'] and not f.exists():
                    assert sha(old)==done['files'][f.name]
                    v=j(old)
                    assert v['arm']==arm and v['seed']==seed and v['weight_sha256']==plan['weights'][str(n)]
                    save(f,v)
                    log('reused',old)
        todo=[n for n in epochs if not paths[n].exists()]
        cross=part=='test_out'
        expected,events,areas=(640,7917572,10) if cross else (110,1211721,55)
        remaining=todo
        while remaining:
            todo=remaining[:12];remaining=remaining[12:]
            log(part,'epochs',todo)
            nets={ep:net(ep) for ep in todo}
            acc={ep:T.RichSCDAccumulator(6) for ep in todo}
            aois={ep:defaultdict(lambda:T.RichSCDAccumulator(6)) for ep in todo}
            ds=st3d_repro.make_set(cfg,'test',domain_shift=cross,cache=False)
            read=lru_cache(maxsize=1)(ds.load_data)
            ds.load_data=lambda i,tile,months,path:read(i,tile,tuple(months),path)
            assert len(ds)==expected and len(set(ds.sits_ids))==areas
            assert sorted(ds.sits_ids)==sorted(j(data/'split.json')['test' if cross else 'train'])
            dm=ImageDataModule(ds,ds,ds,2,0);dm.setup('test')
            num=0;digest=hashlib.sha256()
            with torch.inference_mode():
                for batch in dm.get_test_loader():
                    x=batch['data'].to('cuda:0');pos=batch['positions'].to('cuda:0');y=batch['gt'].numpy()
                    assert y.shape[1:]==(8,128,128),y.shape
                    names=[str(ds.sits_ids[int(i)]) for i in batch['idx']]
                    digest.update(y.tobytes());digest.update(repr(names).encode());digest.update(batch['positions'].numpy().tobytes())
                    for ep,m in nets.items():
                        pred=m(x,pos).argmax(dim=2).cpu().numpy().astype(np.uint8)
                        acc[ep].update(pred,y)
                        for i,g in enumerate(names):aois[ep][g].update(pred[i:i+1],y[i:i+1])
                    num+=len(y)
                    if num==2 or num%50==0 or num==expected:log(arm,part,num,expected)
            assert num==expected
            for ep in todo:
                z=acc[ep].compute()
                z['per_aoi']={k:v.compute() for k,v in sorted(aois[ep].items())}
                assert len(z['per_aoi'])==areas and z['true_changes']==events
                for k in ['exact_hits','true_changes','alarms']:
                    assert sum(v[k] for v in z['per_aoi'].values())==z[k]
                for k in ['full_valid','multi','count_correct','time_correct','exact_multi','silent_multi']:
                    assert sum(v['trajectory'][k] for v in z['per_aoi'].values())==z['trajectory'][k]
                for mtr in [z,*z['per_aoi'].values()]:
                    t=mtr['trajectory']
                    assert t['exact_multi']<=t['time_correct']<=t['count_correct']<=t['multi']-t['silent_multi']
                    mtr.update(strict_precision=100*mtr['exact_hits']/max(1,mtr['alarms']),strict_recall=100*mtr['exact_hits']/max(1,mtr['true_changes']))
                save(paths[ep],dict(arm=arm,seed=seed,epoch=ep,split=part,tiles=num,weight_sha256=plan['weights'][str(ep)],target_sha=digest.hexdigest(),metrics=z))
            read.cache_clear()
            del dm,read,ds,nets,acc,aois,m,x,pos
        for role,ep in jobs.items():
            f=paths[ep];v=j(f);z=v['metrics']
            assert v['epoch']==ep and v['split']==part and v['weight_sha256']==plan['weights'][str(ep)] and v['tiles']==expected and z['true_changes']==events
            files.append(f.name)
            brief={k:z[k] for k in ('miou','scs','strict_f1','stable_fpr','alarms','aba_exact_rec','trajectory')}
            summaries[part+'_'+role]=dict(epoch=ep,**brief)
            log(arm,part,role,ep,'SF1',z['strict_f1'])
        assert len({j(f)['target_sha'] for f in paths.values()})==1
    rows=[];selected={};hist=j(r/'epochs.json')
    for part in plan['jobs']:
        group=[]
        for ep in plan['saved']:
            m=summaries[f'{part}_ep{ep:03d}']
            t=m['trajectory']
            row=dict(split=part,epoch=ep,**{k:v for k,v in m.items() if k not in ('epoch','trajectory')},**t)
            row['val_miou']=hist[ep-1][part.replace('test','val')]['miou']
            group.append(row)
        rows.extend(group)
        def pick(pool,k):
            best=max(pool,key=lambda x:(x[k],-x['epoch']))
            ep=best['epoch'];return dict(epoch=ep,metric=k,score=best[k],weights=f'epoch{ep:03d}.pth',sha256=plan['weights'][str(ep)],metrics=best)
        selected[part]={key:pick(group,key) for key in ('miou','scs','strict_f1','multi_exact_pct')}
        selected[part]['miou_grid10']=pick([q for q in group if q['epoch']%10==0],'miou')
        log('TEST SELECTED',part,selected[part]['miou']['epoch'],selected[part]['miou']['score'])
    s=io.StringIO();cw=csv.DictWriter(s,fieldnames=rows[0]);cw.writeheader();cw.writerows(rows)
    table=out/'all_scores.csv';raw=s.getvalue().encode('utf-8-sig')
    if table.exists():assert table.read_bytes()==raw
    else:
        with table.open('xb') as writer:writer.write(raw)
    save(out/'test_selected.json',selected)
    files.extend(['all_scores.csv','test_selected.json'])
    save(out/'complete.json',dict(time=now(),test_selected=selected,results={k:v for k,v in summaries.items() if '_ep' not in k},files={name:sha(out/name) for name in files}))
    log('COMPLETE',arm,seed)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('side',choices=['local','yi']);p.add_argument('--home',type=P,default=P.cwd())
    p.add_argument('--baseline',type=P)
    p.add_argument('--worker',choices=['A','K','H3'])
    a=p.parse_args()
    home=a.home.resolve();code=home/'code'
    sys.path=[str(code)]+[s for s in sys.path if P(s).resolve()!=home]
    a_side=a.side;local=a.side=='local';seed=43 if local else 44
    root=home/('runs_'+a.side)
    dest=home/('all_tests_'+a.side);dest.mkdir(exist_ok=True)
    first='K' if local else 'A'
    ref=j(root/f'den8_{first}_s{seed}'/'config_snt.json')
    run=lambda arm:a.baseline.resolve() if arm=='H3' else root/f'den8_{arm}_s{seed}'
    if a.worker:
        evaluate(run(a.worker),a.worker,seed)
    else:
        lock=(dest/'watch.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        arms=list('KA' if local else 'AK')
        if a.baseline:arms.insert(1,'H3')
        log('watch',os.getpid(),arms,root)
        end=time.time()+48*3600
        attempts={k:0 for k in arms}
        cooldown={}
        while arms and time.time()<end:
            for arm in arms.copy():
                r=run(arm)
                if not (r/'status.json').exists() or j(r/'status.json')['phase']!='complete':continue
                if arm!='H3' and not any(x.get('phase')=='validated' and x.get('arm')==arm and x.get('seed')==seed for x in map(json.loads,(root/'queue.jsonl').read_bytes().splitlines())):continue
                if local and not (home/'official_tests_local'/f'{arm}{seed}'/'complete.json').exists():
                    if time.time()-cooldown.setdefault(arm,time.time())<900:continue
                cmd=[sys.executable,'-B','-X','utf8','-u',str(P(__file__).resolve()),a.side,'--home',str(home),'--worker',arm]
                if a.baseline:cmd+=['--baseline',str(a.baseline.resolve())]
                with (dest/f'{arm}{seed}.log').open('a',encoding='utf8') as fp:
                    rc=subprocess.call(cmd,cwd=code,stdout=fp,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                if rc==0:arms.remove(arm)
                else:
                    attempts[arm]+=1;log('failure',arm,rc,attempts[arm])
                    if attempts[arm]>=2:arms.remove(arm)
            if arms:time.sleep(40)
        if arms or max(attempts.values())>=2:raise RuntimeError(('review',arms,attempts))
        log('ALL_TESTS_COMPLETE',seed)
