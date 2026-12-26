"""公开网络加一张全图共用的类别转移表：三组对照（DynamicEarthNet，Planet 八期四波段六类，种子43，每组120轮）。
本文件只管网络、优化器、损失和推理；数据、采样、选轮、统一评测用你机器上 CoDEx DEN 那套。

三组，按这个顺序训，一次一组：
  st3d_tab   ST3DUNet，后面接一张 6×6 转移表（所有像元、所有时段共用同一张，可学），和网络一起从头训
  st3d_none  ST3DUNet 本身，什么都不接，其余训练方式与上一组完全相同
  scan_tab   SCanNet（按时间顺序逐对跑 7 次），后面接同样的一张转移表，一起从头训

官方代码不在本文件里；读入时核对哈希，只在内存里改 import 行，不改磁盘文件：
  ST3DUNet  提交 840f76e679a65d36fcace69225d8360b89ee3540，你机器上 t34_peer_1119 包里的 upstream 目录就是
  SCanNet   DingLei14/SCanNet 提交 9c80d463bd0ca8cacca68b71c8b9adb7efd9f7a3，你做 MuDS SCanNet 时用过的那份

自检（CPU）：python pubnet_table_1227.py <ST3DUNet 的 upstream 目录> <SCanNet 仓库根目录>    三组都显示“一致”才算通过
"""
import sys,types,ast,hashlib,random
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
ARMS=('st3d_tab','st3d_none','scan_tab')
T,K,C=8,6,4                      # 期数、类别数、波段数；标签等于 K 的像元忽略
WEIGHT=(.874874,.726369,.3479,2.786109,.440553,.824195)
SHA={'models/positional_encoding.py':'620b98f7c51323209a483bea3e83a2caeae347ad2ba6be75af1d080daed16bb3',
     'models/ltae3d.py':'f35c4d629104067bb8d2c48f3a90d81a8bd3b52813f5edf49d9eeab094bda18a',
     'models/st3dunet.py':'f31d179a6751cf3416c83fff9b032c6be6c996495ff0ac8ee3357248e1296451',
     'utils/misc.py':'e25105a78e6269b6b2551b8783948ffbee8658e3e36f34677bd3d7686fdcc961',
     'models/CSWin_Transformer.py':'89e8c888fc20cf9666b2acce68723712a3ee96877680eac27138397b19698885',
     'models/SCanNet.py':'e2010d7df3a46acff53ce289edfbfcfe54cde389ad54064f80f3c1566e514e50'}

# ---------------------------------------------------------------- 读官方代码
def _source(root,rel):
    b=(Path(root)/rel).read_bytes();ok={hashlib.sha256(v).hexdigest() for v in (b,b.replace(b'\r\n',b'\n'),b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))}
    if SHA[rel] not in ok:raise RuntimeError(f'{rel} 与指定提交不一致')
    return b.decode('utf8')
def _module(name,text,swap=()):
    for a,b in swap:
        assert text.count(a)==1,(name,a);text=text.replace(a,b)
    m=types.ModuleType(name);sys.modules[name]=m
    try:exec(compile(text,name+'.py','exec'),m.__dict__)
    except Exception:del sys.modules[name];raise
    return m
def _st3d(root):
    if 'pub_st3dunet' not in sys.modules:
        _module('pub_st3d_pos',_source(root,'models/positional_encoding.py'))
        m=_module('pub_st3d_ltae',_source(root,'models/ltae3d.py'),[('from models.positional_encoding import','from pub_st3d_pos import')])
        m.LTAE3D.attn_mode='ltae'   # 官方类用到这个量却从未赋值，不设第一次前向就报错；只有这个取值与下游形状相符
        _module('pub_st3dunet',_source(root,'models/st3dunet.py'),[('from models.ltae3d import','from pub_st3d_ltae import')])
    return sys.modules['pub_st3dunet'].ST3DUNet(   # 官方 configs/dynamicearthnet.yaml 的取值
        input_dim=C,output_dim=K,encoder_widths=[32,32,32,64],decoder_widths=[16,16,32,64],str_conv_k=4,str_conv_s=2,str_conv_p=1,n_head=16,d_model=128,d_k=4,mlp=[128,64],
        image_size=128,patch_size_spatial=4,depth_spatial=2,heads_spatial=4,emb_dim_spatial=128,dropout=.1,heads_cross=4,dropout_cross=.1)
def _scan(root):
    import torchvision.models as tv
    if 'pub_scannet' not in sys.modules:
        t=_source(root,'utils/misc.py');fn=next(i for i in ast.parse(t).body if isinstance(i,ast.FunctionDef) and i.name=='initialize_weights')
        _module('pub_scan_misc','from torch import nn\n'+ast.get_source_segment(t,fn))
        _module('pub_scan_cswin',_source(root,'models/CSWin_Transformer.py'))
        _module('pub_scannet',_source(root,'models/SCanNet.py'),[('from utils.misc import','from pub_scan_misc import'),('from models.CSWin_Transformer import','from pub_scan_cswin import')])
    fn=tv.resnet34
    with patch.object(tv,'resnet34',lambda *a,**k:fn(weights=None)):   # 不加载预训练权重
        return sys.modules['pub_scannet'].SCanNet(in_channels=C,num_classes=K,input_size=128)

# ---------------------------------------------------------------- 外壳：给出每期类别分，以及每期 32 通道特征
class St3d(nn.Module):
    def __init__(s,net):
        super().__init__();s.net=net;s._f=None;net.out_conv[2].register_forward_hook(lambda m,i,o:setattr(s,'_f',o))
    def forward(s,x,pos):
        z=s.net(x,pos);f=s._f[:,:,:T].transpose(1,2).flatten(0,1);s._f=None;return z,f
    def own_loss(s,y,w):return None
class Scan(nn.Module):
    """每期类别分＝该期在左右两个相邻对里的类别概率平均后取对数（首尾只有一个）；每期特征＝两端解码特征各投到 32 通道后同样平均。"""
    def __init__(s,net):
        super().__init__();s.net=net;s.pa=nn.Conv2d(128,32,1);s.pb=nn.Conv2d(128,32,1);s._f={};s.saved=None
        net.classifierA.register_forward_hook(lambda m,i,o:s._f.__setitem__('a',i[0]));net.classifierB.register_forward_hook(lambda m,i,o:s._f.__setitem__('b',i[0]))
    def forward(s,x,pos=None):
        Z,A,B=[],[],[]
        for j in range(T-1):Z.append(s.net(x[:,j],x[:,j+1]));A.append(s.pa(s._f['a']));B.append(s.pb(s._f['b']))
        s._f.clear();s.saved=Z if s.training else None
        mix=lambda l,r:torch.stack([l[0]]+[(l[j]+r[j-1])/2 for j in range(1,T-1)]+[r[-1]],1)
        p=mix([z[1].softmax(1) for z in Z],[z[2].softmax(1) for z in Z]);f=mix(A,B).flatten(0,1)
        return p.clamp_min(1e-8).log(),F.interpolate(f,x.shape[-2:],mode='bilinear',align_corners=False)
    def own_loss(s,y,w):
        """SCanNet 自己的三项损失，与你做 MuDS SCanNet 时的公式相同，只是 7 对的计算图一起留着，最后一次反传。"""
        ok=(y>=0)&(y<K);den=(w[y.clamp(0,K-1)]*ok).sum().clamp_min(.01);S=[]
        ce=lambda l,t:F.cross_entropy(l,t,weight=w,ignore_index=K,reduction='sum');avg=lambda t,m:(t*m).sum()/m.sum().clamp_min(1)
        for j,(z,u,v) in enumerate(s.saved):
            a,b=y[:,j],y[:,j+1];good=ok[:,j]&ok[:,j+1];chg=(a!=b)&good;st=good&~chg;z=z[:,0]
            sem=(ce(u,a)*(1 if j==0 else .5)+ce(v,b)*(1 if j==T-2 else .5))/den
            bc=(.25*avg(F.softplus(-z),chg)+.75*avg(F.softplus(z),st))/(T-1)
            sim=F.cosine_similarity(u.softmax(1),v.softmax(1),dim=1)
            S.append(torch.stack((sem,bc,avg(torch.where(chg,(sim-.1).relu(),1-sim),good)/(T-1))))
        s.saved=None;return torch.stack(S).sum(0).sum()

# ---------------------------------------------------------------- 转移表和序列推断（标准的线性链条件随机场）
class Table(nn.Module):
    """每期类别分＝网络的类别分＋小系数×一个逐期辅助分类头；相邻两期之间只有一张共用的 6×6 转移表，不看影像。"""
    def __init__(s,drop=.15):
        super().__init__();blk=lambda:[nn.Conv2d(32,32,3,padding=1,bias=False),nn.GroupNorm(4,32),nn.GELU(),nn.Dropout2d(drop)]
        s.feat=nn.Sequential(*blk());s.side=nn.Sequential(*blk(),nn.Conv2d(32,K,1))
        s.mix=nn.Parameter(torch.tensor(-.85));s.table=nn.Parameter(torch.eye(K)*.25)
    def forward(s,z,f):
        side=s.side(s.feat(f)).view_as(z);return z+.5*torch.sigmoid(s.mix)*side,side
def _flat(u):return u.permute(0,3,4,1,2).reshape(-1,T,K).float()
def _logz(u,p):
    a=u[:,0]
    for t in range(1,T):a=u[:,t]+torch.logsumexp(a[:,:,None]+p,1)
    return torch.logsumexp(a,1)
def _marginal(u,p):
    f=[u[:,0]]
    for t in range(1,T):f.append(u[:,t]+torch.logsumexp(f[-1][:,:,None]+p,1))
    b=[torch.zeros_like(u[:,0])]
    for t in range(T-2,-1,-1):b.insert(0,torch.logsumexp(p+(u[:,t+1]+b[0])[:,None],2))
    return torch.stack([f[t]+b[t] for t in range(T)],1)-torch.logsumexp(f[-1],1)[:,None,None]
class Net(nn.Module):
    def __init__(s,arm,base):super().__init__();s.arm=arm;s.base=base;s.tab=Table() if arm.endswith('_tab') else None
    def parts(s,x,pos):
        z,f=s.base(x,pos)
        if s.tab is None:return z,z,None
        u,side=s.tab(z,f);return z,u,side

# ---------------------------------------------------------------- 你要调用的函数
def build(arm,st3d_root,scan_root):
    """先重置种子43，再调用。随机初始化，不加载外部预训练。"""
    assert arm in ARMS;return Net(arm,Scan(_scan(scan_root)) if arm.startswith('scan') else St3d(_st3d(st3d_root)))
def optimizer(net):
    """AdamW 两组参数，学习率都是 1e-4：网络部分衰减 0.001，转移表那一小块衰减 0.01；余弦周期250、最低1e-6，每轮末 sched.step()。每步梯度裁剪5（全部参数一起算）。"""
    g=[{'params':list(net.base.parameters()),'weight_decay':.001}]
    if net.tab is not None:g.append({'params':list(net.tab.parameters()),'weight_decay':.01})
    o=torch.optim.AdamW(g,lr=1e-4);return o,torch.optim.lr_scheduler.CosineAnnealingLR(o,250,eta_min=1e-6)
def loss(net,x,y,pos,w):
    """训练用。x（批,8,4,128,128）、y（批,8,128,128）取值0到6（6忽略）、pos（批,8）、w 是六个类别权重。返回可反传的总损失和各分项。"""
    y=y.long();z,u,side=net.parts(x,pos);ok=y!=K;yc=y.clamp(0,K-1)
    ce=lambda a:F.cross_entropy(a.flatten(0,1),y.flatten(0,1),weight=w,ignore_index=K,reduction='sum')/(w[yc]*ok).sum().clamp_min(.01)
    if net.tab is None:l=ce(z);return l,dict(ce=l.detach())
    a,b=ce(z),ce(u)
    # 序列负对数似然：没有标签的日期对所有类别求和；每个像元的权重＝有标签日期的类别权重平均，序列里有变化的再乘2.5
    U=_flat(u);yy=y.permute(0,2,3,1).reshape(-1,T);lab=yy!=K;keep=lab.any(1);U,yy,lab=U[keep],yy[keep],lab[keep];yk=yy.clamp(0,K-1)
    only=torch.where(lab[...,None]&~F.one_hot(yk,K).bool(),torch.full_like(U,-1e4),U);p=net.tab.table[None].float()
    q=(w[yk]*lab).sum(1)/lab.float().sum(1).clamp_min(1);q=torch.where(((yy[:,1:]!=yy[:,:-1])&lab[:,1:]&lab[:,:-1]).any(1),q*2.5,q)
    seq=((_logz(U,p)-_logz(only,p))*q).sum()/q.sum().clamp_min(1e-6)
    # 辅助分类头：逐期交叉熵，紧挨着变化的两期权重乘2
    c=(y[:,1:]!=y[:,:-1])&ok[:,1:]&ok[:,:-1];e=torch.zeros_like(ok);e[:,1:]|=c;e[:,:-1]|=c;m=(1+e.float())*ok*w[yc]
    aux=(F.cross_entropy(side.flatten(0,1),y.flatten(0,1),ignore_index=K,reduction='none').view_as(m)*m).sum()/m.sum().clamp_min(1)
    l=.5*a+.5*b+seq+.5*aux;d=dict(net=a.detach(),unary=b.detach(),seq=seq.detach(),side=aux.detach());own=net.base.own_loss(y,w)
    if own is not None:l=l+own;d['own']=own.detach()
    return l,d
@torch.no_grad()
def forward(net,x,pos):
    """验证、测试用，net 先 eval()。返回（批,8,6,128,128）的逐期类别分数；逐期 argmax 就是“逐期读法”的八期类别。"""
    z,u,_=net.parts(x,pos)
    if net.tab is None:return z
    B,H,W=len(x),*x.shape[-2:];return _marginal(_flat(u),net.tab.table[None].float()).view(B,H,W,T,K).permute(0,3,4,1,2)
@torch.no_grad()
def scores(net,x,pos):
    """只给 *_tab 两组用：返回每个像元的八期类别分（像元数,8,6）和转移表（6,6）。"""
    _,u,_=net.parts(x,pos);return _flat(u),net.tab.table.detach().float()
@torch.no_grad()
def decode(u,p,c=0.):
    """总分最高的一整条八期类别串（维特比算法）；每换一次类别扣 c 分，c=0 就是普通维特比。返回（像元数,8）。"""
    p=(p-c*(1-torch.eye(K,device=p.device)))[None];a=u[:,0];back=[]
    for t in range(1,T):a,i=(a[:,:,None]+p).max(1);back.append(i);a=a+u[:,t]
    z=[a.argmax(1)]
    for i in back[::-1]:z.append(i.gather(1,z[-1][:,None])[:,0])
    return torch.stack(z[::-1],1)
@torch.no_grad()
def switch_counts(net,blocks,dev,grid=8192,limit=14.):
    """训完后跑一次（只给 *_tab 两组，不看标签）：同区验证集上，两种读法各换了多少次类别。
    blocks 依次给出同区验证集的每一块 (x,pos)，批量1，顺序同验证加载器；每块固定抽 4096 个像元。返回的字典整个存成 json 发回。"""
    net.eval();g=torch.Generator().manual_seed(1);U=[];n0=0;num=lambda q:int((q[:,1:]!=q[:,:-1]).sum())
    for x,pos in blocks:
        u,p=scores(net,x.to(dev).float(),pos.to(dev));j=torch.randperm(len(u),generator=g)[:4096].to(dev);u=u[j];n0+=num(_marginal(u,p[None]).argmax(2));U.append(u)
    U=torch.cat(U);cs=[-limit+2*limit*i/grid for i in range(1,grid)]
    return dict(pixels=len(U),per_date=n0,c_first=cs[0],c_step=2*limit/grid,viterbi=[num(decode(U,p,c)) for c in cs])

# ---------------------------------------------------------------- 自检
def seed(n):random.seed(n);np.random.seed(n);torch.manual_seed(n)
def digest(net):
    h=hashlib.sha256()
    for t in net.state_dict().values():h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def toy(arm,st3d_root,scan_root):
    """与真实数据无关的固定小例子：初始参数、一次损失和梯度、推理结果。关掉随机失活，避免不同机器的随机数实现不同。"""
    seed(43);net=build(arm,st3d_root,scan_root);r=dict(params=sum(p.numel() for p in net.parameters()),init=digest(net));net.train()
    for m in net.modules():
        if isinstance(m,(nn.Dropout,nn.Dropout2d,nn.Dropout3d)):m.p=0.
        if isinstance(m,nn.MultiheadAttention):m.dropout=0.
    g=torch.Generator().manual_seed(7);x=torch.randn(2,T,C,128,128,generator=g);y=torch.randint(0,K+1,(2,1,8,8),generator=g).repeat(1,T,1,1)
    flip=torch.rand(2,T,8,8,generator=g)<.15;y=torch.where(flip,torch.randint(0,K+1,(2,T,8,8),generator=g),y).repeat_interleave(16,2).repeat_interleave(16,3)
    pos=(torch.arange(T)*30)[None].repeat(2,1);l,d=loss(net,x,y,pos,torch.tensor(WEIGHT));l.backward()
    r.update(loss=float(l.detach()),grad=float(nn.utils.clip_grad_norm_(net.parameters(),5)),parts={k:round(float(v),6) for k,v in d.items()})
    net.eval();z=forward(net,x[:1],pos[:1]);assert tuple(z.shape)==(1,T,K,128,128) and bool(torch.isfinite(z).all());r['changes']=int((z.argmax(2)[:,1:]!=z.argmax(2)[:,:-1]).sum())
    if net.tab is not None:
        u,p=scores(net,x[:1],pos[:1]);q=[decode(u,p,c) for c in (0.,.5)];r['viterbi']=[int((v[:,1:]!=v[:,:-1]).sum()) for v in q]
        i=torch.arange(0,len(u),997);best=lambda v,c:sum(u[i,t].gather(1,v[i,t,None])[:,0] for t in range(T))+sum(p[v[i,t],v[i,t+1]]-c*(v[i,t]!=v[i,t+1]) for t in range(T-1))
        for v,c in zip(q,(0.,.5)):   # 任意改动几期，总分都不应更高
            for _ in range(200):
                o=torch.where(torch.rand(v.shape,generator=g)<.3,torch.randint(0,K,v.shape,generator=g),v);assert bool((best(o,c)<=best(v,c)+1e-3).all())
    return r
REF={'st3d_tab':dict(params=1671057,init='8ba6479f4a1042571f8a080969296965b562d383e43c29ea58c2a5e22a2d7afe',loss=15.497331,grad=35.175224,changes=1806),
     'st3d_none':dict(params=1652262,init='30774e1b327bd498c71d30937f99b735a680437afec85f03ad8a4cdeb9f2280e',loss=1.865523,grad=3.208261,changes=0),
     'scan_tab':dict(params=27927736,init='e5b3fb1a6478c24d346eaab04bf245324411d9b3cf21cde8359716d82634fe26',loss=22.110374,grad=195.113617,changes=75658)}
if __name__=='__main__':
    torch.set_num_threads(4);bad=0
    for arm in ARMS:
        r=toy(arm,*sys.argv[1:3]);print(arm,r,flush=True);f=REF.get(arm)
        if f:
            near=lambda a,b,e:abs(a-b)<=e*max(1,abs(b))
            ok=r['params']==f['params'] and r['init']==f['init'] and near(r['loss'],f['loss'],1e-3) and near(r['grad'],f['grad'],5e-3) and near(r['changes'],f['changes'],.01);bad+=not ok
            print('   一致' if ok else '   不一致，先查环境和代码，不要开训',flush=True)
    sys.exit(bad)
