"""CoDEx（Kuriyal 等，CVPR 2025 EarthVision 研讨会）接入 MuDS（mu）和 DEN（den）八期统一口径。只管网络、损失、推理；数据、采样、优化器、选轮、测试一律用你机器上 BT-SCD 那套。
官方代码自己从 GitHub 取：Abhishek19009/CoDEx 提交 6d4aa3b5a8685a893030572ba02f058d4658848f，解压后把仓库根目录传进来。本文件不含官方代码，只在内存里改两处（见下面 A、B 两行），不改动磁盘文件。
第一步 stage=1：MultiUTAE 主干，训练地区各一个输出头（MuDS 40 个，DEN 55 个），外加地区相似度矩阵。训练时每个样本要用自己的训练地区编号 idx（MuDS 0—39，DEN 0—54）；验证测试时忽略 idx。
第二步 stage=2：冻结第一步，训练选择器，按样本给各地区的头加权。这才是论文的完整方法，最终成绩报第二步。
自检：python codex_1224.py <官方仓库根目录> mu      或 den（CPU，各约半分钟；全部一致才算通过）
"""
import sys,types,hashlib,torch
from pathlib import Path
from torch.nn import functional as F
SHA={'blocks':'2b2ae29b8fc006451adb87278be09f601b0cddfe8a7d46ca524f19b7138406ca','positional_encoding':'223a8e11e2191370bfa9aeff692dcdc52ff51d98de3dd22b03c75fa1e85f95f1','ltae':'bdbd679c706760b5c56343bf71b2f1bd5924beb0cd0388a75928e824149e68ca','multiltae':'c23f1db2162446e1f6d28238d6eefc1404f36138c38073e661778e0b2cb700e4','multiutae_multihead_affinity':'43c5ea0bc78f8ecce2d049a13efc6e16e3efdd2bed7fc3d1deffce1b8e0c8d43','head_selector':'0d6d94c4096bf73091911606eaffb81eed7ea856aeea392b4e32991bf0fc14eb'}
A0="        state_dict = torch.load(checkpoint_path)\n";A1='        print("Pretrained MultiHead MultiUTAE loaded successfully...")\n'
A="        if checkpoint_path is not None:\n            self.pretrained.load_state_dict(torch.load(checkpoint_path, map_location='cpu', weights_only=True)['model'], strict=True)\n"
B0="p_cls.view(p_cls.shape[1], p_cls.shape[0], 1, 1, 1, 1)"   # 官方用 view 把（样本,头）当成（头,样本），批量大于 1 时会串样本；改成先转置
B="p_cls.t().reshape(p_cls.shape[1], p_cls.shape[0], 1, 1, 1, 1)"
# 波段、类别数、训练地区数、类别权重；忽略值＝类别数
DATA={'mu':(3,2,40,(.25,.75)),'den':(4,6,55,(.874874,.726369,.3479,2.786109,.440553,.824195))}
def load(root):
    if 'codex_net' in sys.modules:return sys.modules['codex_net']
    root=Path(root)/'models/networks';pk=types.ModuleType('codex_net');pk.__path__=[];sys.modules['codex_net']=pk
    try:
        for n in SHA:
            raw=(root/(n+'.py')).read_bytes().replace(b'\r\n',b'\n');got=hashlib.sha256(raw).hexdigest()
            assert got==SHA[n],f'{n}.py 与指定提交不一致：{got}'
            s=raw.decode('utf8')
            if n=='head_selector':
                assert s.count(A0)==1 and s.count(A1)==1 and s.count(B0)==1
                i=s.index(A0);j=s.index(A1)+len(A1);s=(s[:i]+A+s[j:]).replace(B0,B)
            m=types.ModuleType('codex_net.'+n);m.__package__='codex_net';sys.modules[m.__name__]=m;exec(compile(s,n+'.py','exec'),m.__dict__);setattr(pk,n,m)
    except Exception:
        for k in [k for k in sys.modules if k.split('.')[0]=='codex_net']:del sys.modules[k]
        raise
    return pk
def build(root,data,stage,first=None):
    """stage=2 时 first 是第一步按同区验证 mIoU 选出的权重文件，格式 dict(model=state_dict)。first=None 只供自检。"""
    pk=load(root);c,k,nd,_=DATA[data];kw=dict(input_dim=c,num_domains=nd,num_classes=k,in_features=64,seq_length=8,return_all_heads=stage==2,str_conv_k=4,str_conv_s=2,str_conv_p=1,agg_mode='att_group',encoder_norm='group',n_head=16,d_k=4,pad_value=0,padding_mode='reflect',T=1000,offset=10,buffer_size=20)
    if stage==1:return pk.multiutae_multihead_affinity.MultiUTAE(**kw)
    return pk.head_selector.HeadSelector(n_clusters=None,feat_type='encoder+decoder',kernel_size=1,num_convs=3,out_first=16,checkpoint_path=first,**kw)
def forward(net,stage,x,pos):
    """验证、测试用。x（批,8,波段,128,128），pos（批,8），返回（批,8,类别数,128,128）的类别分数；net 要先 eval()。逐期 argmax 得到八期类别。"""
    b={'data':x,'positions':pos}
    return net(b)['logits'] if stage==2 else net(dict(b,idx=[0]*len(x),split=['val']))['out_logits_s']
def loss(net,data,stage,x,y,pos,idx,w):
    """训练用。y（批,8,128,128）取值 0 到类别数，等于类别数的忽略（MuDS 是 2，DEN 是 6）；idx 是每个样本的训练地区编号；w 是类别权重，用你机器上该数据集原来那份（应与 DATA 里的一致）。返回可反传的总损失和各分项。"""
    y=y.long();idx=[int(i) for i in idx];_,k,nd,_w=DATA[data];assert len(w)==k and 0<=min(idx) and max(idx)<nd
    def ce(a):return F.cross_entropy(a.flatten(0,1),y.flatten(0,1),weight=w,ignore_index=k,reduction='sum')/(w[y.clamp(0,k-1)]*(y!=k)).sum().clamp_min(.01)
    q=net({'data':x,'positions':pos,'idx':idx,'split':['train']})
    if stage==1:
        a,b=ce(q['out_logits_s']),ce(q['out_logits_c']);return a+b,dict(own=a.detach(),mix=b.detach())
    good=(y!=k)[None];acc=((q['logits_heads'].argmax(3)==y[None])&good).flatten(2).sum(2)/good.flatten(2).sum(2).clamp_min(1)
    a=(q['hs_logits']-acc.t()).abs().mean();b=ce(q['logits']);return a+b,dict(fit=a.detach(),seg=b.detach())
def digest(net):
    h=hashlib.sha256()
    for t in net.state_dict().values():h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def toy(root,data,stage):
    """与数据无关的固定小例子：先核初始参数，再核一次损失和梯度。"""
    import random,numpy as np
    random.seed(43);np.random.seed(43);torch.manual_seed(43);c,k,_,w=DATA[data];net=build(root,data,stage).train();s=digest(net);n=sum(p.numel() for p in net.parameters())
    g=torch.Generator().manual_seed(7);x=torch.randn(2,8,c,128,128,generator=g);y=torch.randint(0,k+1,(2,8,128,128),generator=g);pos=(torch.arange(8)*30)[None].repeat(2,1);torch.manual_seed(43)
    l,info=loss(net,data,stage,x,y,pos,[3,17],torch.tensor(w));l.backward();gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5))
    net.eval()
    with torch.no_grad():z=forward(net,stage,x,pos)
    assert tuple(z.shape)==(2,8,k,128,128) and bool(torch.isfinite(z).all())
    return dict(params=n,init=s,loss=float(l),grad=gn)
REF={'mu': {1: {'params': 366193, 'init': 'b264c682e363e8d3071922598aafc40ecd83843b3f0869724e59bc311ba8a9a9', 'loss': 1.447249174118042, 'grad': 1.5798414945602417}, 2: {'params': 442057, 'init': '3635520b33fbe6a5c04076f51185b20bedeebbebdcedf55220ad19c52d0cd692', 'loss': 1.1692187786102295, 'grad': 0.727958083152771}}, 'den': {1: {'params': 438956, 'init': '9c0e2689e3b2b3d7ebc20efd523cfbbaad8bd3e6815006c600e4f6584ccddc85', 'loss': 3.55391263961792, 'grad': 1.499313473701477}, 2: {'params': 516899, 'init': '3ad26db16aad6c617a209697c6858f76e2252f5dd92094a6ca204d646e4aa310', 'loss': 2.0094339847564697, 'grad': 0.6220285892486572}}}
if __name__=='__main__':
    torch.set_num_threads(2);bad=0;data=sys.argv[2]
    for k in (1,2):
        r=toy(sys.argv[1],data,k);print(data,'第',k,'步',r)
        if REF[data][k]:
            ok=r['params']==REF[data][k]['params'] and r['init']==REF[data][k]['init'] and all(abs(r[a]-REF[data][k][a])<=1e-3*max(1,abs(REF[data][k][a])) for a in('loss','grad'));bad+=not ok;print('   一致' if ok else '   不一致，先查环境和代码，不要开训')
    sys.exit(bad)
