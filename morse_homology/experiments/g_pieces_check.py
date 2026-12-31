"""Inside G: do vertices of the same piece get similar vectors?   python experiments/g_pieces_check.py   (a few seconds)
3,000 random graphs with 4 to 10 vertices. Within one graph: how often is a pair from the same piece closer than a pair from two pieces? Chance is 0.5."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from morse_model.morse_net import K,GraphRank
torch.manual_seed(0)
B=3000; n=torch.randint(4,K+1,(B,)); node=(torch.arange(K)[None]<n[:,None]).float()
p=torch.rand(B,1,1)*.35+.05
a=torch.triu((torch.rand(B,K,K)<p).float(),1); a=(a+a.transpose(1,2))*node[:,None]*node[:,:,None]
r=((a+torch.eye(K))>0).float()
for _ in range(4): r=((r@r)>0).float()
pair=torch.triu(node[:,None]*node[:,:,None],1)>0
same=pair&(r>0); diff=pair&(r==0); far=same&(a==0)
w=torch.load(ROOT / "runs/morse_g_d32_L2_s0.pt")["state"]
with torch.no_grad():
    print("within one graph: how often is a same-piece pair closer than a different-piece pair?")
    for name in ("untrained","trained"):
        torch.manual_seed(1); g=GraphRank(32,2)
        if name=="trained": g.load_state_dict(w)
        x=g.embed(torch.cat([torch.diag_embed(node),a*node[...,None]],-1)); bias=torch.log(node.clamp_min(1e-6))[:,None,None]
        for l in range(3):
            if l: x=g.blocks[l-1](x,bias)
            d=torch.cdist(x,x).flatten(1); out=[]
            for S in (same,far):
                S,Df=S.flatten(1),diff.flatten(1)
                c=((d[:,:,None]<d[:,None,:])&S[:,:,None]&Df[:,None,:]).float().sum((1,2)); t=S.sum(1)*Df.sum(1)
                out.append((c[t>0]/t[t>0]).mean().item())
            print(name,l,"same %.3f, same but not adjacent %.3f"%tuple(out))
