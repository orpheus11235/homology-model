"""How close is the readout of 1/(size of my piece), vertex by vertex, and does its sum give H_0?   (after layer 3)

    python plain_shares_example.py CKPT TAG"""
import json
import sys

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_inspect import D, H, L, MarkedPlain, facts, load, run, surfaces

torch.set_num_threads(2)
A, y, _ = surfaces(1000)
o = torch.randperm(len(A), generator=torch.Generator().manual_seed(1))
A, y = A[o], y[o]
same, edge, there = facts(A)
a = A.float()
deg, tri = a.sum(-1), torch.einsum("bij,bjk,bik->bi", a, a, a) / 2
mine = (same & there[:, None]).float()
one = 1 / mine.sum(-1).clamp_min(1) * there
closed = one * ~(same & edge[:, None] & there[:, None]).any(-1)
curve = (1 - deg / 2 + tri / 3) * there
h1 = one + closed - one * torch.einsum("bij,bj->bi", mine, curve)
goals = {"H_0 share": one, "H_1 share": h1, "H_2 share": closed, "curvature": curve}
for k, g in (("H_0 share", y[:, 0]), ("H_1 share", y[:, 1]), ("H_2 share", y[:, 2]), ("curvature", y[:, 0] - y[:, 1] + y[:, 2])):
    assert ((goals[k].sum(-1) - g).abs() < 1e-2).all(), k          # the shares really add up to the labels
fit = torch.arange(len(A)) < 1400


def score(X):
    X = (X - X[there].mean(0)) / X[there].std(0).clamp_min(1e-6)
    p, t = there & fit[:, None], there & ~fit[:, None]
    P = torch.cat([X[p], torch.ones(int(p.sum()), 1)], 1)
    G = torch.stack(list(goals.values()), -1)
    w = torch.linalg.solve(P.T @ P + 10 * torch.eye(P.shape[1]), P.T @ G[p])
    r = 1 - ((X[t] @ w[:-1] + w[-1] - G[t]) ** 2).mean(0) / G[t].var(0)
    return {k: round(v, 3) for k, v in zip(goals, r.tolist())}



from plain_inspect import MarkedPlain
net=load(path); st=[]
run(net,A,watch=lambda l,x,node,start: st.append(x.clone()) if l==3 else None)
X=torch.cat(st); X=(X-X[there].mean(0))/X[there].std(0).clamp_min(1e-6)
p,t=there&fit[:,None],there&~fit[:,None]
P=torch.cat([X[p],torch.ones(int(p.sum()),1)],1)
w=torch.linalg.solve(P.T@P+10*torch.eye(P.shape[1]),P.T@one[p]); pr=(X@w[:-1]+w[-1])
print(tag,"typical error",(pr[t]-one[t]).abs().median().item(),"rms",(pr[t]-one[t]).pow(2).mean().sqrt().item(),"spread",one[t].std().item())
size=mine.sum(-1)
for lo,hi in ((5,7),(8,10),(11,14),(15,20),(21,40)):
    m=t&(size>=lo)&(size<=hi)
    if m.sum()>50: print("size",lo,hi,int(m.sum()),"true %.3f read %.3f sd %.3f"%(one[m].mean(),pr[m].mean(),pr[m].std()))
tot=(pr*there).sum(1)[~fit]; h=y[~fit,0]
print("sum vs H_0:",[(int(k),round(tot[h==k].mean().item(),2),round(tot[h==k].std().item(),2)) for k in h.unique()],"rounded right",(tot.round()==h).float().mean().item())
i=(~fit).nonzero()[:400,0]
for j in i.tolist():
    if y[j,0]==2:
        print("example: sizes",sorted(set(size[j][there[j]].int().tolist())),"true",sorted({round(v,3) for v in one[j][there[j]].tolist()}),"read",[round(v,3) for v in pr[j][there[j]].tolist()]); break
