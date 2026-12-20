"""MTDKF pair prediction: frozen three-step comparison, inner early stopping."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score
from hmd.similarity import build_similarity_graphs


def normalized(a):
    a=a+torch.eye(len(a),device=a.device)
    deg=a.sum(1).clamp_min(1e-9).rsqrt()
    return a*deg[:,None]*deg[None,:]


def operators(sims, triples, device):
    sizes=[len(x) for x in sims]
    matrices=[]
    links=[]
    for left,right in [(0,1),(0,2),(1,2)]:
        a=torch.zeros((sizes[left]+sizes[right],)*2,device=device)
        n=sizes[left]
        a[:n,:n]=torch.tensor(sims[left],device=device)
        a[n:,n:]=torch.tensor(sims[right],device=device)
        pairs=np.unique(triples[:,[left,right]],axis=0)
        i=torch.tensor(pairs[:,0],device=device);j=torch.tensor(pairs[:,1],device=device)
        a[i,n+j]=1.;a[n+j,i]=1.
        matrices.append(normalized(a))
        edge=torch.zeros(sizes[left],sizes[right],device=device);edge[i,j]=1
        links.append(edge)
    return matrices,links


class ViewEncoder(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.maps=nn.ModuleList([nn.Linear(dim,dim) for _ in range(2)])
        self.norms=nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
    def forward(self,x,a):
        for mapping,norm in zip(self.maps,self.norms):
            x=norm(x+torch.nn.functional.dropout(torch.nn.functional.gelu(mapping(a@x)),.2,self.training))
        return x


class ThreeViews(nn.Module):
    def __init__(self,attrs,variant,dim=48):
        super().__init__();self.variant=variant;self.dim=dim
        self.project=nn.ModuleList([nn.Sequential(nn.Linear(x.shape[1],dim),nn.LayerNorm(dim),nn.GELU()) for x in attrs])
        self.views=nn.ModuleList([ViewEncoder(dim) for _ in range(3)])
        if variant=='hm':
            self.project[2].requires_grad_(False)
            for view in self.views[1:]:view.requires_grad_(False)
        width=4*dim if variant=='hm' else 8*dim
        if variant=='bridge':width+=dim
        self.decoder=nn.Sequential(nn.Linear(width,2*dim),nn.GELU(),nn.Dropout(.2),nn.Linear(2*dim,dim),nn.GELU(),nn.Linear(dim,1))
    def encode(self,features,ops):
        initial=[p(x) for p,x in zip(self.project,features)]
        pairs=[(0,1)] if self.variant=='hm' else [(0,1),(0,2),(1,2)]
        return [self.views[k](torch.cat([initial[i],initial[j]]),ops[k]) for k,(i,j) in enumerate(pairs)]
    def score(self,encoded,pairs,sizes,links):
        m,h=pairs.unbind(1);nm,nh,nd=sizes
        m0,h0=encoded[0][m],encoded[0][nm+h]
        pieces=[m0,h0,m0*h0,(m0-h0).abs()]
        if self.variant!='hm':
            ma,ha=encoded[1][m],encoded[2][h]
            pieces += [ma,ha,ma*ha,(ma-ha).abs()]
        if self.variant=='bridge':
            # Shared disease identities align the HD and MD evidence; degree correction reduces hubs.
            md,hd=links[1],links[2]
            weights=md[m]*hd[h]/(md.sum(0)+hd.sum(0)).clamp_min(1).sqrt()
            weights=weights/weights.sum(1,keepdim=True).clamp_min(1)
            disease=(encoded[1][nm:]+encoded[2][nh:])/2
            pieces.append(weights@disease)
        return self.decoder(torch.cat(pieces,dim=-1)).squeeze(-1)

