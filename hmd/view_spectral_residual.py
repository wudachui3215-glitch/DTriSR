"""HM score residuals: fixed three-view backbone and matched spectral controls."""
import torch
from torch import nn
from run_three_views_hm import ThreeViews


def filter_bank(signal, operator, mode):
    powers={0:signal}
    x=signal
    for k in range(1,9 if mode=='multiscale' else 3):
        x=(x+torch.sparse.mm(operator,x))/2
        powers[k]=x
    if mode=='short':
        return [signal,powers[1],powers[2],signal-powers[1]]
    if mode=='multiscale':
        return [signal,powers[2],powers[8],powers[2]-powers[8]]
    raise ValueError(mode)


class ViewSpectralResidual(nn.Module):
    def __init__(self,attrs,variant,dim=48):
        super().__init__()
        if variant not in {'short','multiscale'}:
            raise ValueError(variant)
        self.variant=variant
        self.backbone=ThreeViews(attrs,'bridge',dim)
        self.residual_scale=.1
        self.remove_residual=False
        if variant=='base':
            return
        # All variants share identical backbone initialization and initial dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.project=nn.ModuleList([nn.Sequential(nn.Linear(a.shape[1],dim),nn.LayerNorm(dim),nn.GELU()) for a in attrs])
            self.mix=nn.Sequential(nn.Linear(4*dim,dim),nn.LayerNorm(dim),nn.GELU())
            self.correction=nn.Sequential(nn.Linear(4*dim,dim),nn.GELU(),nn.Linear(dim,1))
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)
    def encode(self,features,ops,operator):
        base=self.backbone.encode(features,ops)
        spectral=None
        if self.variant!='base':
            signal=torch.cat([p(x) for p,x in zip(self.project,features)])
            spectral=self.mix(torch.cat(filter_bank(signal,operator,self.variant),-1))
        return base,spectral
    def score(self,encoded,pairs,sizes,links):
        base,spectral=encoded
        logits=self.backbone.score(base,pairs,sizes,links)
        if self.variant=='base' or self.remove_residual:
            return logits
        m,h=pairs.unbind(1);m=spectral[m];h=spectral[sizes[0]+h]
        correction=self.correction(torch.cat([m,h,m*h,(m-h).abs()],-1)).squeeze(-1)
        return logits+self.residual_scale*correction
