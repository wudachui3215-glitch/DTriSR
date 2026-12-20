import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--data-root',type=Path,default=Path('data'))
p.add_argument('--output-root',type=Path,default=Path('splits'))
args=p.parse_args();B=args.output_root
for task in ['MDR','MDS']:
 d=args.data_root/(task+'_data')
 tr=np.unique(np.concatenate([np.loadtxt(d/'CV_data/CV_1'/f'{s}_data_pos.csv',delimiter=',',dtype=int)[:,:3] for s in ['train','val']]),axis=0)
 pos=np.unique(tr[:,:2],axis=0); sizes=[len(np.loadtxt(d/f)) for f in ['mi_kmer.txt','drug_maccs.txt']]
 known=set(map(tuple,np.loadtxt(d/'m_r_d_pos_pairs.txt',dtype=int)[:,:2]))|set(map(tuple,pos))
 rng=np.random.default_rng(20261203);pos=pos[rng.permutation(len(pos))]
 neg=np.array([(m,h) for m in range(sizes[0]) for h in range(sizes[1]) if (m,h) not in known]);neg=neg[rng.permutation(len(neg))[:5*len(pos)]]
 assert len(neg)==5*len(pos)
 pf=np.array_split(pos,5);nf=np.array_split(neg,5);tests=[]
 for k in range(5):
  pp=np.concatenate([pf[j] for j in range(5) if j!=k]);nn=np.concatenate([nf[j] for j in range(5) if j!=k]);rr=np.random.default_rng(3100+k);pp=pp[rr.permutation(len(pp))];nn=nn[rr.permutation(len(nn))];nv=int(.2*len(pp))
  def labeled(p,n):return np.concatenate([np.column_stack([p,np.ones(len(p),int)]),np.column_stack([n,np.zeros(len(n),int)])])
  train=labeled(pp[nv:],nn[5*nv:]);val=labeled(pp[:nv],nn[:5*nv]);test=labeled(pf[k],nf[k]);ss=[set(map(tuple,x[:,:2])) for x in [train,val,test]]
  assert not any(ss[i]&ss[j] for i in range(3) for j in range(i));tests.append(ss[2])
  for dest in [B/'pair'/task]:
   dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'split_{k+1}.npz',train=train,val=val,test=test)
 assert len(set.union(*tests))==len(pos)+len(neg) and sum(map(len,tests))==len(set.union(*tests))
