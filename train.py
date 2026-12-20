import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from hmd.view_spectral_residual import ViewSpectralResidual
from hmd.graph import build_graph
from hmd.similarity import build_similarity_graphs
from run_three_views_hm import operators as original_operators, normalized



def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['MDR','MDS'],required=True)
    parser.add_argument('--mode',choices=['pair'],required=True)
    parser.set_defaults(control='full')
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--split-root',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,default=Path('outputs'))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--epochs',type=int,default=500)
    parser.add_argument('--folds',type=int,nargs='+',default=[1,2,3,4,5],choices=range(1,6))
    args=parser.parse_args();task=args.task;mode=args.mode
    control=args.control
    def make_split(pos,sizes,known,seed,mode):
        z=np.load(Path(args.split_root)/mode/task/f'split_{seed}.npz')
        return z['train'],z['val'],z['test']
    root=Path(__file__).resolve().parent;cfg=json.loads((root/'configs/model.json').read_text())
    torch.set_num_threads(2);device=args.device
    batch=args.output_root/(mode+'_'+control+'_'+task);batch.mkdir(parents=True,exist_ok=True)
    data=args.data_root/(task+'_data')
    attrs=[np.loadtxt(data/f).astype(np.float32) for f in ['mi_kmer.txt','drug_maccs.txt','dis_sim.txt']]
    sizes=[len(x) for x in attrs];features=[torch.tensor(x,device=device) for x in attrs]
    triples=np.unique(np.concatenate([np.loadtxt(data/'CV_data/CV_1'/f'{s}_data_pos.csv',delimiter=',',dtype=int)[:,:3] for s in ['train','val']]),axis=0)
    pos=np.unique(triples[:,:2],axis=0);known=set(map(tuple,np.loadtxt(data/'m_r_d_pos_pairs.txt',dtype=int)[:,:2]))
    sims,_=build_similarity_graphs(attrs,cfg)
    variant=('multiscale' if task=='MDR' else 'short')
    operators=original_operators
    trials=[dict(variant=variant,lr=.001,supervised_fraction=.1,training_unknown_ratio=n)
            for n in [5]]
    protocol=dict(task=task,mode=mode,control=control,control_scope='relation removals affect three-view channel only; spectral joint graph unchanged',split_seeds=args.folds,train_seeds=[17],trials=trials,
        selection='fixed model and hyperparameters; validation checkpoint only; all ratio conditions scored separately',
        epochs=args.epochs,patience=50,dim=48,negative_ratio=5,
        limitations='five-fold pair partition of existing development pool; not external independent data')
    (batch/'protocol.json').write_text(json.dumps(protocol,indent=2));records=[]
    for split_seed in protocol['split_seeds']:
        train,val,test=make_split(pos,sizes,known,split_seed,mode)
        np.savez_compressed(batch/f'split_{split_seed}.npz',train=train,val=val,test=test)
        trainpos=train[train[:,2]==1,:2];negative=train[train[:,2]==0,:2]
        keys=set(map(tuple,trainpos));context=triples[np.array([tuple(x[:2]) in keys for x in triples])]
        trainkeys=context[:,0]*sizes[1]+context[:,1]
        ops,links=operators(sims,context,device);operator=build_graph(sims,context,device)[1]
        for seed in protocol['train_seeds']:
            candidates=[]
            for trial_index,trial in enumerate(trials):
                variant=trial['variant'];dim=48
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
                model=ViewSpectralResidual(attrs,variant,dim).to(device)
                optimizer=torch.optim.AdamW(model.parameters(),lr=trial['lr'],weight_decay=.0001)
                out=batch/f's{split_seed}_r{seed}_t{trial_index}_{variant}';out.mkdir(exist_ok=True)
                if (out/'metrics.json').exists(): continue
                def predict(values):
                    model.eval()
                    with torch.no_grad():
                        enc=model.encode(features,ops,operator)
                        return model.score(enc,torch.tensor(values[:,:2],device=device),sizes,links).sigmoid().cpu().numpy()
                best=-1;stale=0;history=[]
                for epoch in range(1,args.epochs+1):
                    p=trainpos[rng.permutation(len(trainpos))[:max(1,int(len(trainpos)*trial['supervised_fraction']))]]
                    ec=context[~np.isin(trainkeys,p[:,0]*sizes[1]+p[:,1])]
                    eo,el=operators(sims,ec,device);eoperator=build_graph(sims,ec,device)[1]
                    n=negative[rng.choice(len(negative),len(p)*trial['training_unknown_ratio'],replace=False)]
                    pairs=torch.tensor(np.concatenate([p,n]),device=device)
                    labels=torch.cat([torch.ones(len(p),device=device),torch.zeros(len(n),device=device)])
                    model.train();optimizer.zero_grad(set_to_none=True)
                    logits=model.score(model.encode(features,eo,eoperator),pairs,sizes,el)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
                    ap=float(average_precision_score(val[:,2],predict(val)));history.append(dict(epoch=epoch,loss=float(loss),validation_ap=ap))
                    if ap>best:
                        best=ap;stale=0;torch.save(dict(model=model.state_dict(),epoch=epoch),out/'best.pt')
                    else:stale+=1
                    if stale>=50:break
                checkpoint=torch.load(out/'best.pt',weights_only=True);model.load_state_dict(checkpoint['model'])
                score=predict(test)
                from sklearn.metrics import f1_score,precision_recall_curve
                vp,vr,vt=precision_recall_curve(val[:,2],predict(val))
                vf=2*vp[:-1]*vr[:-1]/np.maximum(vp[:-1]+vr[:-1],1e-12)
                threshold=float(vt[int(np.argmax(vf))])
                from sklearn.metrics import precision_recall_curve,auc
                precision,recall,_=precision_recall_curve(test[:,2],score)
                row=dict(task=task,mode=mode,split_seed=split_seed,train_seed=seed,trial=trial,
                    threshold=threshold,f1=float(f1_score(test[:,2],score>=threshold)),validation_ap=best,ap=float(average_precision_score(test[:,2],score)),
                    aupr=float(auc(recall,precision)),auroc=float(roc_auc_score(test[:,2],score)),
                    best_epoch=checkpoint['epoch'],epochs=len(history),
                    n_train_positive=len(trainpos),n_val_positive=int(val[:,2].sum()),n_test_positive=int(test[:,2].sum()))
                (out/'history.json').write_text(json.dumps(history))
                (out/'metrics.json').write_text(json.dumps(row,indent=2))
                np.savez_compressed(out/'predictions.npz',pairs=test[:,:2],label=test[:,2],score=score)
                np.savez_compressed(out/'validation_predictions.npz',pairs=val[:,:2],label=val[:,2],score=predict(val))
                records.append(row);(batch/'runs.json').write_text(json.dumps(records,indent=2))
                print(json.dumps(row),flush=True)
                del model,optimizer;torch.cuda.empty_cache()
    print('BATCH='+str(batch),flush=True)


if __name__=='__main__':main()
