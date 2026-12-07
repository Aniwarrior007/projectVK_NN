"""Полное сравнение четырёх методов через существующий pipeline; CPU-training запрещено."""
import argparse
import csv
import gc
import json
from dataclasses import asdict
from pathlib import Path
import shutil
import time
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Subset

from supcon.checkpoint import load_checkpoint, write_json
from supcon.experiment import METHODS, make_config, run_experiment
from supcon.models import Encoder
from supcon.neighbors import collect_features, select_k_on_validation, predict_knn, classification_metrics
from supcon.training import select_device
from scripts.evaluate_neighbors import build_evaluation_loaders


def configuration(method, output, data, device, preset="full"):
    return make_config('full', method=method, dataset='cifar10', backbone='resnet18',
        output_dir=str(output), data_dir=str(data), device=str(device), download=True,
        batch_size=256, pretrain_epochs=10 if preset=='compact' else 30,
        linear_epochs=5 if preset=='compact' else 10, ce_epochs=25 if preset=='compact' else 70,
        train_samples=10000 if preset=='compact' else None,
        seed=42, split_seed=42, temperature=0.1, validation_fraction=0.1,
        num_workers=2, num_threads=2)


def analyze(run, device, candidates=(1,3,5,10,20), sample_size=2000):
    """k выбирается на validation; проекции строятся на одних test-индексах для всех методов."""
    run=Path(run); report=run/'analysis'; report.mkdir(exist_ok=True)
    done=report/'metrics.json'
    if done.exists(): return json.loads(done.read_text())
    started=time.perf_counter()
    payload=load_checkpoint(run/'best.pt'); config=payload['config']
    split=json.loads((run/'split.json').read_text())
    encoder=Encoder(config['backbone'], normalize_features=config.get('normalize_encoder', True))
    encoder.load_state_dict({k.removeprefix('encoder.'):v for k,v in payload['model'].items() if k.startswith('encoder.')})
    encoder.to(device).freeze()
    loaders,_,_=build_evaluation_loaders(config,split,batch_size=256)
    bank,y_bank=collect_features(encoder,loaders['bank'],device)
    val,y_val=collect_features(encoder,loaders['validation'],device)
    # Поиск использует проверенные chunked cosine helpers; сеть извлекает признаки на GPU.
    torch.set_num_threads(min(8, __import__('os').cpu_count() or 2))
    k,validation=select_k_on_validation(bank,y_bank,val,y_val,candidates,10)
    test,y_test=collect_features(encoder,loaders['test'],device)
    predictions=predict_knn(test,bank,y_bank,k)
    knn=classification_metrics(y_test,predictions,10)
    result={'selected_k':k,'validation':validation,'test':knn,'bank_samples':len(bank)}
    write_json(report/'knn.json',result)
    linear=json.loads((run/'metrics.json').read_text())
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(linear['test']['confusion_matrix'],cmap='Blues')
    ax.set(xlabel='Predicted class',ylabel='True class',title=config['method'])
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); fig.colorbar(im,ax=ax)
    fig.tight_layout(); fig.savefig(report/'confusion_matrix.png',dpi=150); plt.close(fig)
    history=json.loads((run/'history.json').read_text())
    stages=list(dict.fromkeys(row['stage'] for row in history))
    fig,axes=plt.subplots(1,len(stages),figsize=(6*len(stages),4),squeeze=False)
    for ax,stage in zip(axes[0],stages):
        rows=[r for r in history if r['stage']==stage]
        ax.plot([r['epoch'] for r in rows],[r['train_loss'] for r in rows])
        ax.set(xlabel='Epoch',ylabel='Training loss',title=f"{config['method']}: {stage}")
    fig.tight_layout(); fig.savefig(report/'training_loss.png',dpi=150); plt.close(fig)
    # Фиксированная стратифицированная подвыборка только для визуализации, не выбора параметров.
    rng=np.random.default_rng(42); labels=y_test.numpy()
    indices=np.sort(np.concatenate([rng.choice(np.flatnonzero(labels==c),min(sample_size//10,int((labels==c).sum())),replace=False) for c in range(10)]))
    features=test[indices].numpy(); colors=labels[indices]
    pca=PCA(n_components=2,random_state=42).fit_transform(features)
    reduced=PCA(n_components=min(50,*features.shape),random_state=42).fit_transform(features)
    tsne=TSNE(n_components=2,perplexity=min(30,(len(indices)-1)/3),max_iter=1000,
              init='pca',learning_rate='auto',random_state=42).fit_transform(reduced)
    np.savez_compressed(report/'projections.npz',test_positions=indices,
        original_test_indices=np.asarray(split['test_indices'])[indices],labels=colors,pca=pca,tsne=tsne)
    for name,points in [('pca',pca),('tsne',tsne)]:
        fig,ax=plt.subplots(figsize=(8,6))
        for c in range(10):
            mask=colors==c; ax.scatter(points[mask,0],points[mask,1],s=7,label=str(c),alpha=.65)
        ax.legend(title='Class',bbox_to_anchor=(1,1)); ax.set_title(f"{config['method']} — {name.upper()}, trained encoder")
        fig.tight_layout(); fig.savefig(report/f'{name}.png',dpi=150); plt.close(fig)
    result['analysis_seconds']=time.perf_counter()-started
    write_json(done,result)
    return result


def summarize(root):
    rows=[]; split_hashes=set(); initial_hashes=set()
    for method in METHODS:
        run=root/method
        if not (run/'analysis/metrics.json').exists(): continue
        linear=json.loads((run/'metrics.json').read_text()); knn=json.loads((run/'analysis/metrics.json').read_text())
        split_hashes.add(linear['split_sha256']); initial_hashes.add(linear['initial_encoder_sha256'])
        rows.append({'method':method,'test_accuracy':linear['test']['accuracy'],
            'macro_f1':linear['test']['macro_f1'],'knn_accuracy':knn['test']['accuracy'],
            'selected_k':knn['selected_k'],'training_seconds':linear['budget']['seconds'],
            'validation_seconds':linear['budget']['validation_seconds'],
            'analysis_seconds':knn['analysis_seconds'],'encoder_views':linear['budget']['encoder_train_views'],
            'optimizer_steps':linear['budget']['optimizer_steps']})
    assert len(split_hashes)<=1 and len(initial_hashes)<=1,'Methods must share split and initial encoder'
    result={'status':'complete' if len(rows)==4 else 'partial','rows':rows,
        'same_split':len(split_hashes)==1,'same_initial_encoder':len(initial_hashes)==1,
        'budget_note':'CE epochs=2*pretrain+linear matches encoder forward views; FLOPs/backward/time differ.',
        'projection_note':'Same 2000 stratified test positions; projections fit separately, axes are not directly comparable.'}
    write_json(root/'comparison.json',result)
    if rows:
        with (root/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        x=np.arange(len(rows)); names=[r['method'] for r in rows]
        axes[0].bar(x-.2,[r['test_accuracy'] for r in rows],.4,label='Linear / CE')
        axes[0].bar(x+.2,[r['knn_accuracy'] for r in rows],.4,label='kNN'); axes[0].legend(); axes[0].set_ylabel('Test accuracy'); axes[0].set_ylim(0,1)
        axes[1].bar(x,[r['training_seconds']/3600 for r in rows]); axes[1].set_ylabel('Training loop hours')
        for ax in axes: ax.set_xticks(x,names,rotation=15)
        fig.tight_layout(); fig.savefig(root/'comparison.png',dpi=150); plt.close(fig)
    return result


def publish_artifacts(root,destination):
    """Копировать только отчёты, без checkpoint и полного датасета."""
    destination.mkdir(parents=True,exist_ok=True)
    for p in root.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.csv','.png','.npz'):
            target=destination/p.relative_to(root); target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,target)
    with zipfile.ZipFile(root/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in destination.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(destination))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset',choices=['full','compact'],default='full')
    parser.add_argument('--device',choices=['auto','cuda','mps'],default='auto')
    parser.add_argument('--output-dir')
    parser.add_argument('--data-dir',default='data')
    parser.add_argument('--publish-dir')
    args=parser.parse_args(); device=select_device(args.device)
    if device.type=='cpu': parser.error('GPU unavailable. Use the Colab instructions; CPU training is disabled.')
    label='compact_cifar10_seed42' if args.preset=='compact' else 'full_cifar10_seed42'
    root=Path(args.output_dir or f'outputs/{label}').resolve(); root.mkdir(parents=True,exist_ok=True)
    for method in METHODS:
        run=root/method; cfg=configuration(method,run,Path(args.data_dir).resolve(),device,args.preset)
        print(f'START {method} device={device}',flush=True)
        checkpoint=run/'last.pt'
        result=run_experiment(cfg,resume=checkpoint if checkpoint.exists() else None)
        split=json.loads((run/'split.json').read_text())
        assert [len(split[k]) for k in ('train_indices','validation_indices','test_indices')]==[10000 if args.preset=='compact' else 45000,5000,10000]
        analyze(run,device); summarize(root)
        gc.collect()
        if device.type=='mps': torch.mps.empty_cache()
        else: torch.cuda.empty_cache()
        print(f'COMPLETE {method}',flush=True)
    summary=summarize(root)
    publish_artifacts(root,Path(args.publish_dir or f'results/{label}'))
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    print('RESULTS ZIP:',root/'results.zip',flush=True)


if __name__=='__main__': main()
