"""Публикация результатов после полного расчёта; отдельный checkout, без force push."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-pid',type=int,required=True)
    p.add_argument('--preset',choices=['full','compact'],default='full')
    args=p.parse_args()
    personal=Path(__file__).resolve().parents[1]; repo=personal.parent
    label='compact_cifar10_seed42' if args.preset=='compact' else 'full_cifar10_seed42'
    output=personal/'outputs'/label
    destination=personal/'results'/label
    status=personal/'outputs'/('compact_publish_status.json' if args.preset=='compact' else 'full_publish_status.json')
    def state(value,**details):
        temp=status.with_suffix('.tmp')
        temp.write_text(json.dumps({'state':value,**details},ensure_ascii=False,indent=2)+'\n')
        temp.replace(status)
    def git(*words,cwd=repo):
        return subprocess.check_output(['git',*words],cwd=cwd,text=True,stderr=subprocess.STDOUT).strip()
    try:
        while True:
            archive=output/'results.zip'
            if archive.exists():
                try:
                    with zipfile.ZipFile(archive) as z:
                        if z.testzip() is None: break
                except (OSError,zipfile.BadZipFile): pass
            log=personal/'outputs'/('compact_comparison.log' if args.preset=='compact' else 'full_comparison.log')
            state('training',last_log=log.read_text()[-2000:] if log.exists() else '')
            try: os.kill(args.wait_pid,0)
            except ProcessLookupError:
                raise RuntimeError('GPU process stopped before a complete results archive was produced')
            time.sleep(60)
        summary=json.loads((output/'comparison.json').read_text())
        assert summary['status']=='complete' and len(summary['rows'])==4
        assert summary['same_split'] and summary['same_initial_encoder']
        for method in ('ce','simclr','supcon_out','supcon_in'):
            split=json.loads((output/method/'split.json').read_text())
            assert [len(split[k]) for k in ('train_indices','validation_indices','test_indices')]==[10000 if args.preset=='compact' else 45000,5000,10000]
            analysis=json.loads((output/method/'analysis/metrics.json').read_text())
            assert analysis['test']['n_samples']==10000 and analysis['bank_samples']==(10000 if args.preset=='compact' else 45000)
        shutil.copyfile(archive,destination/'results.zip')
        state('publishing',archive=str(archive))
        git('fetch','origin')
        checkout=Path(tempfile.mkdtemp(prefix='full_results_publish_',dir=personal/'outputs'))
        git('worktree','add','--detach',str(checkout),'origin/main')
        relative=Path('student_Aniwarrior007/results')/label
        shutil.copytree(destination,checkout/relative,dirs_exist_ok=True)
        git('add','--',str(relative),cwd=checkout)
        changed=git('diff','--cached','--name-only',cwd=checkout)
        if changed:
            assert all(name.startswith(str(relative)+'/') for name in changed.splitlines())
            git('commit','-m',f'Record {args.preset} CIFAR-10 seed42 GPU comparison',cwd=checkout)
            git('-c','credential.helper=','-c','credential.helper=!gh auth git-credential',
                'push','origin','HEAD:main',cwd=checkout)
        commit=git('rev-parse','HEAD',cwd=checkout)
        git('worktree','remove',str(checkout))
        state('complete',commit=commit,archive=str(archive))
    except Exception as error:
        state('error',error=str(error),archive=str(output/'results.zip'))
        raise


if __name__=='__main__': main()
