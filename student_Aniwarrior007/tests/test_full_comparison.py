import json
from pathlib import Path
import pytest
from experiments.full_comparison import configuration, summarize, METHODS

def test_protocol():
    for m in METHODS:
        c=configuration(m,Path('run'),Path('data'),'cuda'); c.validate()
        assert (c.batch_size,c.pretrain_epochs,c.linear_epochs,c.resolved_ce_epochs)==(256,30,10,70)
        assert (c.seed,c.split_seed,c.temperature,c.validation_fraction)==(42,42,0.1,0.1)
        assert c.train_samples is c.validation_samples is c.test_samples is None

def fixture_run(root,m,split='same'):
    p=root/m; (p/'analysis').mkdir(parents=True)
    row={'split_sha256':split,'initial_encoder_sha256':'same','test':{'accuracy':0.1,'macro_f1':0.05},'budget':{'seconds':1,'validation_seconds':0.1,'encoder_train_views':3150000,'optimizer_steps':10}}
    (p/'metrics.json').write_text(json.dumps(row))
    (p/'analysis/metrics.json').write_text(json.dumps({'test':{'accuracy':0.2},'selected_k':1,'analysis_seconds':0.3}))

def test_summary(tmp_path):
    for m in METHODS: fixture_run(tmp_path,m)
    r=summarize(tmp_path)
    assert r['status']=='complete' and len(r['rows'])==4 and r['same_split']
    assert (tmp_path/'comparison.png').is_file()
    assert len((tmp_path/'comparison.csv').read_text().splitlines())==5

def test_partial(tmp_path):
    fixture_run(tmp_path,'ce'); assert summarize(tmp_path)['status']=='partial'

def test_mismatch(tmp_path):
    fixture_run(tmp_path,'ce'); fixture_run(tmp_path,'simclr','other')
    with pytest.raises(AssertionError): summarize(tmp_path)


def test_compact_protocol():
    for m in METHODS:
        c=configuration(m,Path('run'),Path('data'),'mps','compact'); c.validate()
        assert (c.train_samples,c.batch_size,c.pretrain_epochs,c.linear_epochs,c.resolved_ce_epochs)==(10000,256,10,5,25)
        assert c.validation_samples is c.test_samples is None
        assert (c.seed,c.split_seed,c.temperature)==(42,42,0.1)
