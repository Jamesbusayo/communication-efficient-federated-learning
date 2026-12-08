import numpy as np
import pytest
from fedcompress.codec import encode,decode,compress_update
from fedcompress.data import partition_indices
from fedcompress.runner import weighted_delta,run
from fedcompress.config import Config
from fedcompress.analysis import analyze,interval

@pytest.mark.parametrize('method,tol',[('none',0),('fp16',.002),('int8',.02)])
def test_dense_codecs(method,tol):
    x=np.linspace(-2,2,101,dtype=np.float32); packet=encode(x,method)
    assert np.max(np.abs(decode(packet,101)-x))<=tol
    assert len(packet)=={'none':413,'fp16':211,'int8':114}[method]

def test_sparse_indices_and_budget():
    x=np.arange(1,101,dtype=np.float32)
    p=encode(x,'topk',.1); y=decode(p,100)
    assert len(p)==93 and np.count_nonzero(y)==10
    assert np.array_equal(y[-10:],x[-10:]) and not y[:-10].any()
    for budget in (13,21,100,409,1000):
        assert len(encode(x,'adaptive',max_bytes=budget))<=budget

def test_bad_packet():
    with pytest.raises(ValueError): decode(b'bad')
    with pytest.raises(ValueError): decode(encode(np.ones(5)),6)
    with pytest.raises(ValueError): decode(encode(np.ones(5))[:-1])

def test_residual():
    x=np.arange(10,dtype=np.float32); residual=np.ones_like(x)
    p,r=compress_update(x,residual,'topk',.2,error_feedback=True)
    np.testing.assert_allclose(decode(p)+r,x+residual)

@pytest.mark.parametrize('mode',['iid','dirichlet'])
def test_partition(mode):
    idx=np.arange(200); labels=idx%10
    p=partition_indices(idx,labels,5,mode,.5,42,5)
    assert sorted(sum(p,[]))==idx.tolist() and min(map(len,p))>=5
    assert p==partition_indices(idx,labels,5,mode,.5,42,5)

def test_fedavg():
    np.testing.assert_allclose(weighted_delta([np.array([1,2]),np.array([5,6])],[1,3]),[4,5])

def test_interval():
    assert interval([1,2,3])['mean']==2
    assert np.isnan(interval([1])['ci_low'])
    assert interval([np.nan])['n']==0

def test_run_and_analysis(tmp_path):
    cfg=Config(dataset='synthetic',clients=2,rounds=1,train_limit=100,test_limit=40,method='int8')
    path=run(cfg,tmp_path/'runs')
    assert (path/'summary.json').exists()
    import json
    s=json.loads((path/'summary.json').read_text())
    assert s['total_bytes']==s['upload_bytes']+s['download_bytes']
    assert s['upload_bytes']<s['download_bytes']
    analyze(tmp_path/'runs',tmp_path/'analysis')
    assert (tmp_path/'analysis'/'descriptive.csv').exists()
