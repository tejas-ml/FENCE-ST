import inspect
from fence_st_v3 import evaluation
from sklearn.metrics import homogeneity_score


def test_fixed_protocol_and_historical_metric_order():
    assert (evaluation.K,evaluation.N_PCA,evaluation.EVAL_SEED)==(7,20,3156)
    pred=[0,0,1,1,2,2]; true=[0,0,0,1,1,1]
    m=evaluation.global_metrics(pred,true)
    assert m['HS_spider_call']==homogeneity_score(pred,true)
    assert m['homogeneity']==homogeneity_score(true,pred)
    source=inspect.getsource(evaluation.cluster_expression)
    assert 'target_sum=1e4' in source and 'sc.pp.log1p' in source
    assert 'svd_solver="arpack"' in source
    assert 'modelNames="EEI"' in inspect.getsource(evaluation.mclust)
