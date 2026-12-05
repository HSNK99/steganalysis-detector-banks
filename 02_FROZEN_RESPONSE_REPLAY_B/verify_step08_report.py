#!/usr/bin/env python3
"""Verify Step08 report internal consistency only, not scientific rerun."""
from pathlib import Path
import csv, io, json

def main():
    home=Path(__file__).resolve().parent
    base=home/'audit'
    data=json.loads((base/'STEP08_REPORT.json').read_text(encoding='utf-8'))
    metrics=list(csv.DictReader(io.StringIO((base/'STEP08_METRICS.csv').read_text(encoding='utf-8'))))
    auc=list(csv.DictReader(io.StringIO((base/'STEP08_AUC.csv').read_text(encoding='utf-8'))))
    assert len(metrics)==data['total_aggregate_metrics']==324
    assert len(auc)==data['total_aucs']==30
    assert sum(x['match']=='1' for x in metrics)==data['matched_aggregate_metrics']==324
    assert sum(x['match']=='1' for x in auc)==data['matched_aucs']==30
    assert not data['row_level_mismatches'] and not data['auc_mismatches']
    assert data['publication_permission']=='BLOCKED_PENDING_DERIVED_DATA_RIGHTS_AND_MANUAL_CODE_REVIEW'
    expected_metric_groups={(d,b,m) for d in ('test','bows2') for b in ('reference','w4','enhanced') for m in ('logistic_raw','rule_calibrated','rule_fixed_090')}
    observed={(x['dataset'],x['bank'],x['method']) for x in metrics}
    assert observed == expected_metric_groups
    assert all(sum((x['dataset'],x['bank'],x['method'])==g for x in metrics)==18 for g in expected_metric_groups)
    expected_auc={(d,b,a) for d in ('test','bows2') for b in ('reference','w4','enhanced') for a in ('WOW','S-UNIWARD','HILL','HUGO','MiPOD')}
    assert {(x['dataset'],x['bank'],x['algorithm']) for x in auc}==expected_auc
    print('PASS: STEP08 report internal consistency, 324/324 metrics, 30/30 AUC, zero recorded mismatches.')
    print('NOT A REPLAY: raw responses and frozen decision inputs are not in this code-only package.')

if __name__=='__main__':
    main()
