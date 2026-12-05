#!/usr/bin/env python3
"""Read-only independent verifier for four archived JEI BOSSBase primary contrasts.

This is NOT a training, selection, calibration, or inference script. It uses the
historically locked, stored test predictions and compares with the archived
post-lock statistical outputs. It never overwrites experimental files.

Expected paper data: 1500 identity clusters, five stego derivatives per identity,
six bank/method pairs, 2000 cluster-bootstrap draws, seed 42. There is no
fallback to fabricated/test data. If original input hashes differ, verification
stops. Source paths and sensitive identifiers are not included in reports.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

PRED_SHA = 'a43b66524f52a8d9cb1ad0db22842debf4c6c31249a9ac6b508aa567ae7b941c'
LOCK_SHA = '656bf351154e0f1d7fb29d78b29879d2e12116ae43846474c5d9e89e4e59eab0'
BANKS = ('reference','w4','enhanced')
METHODS = ('logistic_raw','rule_calibrated')
CONTRASTS = ('C1: w4-reference @logistic','C2: enhanced-w4 @logistic',
             'C3: logistic-rule @w4','C4: interaction reference->w4')
FIELDS = ('estimate_pp','ci_lo_pp','ci_hi_pp','p_boot_plus1','p_holm')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def read_grouped(pred):
    groups={(b,m):{} for b in BANKS for m in METHODS}
    algorithms={(b,m):{} for b in BANKS for m in METHODS}
    total=0; relevant=0
    with Path(pred).open('r',encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        needed={'cover_id','binary_label','bank','method','true_rank'}
        if not needed.issubset(r.fieldnames or []):
            raise ValueError('Missing columns: '+str(sorted(needed-set(r.fieldnames or []))))
        has_class='true_class' in (r.fieldnames or [])
        for row in r:
            total+=1
            if str(row['binary_label']).strip() not in ('1','1.0'):
                continue
            key=(row['bank'].strip(),row['method'].strip())
            if key not in groups:
                continue
            relevant+=1
            ident=str(row['cover_id']).strip()
            if not ident.isdecimal():
                raise ValueError('Non-numeric identity in frozen predictions')
            rank=int(float(row['true_rank']))
            if not 1<=rank<=5:
                raise ValueError('Out-of-range true_rank for stego entry')
            groups[key].setdefault(ident,[]).append(float(rank==1))
            if has_class:
                algorithms[key].setdefault(ident,[]).append(row['true_class'])
    identifiers=set(groups[('reference','logistic_raw')])
    if len(identifiers)!=1500:raise ValueError(f'Expected 1500 identities, got {len(identifiers)}')
    for key,d in groups.items():
        if set(d)!=identifiers:
            raise ValueError(f'Identity-set mismatch for {key}')
        if any(len(x)!=5 for x in d.values()):
            raise ValueError(f'Not exactly five stego derivatives per identity for {key}')
        if has_class:
            if any(len(set(v))!=5 for v in algorithms[key].values()):
                raise ValueError(f'Not five distinct true_class labels per identity for {key}')
    ids=sorted(identifiers,key=int)
    v={key:np.array([sum(d[i])/5. for i in ids],dtype=np.float64)
       for key,d in groups.items()}
    return v,{'prediction_file_total_rows':total,'used_stego_prediction_rows':relevant,
              'identity_clusters':len(ids),'derivatives_per_identity':5,
              'bank_method_combinations':6}

def compute(v, b=2000, seed=42):
    w=lambda bank,method:v[(bank,method)]
    contrasts={
      CONTRASTS[0]:w('w4','logistic_raw')-w('reference','logistic_raw'),
      CONTRASTS[1]:w('enhanced','logistic_raw')-w('w4','logistic_raw'),
      CONTRASTS[2]:w('w4','logistic_raw')-w('w4','rule_calibrated'),
      CONTRASTS[3]:(w('w4','logistic_raw')-w('w4','rule_calibrated'))-
                   (w('reference','logistic_raw')-w('reference','rule_calibrated'))}
    rng=np.random.RandomState(seed)
    sample=rng.randint(0,len(next(iter(contrasts.values()))),size=(b,len(next(iter(contrasts.values())))))
    out=[]
    for name,d in contrasts.items():
        observed=float(d.mean())
        samples=d[sample].mean(axis=1)
        lo,hi=np.quantile(samples,[0.025,0.975])
        n_extreme=int(np.sum(np.abs(samples-observed)>=abs(observed)))
        p=(n_extreme+1)/(b+1)
        out.append({'contrast':name,'estimate_pp':100*observed,'ci_lo_pp':100*float(lo),
          'ci_hi_pp':100*float(hi),'bootstrap_resamples':b,'bootstrap_seed':seed,
          'extreme_centered_replicates':n_extreme,'p_boot_plus1':p})
    order=sorted(range(len(out)),key=lambda i:out[i]['p_boot_plus1'])
    running=0.;m=len(order)
    for rank,i in enumerate(order):
        running=max(running,min(1.,(m-rank)*out[i]['p_boot_plus1']))
        out[i]['p_holm']=running
        out[i]['reject_0.05']=running<.05
    return out

def compare(actual, expected_path, tolerance=1e-9):
    with Path(expected_path).open('r',encoding='utf-8-sig',newline='') as f:
        exp={r['contrast']:r for r in csv.DictReader(f)}
    if set(exp)!=set(CONTRASTS):raise ValueError('Expected contrast set differs')
    fails=[]
    for item in actual:
        row=exp[item['contrast']]
        for fld in FIELDS:
            diff=abs(float(item[fld])-float(row[fld]))
            if diff>tolerance:
                fails.append({'contrast':item['contrast'],'field':fld,'abs_error':diff})
        for fld in ('bootstrap_seed','bootstrap_resamples','extreme_centered_replicates'):
            if int(item[fld])!=int(row[fld]):
                fails.append({'contrast':item['contrast'],'field':fld,'error':'integer mismatch'})
        if str(item['reject_0.05']).lower()!=str(row['reject_0.05']).lower():
            fails.append({'contrast':item['contrast'],'field':'reject_0.05','error':'boolean mismatch'})
    return fails

def run(args):
    output=Path(args.out)
    if output.exists():raise FileExistsError('Refuse to overwrite existing audit report: '+str(output))
    pin_pred=sha(args.predictions)
    pin_lock=sha(args.lock)
    if pin_pred!=PRED_SHA:raise ValueError('Predictions SHA256 mismatch — STOP, do not substitute a different execution lineage.')
    if pin_lock!=LOCK_SHA:raise ValueError('Protocol lock SHA256 mismatch — STOP.')
    v,quality=read_grouped(args.predictions)
    result=compute(v)
    fails=compare(result,args.expected)
    report={
      'status':'STAGE12_INDEPENDENT_BOOTSTRAP_HOLM_MATCHED' if not fails else 'STAGE12_INDEPENDENT_BOOTSTRAP_HOLM_MISMATCH',
      'scope':'Frozen BOSSBase 0.4-bpp predictions, four archived post-lock contrasts; not retraining or inference',
      'predictions_sha256':pin_pred,'lock_sha256':pin_lock,'expected_csv_sha256':sha(args.expected),
      'checks':quality,'bootstrap_resamples':2000,'seed':42,'p_value_status':'post-lock analytical completion',
      'contrasts':result,'differences':fails,'no_training':True,'no_fitting':True,'no_calibration':True,
      'no_network_inference':True,'original_files_modified':False}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--lock',type=Path,required=True)
    ap.add_argument('--expected',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    try:report=run(args)
    except Exception as e:
        print('STATUS: STOP_NOT_VERIFIED; REASON:',type(e).__name__,str(e),file=sys.stderr)
        return 2
    print('STATUS:',report['status'])
    print('CHECKS:',report['checks'])
    print('DIFFERENCES:',len(report['differences']))
    print('REPORT:',args.out)
    return 0 if not report['differences'] else 1

if __name__=='__main__':sys.exit(main())
