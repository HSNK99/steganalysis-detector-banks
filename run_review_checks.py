#!/usr/bin/env python3
"""Reviewer-first checks. Code/evidence integrity only, NOT image/research replay."""
from pathlib import Path
import subprocess, sys, hashlib, csv, json, ast
ROOT=Path(__file__).resolve().parent

def run(cmd):
    print('> '+' '.join(cmd),flush=True)
    return subprocess.run(cmd,cwd=ROOT,check=False).returncode

def verify_integrity():
    path=ROOT/'verification/SHA256SUMS.csv'
    with path.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    assert rows,'Empty checksums file'
    for row in rows:
        p=ROOT/row['file']
        assert p.is_file(),f'Missing {row["file"]}'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],f'SHA256 mismatch: {row["file"]}'
    print('PASS: SHA256',len(rows),'package members',flush=True)

def verify_archival_evidence():
    ev=ROOT/'03_VERIFICATION_EVIDENCE_B'
    step8=json.loads((ev/'01_Frozen_Replay_Results/STEP08_REPORT.json').read_text(encoding='utf-8'))
    scope=json.loads((ev/'01_Frozen_Replay_Results/VALIDATION_SCOPE.json').read_text(encoding='utf-8'))
    assert scope['summary_metric_checks_passed']==324
    assert scope['detector_auc_checks_passed']==30
    assert scope['row_level_mismatch_count']==0
    assert scope['image_derived_response_matrices_in_this_package'] is False
    assert step8['status']=='STEP08_ISOLATED_FROZEN_REPLAY_PASS_NOT_FULL_END_TO_END'
    stage14=json.loads((ev/'03_Statistical_Verification/STAGE14_M06_CLOSEOUT.json').read_text(encoding='utf-8'))
    stats=json.loads((ev/'03_Statistical_Verification/USER_STAGE12_LOCAL_RESULT.json').read_text(encoding='utf-8'))
    assert stage14['M06']=='CLOSED_WITH_SCOPE_AND_SOURCE_LIMITATION'
    assert stage14['matched_contrasts']==4
    assert stats['status']=='STAGE12_INDEPENDENT_BOOTSTRAP_HOLM_MATCHED'
    assert len(stats['contrasts'])==4 and stats['differences']==[]
    mpath=ev/'02_Recorded_Input_Alignment/crossbank_input_manifest_comparison.csv'
    with mpath.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==9
    for phase in ['validation','test','bows2']:
        block=[r for r in rows if r['dataset']==phase]
        assert {r['bank'] for r in block}=={'reference','w4','enhanced'}
        for col in ['input_inventory_sha256','row_metadata_sha256']:
            assert len({r[col] for r in block})==1
    with (ev/'04_Checkpoint_Lineage/checkpoint_lineage_15_updated.csv').open(encoding='utf-8',newline='') as f: ck=list(csv.DictReader(f))
    assert len(ck)==15 and {x['bank'] for x in ck}=={'reference','w4','enhanced'}
    assert all(len(x['checkpoint_sha256'])==64 for x in ck)
    assert all(x['historic_run_fully_verified']=='NO' for x in ck)
    print('PASS: archived evidence structured consistency (NOT fresh data replay)',flush=True)

def check_ast():
    for f in ROOT.rglob('*.py'):
        ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
    print('PASS: Python syntax/AST checks',flush=True)

def main():
    try:
        verify_integrity();check_ast();verify_archival_evidence()
    except Exception as e:
        print('FAIL: integrity/syntax/evidence:',type(e).__name__,str(e),file=sys.stderr)
        return 2
    out=run([sys.executable,'-m','unittest','discover','-s','02_FROZEN_RESPONSE_REPLAY_B/tests','-v'])
    if out:return out
    out=run([sys.executable,'02_FROZEN_RESPONSE_REPLAY_B/verify_step08_report.py'])
    if out:return out
    out=run([sys.executable,'06_S2_S10_STATISTICAL_CLOSEOUT/verify_packaged_statistical_closure.py'])
    if out:return out
    print('STATUS: PUBLIC_CODE_AND_AGGREGATE_CHECKS_PASS_NOT_FULL_REPRODUCTION',flush=True)
    print('No original images, model training, calibration, or private response rows were processed.',flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
