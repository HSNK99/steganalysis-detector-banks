#!/usr/bin/env python3
"""JEI S2/S10 read-only auditor; independently applies archived resampling rules.
The script is a derivative verification tool, NOT a claimed original training script.
Requires: numpy, pandas, scipy. Does not fit models, train, or modify source data.
"""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ALG_ORDER = ["WOW","S-UNIWARD","HILL","HUGO","MiPOD"]
BANKS = ["reference","w4","enhanced"]
CONTRASTS = [("reference","w4"),("w4","enhanced"),("reference","enhanced")]
SPLITS = {
    "test":("test_47497bf024cf_0bd733fc6d58","test"),
    "bows2":("bows2_08ebcefb4970_ed01ac5a210d","bows2")
}
FROZEN = {
    "reference":"07_decision_models/p04_validation_v1/frozen_models/reference.json",
    "w4":"07_decision_models/p04_validation_w4_v1/frozen_models/w4.json",
    "enhanced":"07_decision_models/p04_validation_v1/frozen_models/enhanced.json"
}
BOSS_PRED_SHA = "a43b66524f52a8d9cb1ad0db22842debf4c6c31249a9ac6b508aa567ae7b941c"

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()

def norm(s):
    return re.sub(r"[^A-Z]","",str(s).upper())

def matrix(root,bank,ds):
    split,stem=SPLITS[ds]
    d=root/"06_response_matrices"/(bank+"_bank")/"p04"/split
    f=d/(stem+"_response_matrix_raw.csv")
    invf=d/(stem+"_input_inventory.csv")
    if not (f.is_file() and invf.is_file()):
        raise FileNotFoundError(f"Required for S2: {f} and {invf}")
    M=pd.read_csv(f,dtype={"cover_id":str})
    inv=pd.read_csv(invf,dtype={"cover_id":str})
    if "row_id" not in M.columns:
        if len(M)!=len(inv):raise ValueError(f"row-count mismatch {f}")
        M.insert(0,"row_id",inv.row_id.to_numpy())
    missing=[k for k in ["cover_id","true_class","binary_label"] if k not in M.columns]
    if missing:
        M=M.merge(inv[["row_id"]+missing],on="row_id",how="left",validate="one_to_one")
    if M[["row_id","cover_id","true_class","binary_label"]].isna().any().any():
        raise ValueError("Missing aligned metadata in "+str(f))
    return M.sort_values("row_id").reset_index(drop=True)

def auc(y,s):
    r=rankdata(s)
    n1=int(y.sum());n0=len(y)-n1
    return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*n0))

def replay_s2(root,ds):
    frozen={bank:json.loads((root/FROZEN[bank]).read_text(encoding="utf8"))["models"] for bank in BANKS}
    order=frozen["reference"]["logistic"]["algorithm_order"]
    normed={norm(x) for x in order}
    if normed!={norm(x) for x in ALG_ORDER}:raise ValueError("Unexpected frozen algorithm set")
    score={};ids=None
    for bank in BANKS:
        M=matrix(root,bank,ds)
        C=M[M.binary_label==0].set_index("cover_id")
        if not C.index.is_unique:raise ValueError("Duplicate covers")
        this_ids=np.sort(C.index.unique())
        if ids is None:ids=this_ids
        elif not np.array_equal(ids,this_ids):raise ValueError("Cross-bank identity mismatch")
        for alg in order:
            found=[c for c in frozen[bank]["logistic"]["features"] if norm(alg) in norm(c)]
            if len(found)!=1:raise ValueError(f"Feature mismatch: {bank}/{alg}: {found}")
            feat=found[0]
            S=M[(M.binary_label==1)&(M.true_class.map(norm)==norm(alg))].set_index("cover_id")
            if not S.index.is_unique or not np.array_equal(np.sort(S.index.unique()),ids):
                raise ValueError(f"Stego identity mismatch: {bank}/{alg}")
            score[(bank,alg)]=(C.loc[ids,feat].to_numpy(float),S.loc[ids,feat].to_numpy(float))
    n=len(ids)
    expected_n=1500 if ds=="test" else 10000
    if n!=expected_n:raise ValueError(f"Expected {expected_n} identities, got {n}")
    y=np.r_[np.zeros(n),np.ones(n)]
    point={k:auc(y,np.r_[v[0],v[1]]) for k,v in score.items()}
    rng=np.random.default_rng(42);B=1000
    boot={k:np.empty(B) for k in score}
    for bi in range(B):
        idx=rng.integers(0,n,n)
        for k,(c,s) in score.items():
            boot[k][bi]=auc(y,np.r_[c[idx],s[idx]])
    output=[]
    for alg in list(order)+["MEAN"]:
        algs=list(order) if alg=="MEAN" else [alg]
        pt={b:float(np.mean([point[(b,a)] for a in algs])) for b in BANKS}
        bt={b:np.mean([boot[(b,a)] for a in algs],axis=0) for b in BANKS}
        rec={"dataset":ds,"detector":alg,
             **{"auc_"+b:pt[b] for b in BANKS}}
        for a,b in CONTRASTS:
            diff=bt[b]-bt[a]
            k=b+"-"+a
            rec["delta_"+k]=pt[b]-pt[a]
            rec["ci_lo_"+k]=float(np.percentile(diff,2.5))
            rec["ci_hi_"+k]=float(np.percentile(diff,97.5))
        output.append(rec)
    return output

def replay_s10(csvfile,ds):
    D=pd.read_csv(csvfile,dtype={"cover_id":str})
    needed=["cover_id","bank","method","binary_label","uniform_tie_credit","contains_true","candidate_size"]
    if any(col not in D.columns for col in needed):
        raise ValueError(f"Missing columns from {csvfile}: {set(needed)-set(D.columns)}")
    S=D[D.binary_label==1].copy()
    ids=np.sort(S.cover_id.unique())
    n=len(ids);expected=1500 if ds=="test" else 10000
    if n!=expected:raise ValueError(f"S10 wrong identity count: {n}, expected {expected}")
    S["top1_tie"]=S.uniform_tie_credit.astype(float)*100
    S["retention"]=S.contains_true.astype(float)*100
    S["mean_set"]=S.candidate_size.astype(float)
    MET=["top1_tie","retention","mean_set"]
    V={}
    for (b,m),g in S.groupby(["bank","method"]):
        if m not in ("logistic_raw","rule_calibrated"):continue
        grouped=g.groupby("cover_id")[MET].mean().reindex(ids)
        if grouped.isna().any().any():raise ValueError(f"Missing group in {b}/{m}")
        if not g.groupby("cover_id").size().eq(5).all():
            raise ValueError(f"Expected five derivatives per cover in {b}/{m}")
        V[(b,m)]=grouped
    if len(V)!=6:raise ValueError("Expected six bank/method groups")
    rng=np.random.default_rng(42)
    C=np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(2000)]).astype(np.float32)
    def cell(vec):
        d=vec.astype(np.float32)
        boot=C@d/n
        lo,hi=np.percentile(boot,[2.5,97.5])
        return {"estimate":float(d.mean()),"ci_low":float(lo),"ci_high":float(hi)}
    get=lambda b,m,x:V[(b,m)][x].to_numpy()
    output=[]
    for metric in MET:
        for a,b in CONTRASTS:
            for m in ("logistic_raw","rule_calibrated"):
                d=get(b,m,metric)-get(a,m,metric)
                output.append({"dataset":ds,"contrast":f"{b}-{a} @{m}","metric":metric,**cell(d)})
        for b in BANKS:
            output.append({"dataset":ds,"contrast":f"logistic-rule @{b}","metric":metric,
                           **cell(get(b,"logistic_raw",metric)-get(b,"rule_calibrated",metric))})
        for a,b in CONTRASTS:
            d=(get(b,"logistic_raw",metric)-get(b,"rule_calibrated",metric))-(get(a,"logistic_raw",metric)-get(a,"rule_calibrated",metric))
            output.append({"dataset":ds,"contrast":f"interaction {a}->{b}","metric":metric,**cell(d)})
    return output

def compare_s2(computed,reference):
    # Table S2 names its aggregate row "Mean"; the executed numerical
    # producer labels the same row "MEAN". Normalise only the text key.
    # No scientific calculation, sample, seed or numerical value is changed.
    ref={(str(r.dataset).lower(),norm(r.detector),r.field):float(r.published_value)
         for r in reference.itertuples(index=False)}
    res=[]
    for item in computed:
        ds,det=item["dataset"],item["detector"]
        for field,calc in item.items():
            if field in ("dataset","detector"):continue
            key=(str(ds).lower(),norm(det),field)
            if key not in ref:
                raise ValueError(f"S2 published reference has no entry for {key}")
            original=ref[key]
            res.append({"dataset":ds,"detector":det,"field":field,
                        "calculated":calc,"published":original,
                        "matches_at_4dp":round(calc,4)==round(original,4)})
    return res

def compare_s10(computed,reference):
    ref={(r.dataset,r.contrast,r.metric):r for r in reference.itertuples(index=False)}
    res=[]
    for item in computed:
        k=item["dataset"],item["contrast"],item["metric"]
        r=ref[k];dec=3 if item["metric"]=="mean_set" else 2
        row={"dataset":k[0],"contrast":k[1],"metric":k[2]}
        for a,b in (("estimate","published_estimate"),("ci_low","published_ci_low"),("ci_high","published_ci_high")):
            row["calculated_"+a]=item[a]
            row["published_"+a]=getattr(r,b)
            row["matches_at_display_precision_"+a]=round(item[a],dec)==round(getattr(r,b),dec)
        res.append(row)
    return res

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True,help="Immutable H51-P3 project root")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--test-only",action="store_true",help="BOSSBase only")
    ap.add_argument("--skip-s2",action="store_true")
    ap.add_argument("--test-predictions",type=Path,default=None,help="Override for local audit only")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    s2ref=pd.read_csv(here/"S2_PUBLISHED_FROM_JEI_PDF.csv")
    s10ref=pd.read_csv(here/"S10_PUBLISHED_FROM_JEI_PDF.csv")
    report={"status":"INCOMPLETE_DO_NOT_REPORT_SUCCESS","replayed":{},
            "input_shas":{},"not_rerun":[]}
    # Write a visible failure-safe marker before any processing. If execution
    # raises, a mistakenly zipped directory cannot masquerade as a successful replay.
    (args.out/"REPLAY_AUDIT.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    for ds in (["test"] if args.test_only else ["test","bows2"]):
        if not args.skip_s2:
            try:
                s2=replay_s2(args.root,ds)
                pd.DataFrame(s2).to_csv(args.out/f"S2_{ds}_calculated.csv",index=False)
                c=compare_s2(s2,s2ref)
                pd.DataFrame(c).to_csv(args.out/f"S2_{ds}_vs_published.csv",index=False)
                report["replayed"][f"S2_{ds}"]={"cells":len(c),"display_matches":sum(x["matches_at_4dp"] for x in c)}
            except FileNotFoundError as e:
                report["not_rerun"].append(str(e))
        pf=args.test_predictions if ds=="test" and args.test_predictions else (
            args.root/"09_canonical_results"/
            ("test_0.4bpp_threebank_v1/test_predictions.csv" if ds=="test" else
             "bows2_0.4bpp_threebank_v1/bows2_predictions.csv"))
        if pf.is_file():
            sha=digest(pf)
            report["input_shas"][f"{ds}_predictions"]=sha
            if ds=="test" and sha!=BOSS_PRED_SHA:
                raise RuntimeError("STOP: BOSSBase predictions SHA-256 not the frozen canonical input")
            rows=replay_s10(pf,ds)
            pd.DataFrame(rows).to_csv(args.out/f"S10_{ds}_calculated.csv",index=False)
            c=compare_s10(rows,s10ref)
            pd.DataFrame(c).to_csv(args.out/f"S10_{ds}_vs_published.csv",index=False)
            cols=[x for x in c[0] if x.startswith("matches_at_display_precision")]
            report["replayed"][f"S10_{ds}"]={"cells":len(c)*3,
                "display_matches":sum(sum(bool(x[k]) for k in cols) for x in c)}
        else:
            report["not_rerun"].append("Missing S10 input: "+str(pf))
    # Distinguish successful execution from exact numerical matching.
    complete=(len(report["replayed"])==4 and not report["not_rerun"])
    all_matched=all(item.get("cells")==item.get("display_matches")
                    for item in report["replayed"].values())
    report["status"]=(
        "COMPLETE_ALL_DISPLAY_MATCHED" if complete and all_matched
        else "COMPLETE_WITH_DOCUMENTED_DISPLAY_DISCREPANCIES" if complete
        else "PARTIAL_REPRODUCTION_INPUTS_MISSING" if report["not_rerun"]
        else "PARTIAL_REPRODUCTION_REQUESTED_SCOPE"
    )
    (args.out/"REPLAY_AUDIT.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
