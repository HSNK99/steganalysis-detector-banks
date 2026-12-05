#!/usr/bin/env python3
"""Verify archived aggregates and published-table agreement, without private input rows.

This checks an AUTHOR-LOCAL completed replay and its archived source outputs.
It does NOT independently rerun the 1,000/2,000-bootstrap procedures without
the original response matrices/prediction rows. The separate source-input
replay script is provided for that purpose.
"""
import csv, json, math, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def csvread(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def eq(a,b,eps=1e-10):
    return abs(float(a)-float(b))<=eps
def require(cond,msg):
    if not cond:raise AssertionError(msg)

def main():
    summary=json.loads((ROOT/"REPLAY_AUDIT.json").read_text(encoding="utf-8"))
    require(summary["status"]=="COMPLETE_WITH_DOCUMENTED_DISPLAY_DISCREPANCIES","Unexpected replay completion status")
    require(summary["not_rerun"]==[],"Workflow omitted")
    require(summary["input_shas"]["test_predictions"].lower()=="a43b66524f52a8d9cb1ad0db22842debf4c6c31249a9ac6b508aa567ae7b941c","Test digest mismatch")
    require(summary["input_shas"]["bows2_predictions"].lower()=="5d98ce81137dd239a408e993cde069e0c67c44324e174c8805eb322ccfcb8ccd","BOWS2 recorded digest mismatch")
    orig_s2={(r["dataset"],r["detector"].upper()):r
             for r in csvread("ORIGINAL_ARCHIVED_S2_PRODUCER_OUTPUT.csv")}
    orig_s10={(r["dataset"],r["contrast"],r["metric"]):r
              for r in csvread("ORIGINAL_ARCHIVED_S10_PRODUCER_OUTPUT.csv")}
    actual_total=0
    printed_total=0
    printed_matches=0
    s10_unrounded=0
    actual_exceptions=[]
    for ds in ("test","bows2"):
        s2_calc=csvread(f"S2_{ds}_calculated.csv")
        s2_pub=csvread(f"S2_{ds}_vs_published.csv")
        require(len(s2_calc)==6 and len(s2_pub)==72,"S2 row count")
        for r in s2_calc:
            k=(ds,r["detector"].upper())
            orig=orig_s2[k]
            for bank in ("reference","w4","enhanced"):
                require(eq(r["auc_"+bank],orig["auc_"+bank]),"S2 AUC archived mismatch "+str(k))
            for a,b in (("reference","w4"),("w4","enhanced"),("reference","enhanced")):
                name=b+"-"+a
                require(eq(r["delta_"+name],orig["d_"+name]),"S2 delta archived mismatch "+str(k))
                low,high=orig["ci_"+name].strip("[]").split(", ")
                require(round(float(r["ci_lo_"+name]),4)==round(float(low),4),"S2 archived lower CI mismatch "+str(k))
                require(round(float(r["ci_hi_"+name]),4)==round(float(high),4),"S2 archived upper CI mismatch "+str(k))
        for r in s2_pub:
            require(r["matches_at_4dp"].lower()=="true","S2 submitted mismatch "+str((r["dataset"],r["detector"],r["field"])))
        require(summary["replayed"][f"S2_{ds}"]=={"cells":72,"display_matches":72},"S2 audit count")
        printed_total+=72
        printed_matches+=72
        s10_calc=csvread(f"S10_{ds}_calculated.csv")
        s10_pub=csvread(f"S10_{ds}_vs_published.csv")
        require(len(s10_calc)==36 and len(s10_pub)==36,"S10 row count")
        for r in s10_calc:
            k=(r["dataset"],r["contrast"],r["metric"])
            archived=orig_s10[k]
            for col in ("estimate","ci_low","ci_high"):
                require(eq(r[col],archived[col]),"S10 unrounded archived mismatch "+str((k,col)))
                s10_unrounded+=1
        for r in s10_pub:
            for col in ("estimate","ci_low","ci_high"):
                printed_total+=1
                if r[f"matches_at_display_precision_{col}"].lower()=="true":
                    printed_matches+=1
                else:
                    actual_exceptions.append((ds,r["contrast"],r["metric"],col))
        require(summary["replayed"][f"S10_{ds}"]["cells"]==108,"S10 reported cells")
        require(summary["replayed"][f"S10_{ds}"]["display_matches"]==
                sum(int(r[f"matches_at_display_precision_{k}"].lower()=="true")
                    for r in s10_pub for k in ("estimate","ci_low","ci_high")),"S10 displayed count")
    require(s10_unrounded==216,f"Wrong source equality count {s10_unrounded}")
    require((printed_matches,printed_total)==(356,360),f"Unexpected published-display agreement {printed_matches}/{printed_total}")
    expected={
        ("test","enhanced-reference @rule_calibrated","mean_set","ci_high"),
        ("test","logistic-rule @reference","mean_set","estimate"),
        ("test","logistic-rule @w4","mean_set","estimate"),
        ("bows2","w4-reference @logistic_raw","mean_set","ci_low")
    }
    require(set(actual_exceptions)==expected, "Changed set of four display exceptions")
    print("STATUS: STAGE15_1_AGGREGATE_ARCHIVE_AND_PDF_CONSISTENCY_PASS")
    print("S2: 144/144 published comparisons; S10: 216/216 unrounded archive values; total published: 356/360")
    print("NB: source-input replay executed on author machine, not by this packaged aggregate checker.")
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print("FAIL:",str(e),file=sys.stderr)
        raise
