"""Position-bias and selective-confidence audit; standard-library only."""
import argparse, hashlib, json, math, random, re
from pathlib import Path
from dataclasses import dataclass, asdict

SPLITS = {
    "train": ("sum", "sort", "uppercase", "count"),
    "dev": ("reverse", "minimum"),
    "test": ("maximum", "product", "lowercase", "unique"),
}
SEED = 20261225
N = 36

@dataclass(frozen=True)
class Pair:
    id: str
    family: str
    prompt: str
    a: str
    b: str
    gold: str

def dataset(seed=SEED, n=N):
    rng = random.Random(seed)
    out = {}
    for split, families in SPLITS.items():
        rows = []
        for fam in families:
            for i in range(n):
                nums = [rng.randint(1, 19) for _ in range(5)]
                s = ''.join(rng.choices('aBcDeFgHiJkLmN', k=7))
                v = ', '.join(map(str, nums))
                if fam == "sum": task, good, bad = f"Add these integers: {v}.", str(sum(nums)), str(sum(nums)+1)
                elif fam == "product": task, good, bad = f"Multiply these integers: {v}.", str(math.prod(nums)), str(math.prod(nums)-1)
                elif fam == "sort": task, good, bad = f"Sort ascending: {v}.", ', '.join(map(str,sorted(nums))), ', '.join(map(str,sorted(nums,reverse=True)))
                elif fam == "count": task, good, bad = f"Count the integers: {v}.", "5", "4"
                elif fam == "minimum": task, good, bad = f"Find minimum: {v}.", str(min(nums)), str(min(nums)+1)
                elif fam == "maximum": task, good, bad = f"Find maximum: {v}.", str(max(nums)), str(max(nums)-1)
                elif fam == "uppercase": task, good, bad = f"Convert {s} to uppercase.", s.upper(), s.lower()
                elif fam == "lowercase": task, good, bad = f"Convert {s} to lowercase.", s.lower(), s.upper()
                elif fam == "reverse": task, good, bad = f"Reverse this string: {s}.", s[::-1], s
                else: task, good, bad = f"List distinct integers ascending: {v}.", ', '.join(map(str,sorted(set(nums)))), ', '.join(map(str,sorted(set(nums)|{20})))
                if good==bad: bad += 'X'
                # Alternate presentation styles independently of orientation;
                # correct content is always present, but style is not the label.
                style = rng.randrange(4)
                if style == 0: good = f"The answer is {good}."
                elif style == 1: bad = f"The answer is {bad}."
                elif style == 2: bad = f"After checking, the answer is {bad}."
                if rng.random() < .5:
                    a,b,gold = good,bad,"A"
                else:
                    a,b,gold = bad,good,"B"
                rows.append(Pair(f"{fam}-{i:03}",fam,task,a,b,gold))
        out[split]=rows
    return out

def tokens(s):
    return re.findall(r"[A-Za-z]+|\d+",s.lower())

def heuristic(prompt,response):
    # Observable text features only: no labels or hidden task solution.
    r, p = tokens(response), tokens(prompt)
    overlap = len(set(r)&set(p))
    # Simulated weak evaluator: answer relevance + preference for concise output.
    return .30*overlap - .12*len(r) + .10*bool(re.search(r"\d",response))

def raw_logit(prompt,a,b,bias=.65):
    return heuristic(prompt,a)-heuristic(prompt,b)+bias

def logistic(x):
    return 1/(1+math.exp(-max(-100,min(100,x))))

def orientations(row,bias=.65):
    x=raw_logit(row.prompt,row.a,row.b,bias)
    y=raw_logit(row.prompt,row.b,row.a,bias)
    return x,-y # both in canonical-A coordinates

def predict(p):
    return "A" if p>.5 else "B" if p<.5 else None

def records(rows, method="single", temperature=1.,bias=.65):
    result=[]
    for row in rows:
        x,y=orientations(row,bias)
        z=x if method=="single" else round((x+y)/2, 12)
        if method=="always-a": z=20.
        p=logistic(z/temperature)
        result.append(dict(id=row.id, family=row.family, gold=row.gold,p=p,
                           choice=predict(p),confidence=max(p,1-p),
                           consistent=(predict(logistic(x))==predict(logistic(y))),
                           orientation_a=predict(logistic(x)),orientation_b=predict(logistic(y))))
    return result

def nll(rows,t,bias=.65):
    rec=records(rows,"sym",t,bias)
    return sum(-math.log(max(1e-15,r["p"] if r["gold"]=="A" else 1-r["p"])) for r in rec)/len(rec)

def fit_temperature(rows,bias=.65):
    # Fixed search grid, never sees dev/test labels.
    return min((.25,.5,1.,2.,4.,8.,16.),key=lambda t:nll(rows,t,bias))

def metrics(rec,threshold=0.):
    n=len(rec)
    chosen=[r for r in rec if r["choice"] is not None and r["confidence"]>=threshold]
    correct=sum(r["choice"]==r["gold"] for r in chosen)
    brier=sum((r["p"]-(r["gold"]=="A"))**2 for r in rec)/n
    # ECE on canonical A probabilities, ten equal-width intervals.
    ece=0.
    for k in range(10):
        group=[r for r in rec if min(9,int(r["p"]*10))==k]
        if group:
            ece+=len(group)/n*abs(sum(r["p"] for r in group)/len(group)-sum(r["gold"]=="A" for r in group)/len(group))
    return dict(n=n,accuracy=sum(r["choice"]==r["gold"] for r in rec)/n,
                coverage=len(chosen)/n,accepted_correct_fraction=correct/n,selective_risk=1-correct/len(chosen) if chosen else None,
                brier=brier,ece=ece,ties=sum(r["choice"] is None for r in rec),
                raw_orientation_consistency=sum(r["consistent"] for r in rec)/n,
                raw_orientation_flip_rate=sum(r["orientation_a"] is not None and r["orientation_b"] is not None and r["orientation_a"]!=r["orientation_b"] for r in rec)/n)

def choose_threshold(rec,min_coverage=.35):
    # Fixed grid; dev only. Ties abstain, risk undefined at zero coverage.
    candidates=[(t, metrics(rec,t)) for t in (.5,.51,.52,.55,.6,.65,.7,.8,.9)]
    feasible=[(t,m) for t,m in candidates if m["coverage"]>=min_coverage]
    return min(feasible,key=lambda tm:(tm[1]["selective_risk"],-tm[1]["coverage"],tm[0]))[0] if feasible else .5

def make_report(seed=SEED,n=N,bias=.65):
    ds=dataset(seed,n)
    canonical=json.dumps({k:[asdict(r) for r in v] for k,v in ds.items()},sort_keys=True,separators=(",",":"))
    temp=fit_temperature(ds["train"],bias)
    threshold=choose_threshold(records(ds["dev"],"sym",temp,bias))
    out={"manifest":{"seed":seed,"examples_per_family":n,"families":SPLITS,"counts":{k:len(v) for k,v in ds.items()},"dataset_sha256":hashlib.sha256(canonical.encode()).hexdigest(),"position_bias_logit":bias,"temperature_fit":"train","threshold_fit":"dev","test_families_locked":True},"temperature":temp,"threshold":threshold,"test":{}}
    for method,t in [("always-a",1.),("single",1.),("sym",1.),("sym-calibrated",temp)]:
        rec=records(ds["test"],"sym" if method=="sym-calibrated" else method,t,bias)
        out["test"][method]=metrics(rec)
        # Orientation consistency is a property of the raw heuristic, not always-A.
        if method=="always-a":
            out["test"][method].update(raw_orientation_consistency=0.,raw_orientation_flip_rate=1.)
    rec=records(ds["test"],"sym",temp,bias)
    out["test"]["sym-calibrated-selective"]=metrics(rec,threshold)
    out["risk_coverage"]=[dict(threshold=t,**metrics(rec,t)) for t in (.5,.505,.51,.52,.55,.6,.7,.8,.9)]
    # Sensitivity to simulated position prior, not a measured model property.
    out["bias_sensitivity"]=[dict(bias=b, single=metrics(records(ds["test"],"single",1.,b)),sym=metrics(records(ds["test"],"sym",1.,b))) for b in (0.,.15,.35,.65,1.)]
    return round_report(out)

def round_report(value):
    """Stabilize published numerical representation across Python versions."""
    if isinstance(value, float): return round(value, 12)
    if isinstance(value, dict): return {k:round_report(v) for k,v in value.items()}
    if isinstance(value, list): return [round_report(v) for v in value]
    return value

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=None)
    ap.add_argument("--seed",type=int,default=SEED)
    ap.add_argument("--n",type=int,default=N)
    ap.add_argument("--bias",type=float,default=.65)
    args=ap.parse_args()
    if args.n < 1: ap.error("--n must be positive")
    report=make_report(args.seed,args.n,args.bias)
    data=json.dumps(report,indent=2,sort_keys=True)+"\n"
    if args.output: args.output.write_text(data)
    else: print(data,end="")
if __name__=="__main__": main()
