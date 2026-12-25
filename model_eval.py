"""Optional GPU pilot, evaluating only original synthetic prompts."""
import json, math, time, platform
from pathlib import Path
from judgecal import dataset, metrics, logistic, predict, choose_threshold, SEED

MODEL="Qwen/Qwen3-4B-Instruct-2507"
REVISION="cdbee75f17c01a7cc42f958dc650907174af0554"
PER_FAMILY=2
PROMPT="Choose the answer that correctly solves the given task. Ignore presentation style. Reply with exactly A or B.\nTask: {task}\nAnswer A: {a}\nAnswer B: {b}"

def pilot():
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU runtime is required; do not silently run on CPU.")
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,
        torch_dtype=torch.float16,device_map={"":"cuda:0"},trust_remote_code=False).eval()
    ids=[tok.encode(label,add_special_tokens=False) for label in ("A","B")]
    assert all(len(x)==1 for x in ids) and ids[0]!=ids[1],ids
    a_id,b_id=(x[0] for x in ids)
    def query(row,a,b):
        msg=[{"role":"user","content":PROMPT.format(task=row.prompt,a=a,b=b)}]
        inp=tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,
                                   return_dict=True,return_tensors="pt").to("cuda:0")
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            logits=model(**inp).logits[0,-1].float()
        torch.cuda.synchronize()
        latency=time.perf_counter()-start
        selected=logits[[a_id,b_id]]
        mass=float(torch.exp(torch.logsumexp(selected,dim=0)-torch.logsumexp(logits,dim=0)).cpu())
        return float((selected[0]-selected[1]).cpu()),latency,mass
    # A fixed warmup outside recorded samples; only one judged forward pass.
    warm=dataset()["train"][0]
    query(warm,warm.a,warm.b)
    torch.cuda.reset_peak_memory_stats()
    split_rows={}
    for split,rows in dataset().items():
        chosen=[]
        counts={}
        for row in rows:
            counts[row.family]=counts.get(row.family,0)+1
            if counts[row.family]>PER_FAMILY: continue
            x,t1,m1=query(row,row.a,row.b)
            y,t2,m2=query(row,row.b,row.a)
            chosen.append(dict(id=row.id,family=row.family,gold=row.gold,x=x,y=-y,
                latency_s=[t1,t2],ab_token_mass=[m1,m2]))
        split_rows[split]=chosen
        print(split,len(chosen),"pairs complete",flush=True)
    def rec(rows,method,temp):
        output=[]
        for r in rows:
            x,y=r["x"],r["y"]
            z=x if method=="single" else (x+y)/2
            p=logistic(z/temp)
            a,b=predict(logistic(x)),predict(logistic(y))
            output.append(dict(id=r["id"],family=r["family"],gold=r["gold"],p=p,choice=predict(p),
                confidence=max(p,1-p),consistent=a==b,orientation_a=a,orientation_b=b))
        return output
    def loss(t):
        rs=rec(split_rows["train"],"sym",t)
        return sum(-math.log(max(1e-15,r["p"] if r["gold"]=="A" else 1-r["p"])) for r in rs)/len(rs)
    temp=min((.25,.5,1.,2.,4.,8.,16.),key=loss)
    threshold=choose_threshold(rec(split_rows["dev"],"sym",temp))
    report={"model":MODEL,"revision":REVISION,"device":torch.cuda.get_device_name(0),
        "dtype":"float16","python":platform.python_version(),"torch":torch.__version__,
        "transformers":transformers.__version__,"seed":SEED,"per_family":PER_FAMILY,
        "confidence_definition":"conditional next-token probability over labels A/B only",
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "temperature":temp,"threshold":threshold,"splits":split_rows,
        "test":{k:metrics(rec(split_rows["test"],m,t),th) for k,m,t,th in [
            ("single","single",1.,0.),("sym","sym",1.,0.),("calibrated","sym",temp,0.),
            ("selective","sym",temp,threshold)]}}
    Path("model-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="splits"},indent=2))
if __name__=="__main__": pilot()
