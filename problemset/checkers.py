"""Grade supplied arrays and report the measured residual for each invariant."""
from time import perf_counter
import numpy as np
from .answers import answer
from src.attention_lora import ops, spectral as sp

GRADIENTS = {4:("J","G"),6:("Q","K","V","X"),8:("W1","W2","b1","b2","X"),
             9:("G",),10:None,12:("A","B","X")}


def check(submission,task):
    start = perf_counter()
    i,d = task.problem_id,task.inputs
    expected = answer(task,reference=True)
    records = []
    def record(name,error,tolerance):
        error = float(error)
        records.append(dict(name=name,passed=bool(np.isfinite(error) and error<tolerance),
                            measured=error if np.isfinite(error) else None,expected=0,tolerance=tolerance))

    def close(name,a,b,atol=task.atol):
        record(name,np.max(np.abs(a-b)),atol+task.rtol*np.max(np.abs(b)))

    def bound(name,actual,limit):
        record(name,max(0,actual-limit),task.atol)

    def finish():
        elapsed = perf_counter()-start
        if elapsed>10:
            record("CPU seconds over limit",elapsed-10,0)
        return dict(passed=all(v["passed"] for v in records),
                    score=sum(v["passed"] for v in records)/len(records),invariants=records,seconds=elapsed)

    a = {}
    for key,value in expected.items():
        try:
            entry = np.asarray(submission[key])
            if entry.dtype.kind not in "fiu" or entry.shape!=np.shape(value) or not np.isfinite(entry).all():
                raise ValueError(key)
            a[key] = entry.astype(float)
        except (KeyError,TypeError,ValueError,OverflowError):
            record("valid "+key,1,0.5)
    if len(a)!=len(expected):
        return finish()

    gradients = GRADIENTS.get(i,())
    if i==10:
        gradients = tuple(k for k in expected if k!="loss")
    for key,v in expected.items():
        if i==16 and key=="low":
            continue  # A tied singular subspace has multiple valid approximations.
        if key in gradients:
            err,tol = ops.gradient_error(a[key],v)
            record("central difference "+key,err,tol)
        elif key in ("rankM","rankS","rank","flops","count"):
            record("exact "+key,np.max(np.abs(a[key]-v)),.5e-12)
        else:
            close("answer "+key,a[key],v)

    if i==1:
        close("bilinear evaluation",a["S"],d["X"]@a["M"]@d["X"].T/np.sqrt(d["Q"].shape[1]))
        bound("projection rank",max(sp.rank(a["M"]),sp.rank(a["S"])),d["Q"].shape[1])
    elif i==2:
        bound("outer product rank",sp.rank(a["S"]),1)
        close("stochastic rows",a["P"].sum(axis=1),np.ones(len(a["P"])))
        close("relative logit constraint",a["log_odds"],a["S"][:,:-1]-a["S"][:,-1:])
        if task.variant=="ordinary":
            record("full probability rank",len(a["P"])-sp.rank(a["P"]),.5)
        elif task.variant=="repeated_nodes":
            bound("duplicate-node rank",sp.rank(a["P"]),len(a["P"])-1)
        else:
            s = np.linalg.svd(a["P"],compute_uv=False)
            record("near-coincident singular direction",s[-1]/s[0],1e-12)
    elif i==3:
        close("normalized rows",a["P"].sum(axis=1),np.ones(len(a["P"])))
        close("row shift",a["shifted"],a["P"])
        bound("nonnegative probabilities",-a["P"].min(),0)
    elif i==4:
        close("constant null direction",a["J"].sum(axis=-1),np.zeros_like(a["G"]))
        bound("PSD",-np.linalg.eigvalsh(a["J"]).min(),0)
        close("Jacobian adjoint",a["G"],(a["J"].swapaxes(-1,-2)@d["G"][...,None])[...,0])
    elif i==5:
        bound("convex upper limit",np.max(a["C"]-d["V"].max(axis=0)),0)
        bound("convex lower limit",np.max(d["V"].min(axis=0)-a["C"]),0)
        close("uniform rows",a["uniform"],np.broadcast_to(a["uniform"][0],a["uniform"].shape))
    elif i==6:
        close("query factor chain",a["Q"],d["X"].T@(np.linalg.pinv(d["X"].T)@a["Q"]))
        close("value factor chain",a["V"],d["X"].T@(np.linalg.pinv(d["X"].T)@a["V"]))
    elif i==7:
        close("paired permutation",a["out"],a["perm"])
        bound("sum of norm bounds",np.linalg.norm(a["out"]),
              sum(np.linalg.norm(c)*np.linalg.norm(w) for c,w in zip(d["C"],d["W"])))
    elif i==8:
        close("broadcast second bias",a["b2"],d["G"].sum(axis=0))
        if task.variant=="zero_second":
            close("residual gradient",a["X"],d["G"])
        else:
            dz = (d["G"]@d["P"]["W2"].T)*(1-np.tanh(d["X"]@d["P"]["W1"]+d["P"]["b1"])**2)
            close("broadcast first bias",a["b1"],dz.sum(axis=0))
    elif i==9:
        close("constant shift",a["shifted"],a["loss"])
        close("zero-sum gradient",a["G"].sum(axis=1),np.zeros(len(a["G"])))
    elif i==10:
        close("classifier bias shift symmetry",a["bc"].sum(),np.array(0.))
        close("classifier weight shift symmetry",a["Wc"].sum(axis=-1),np.zeros(a["Wc"].shape[0]))
    elif i==11:
        close("zero factor blocks A gradient",a["A"],np.zeros_like(a["A"]))
        close("base output",a["output"],d["X"]@d["W"])
        bound("update rank",sp.rank(a["delta"]),len(d["A"]))
    elif i==12:
        close("factor gauge symmetry",np.sum(a["A"]*d["A"]),np.sum(a["B"]*d["B"]))
        close("input adjoint",a["X"],d["G"]@(d["W"].T+d["C"]*d["B"]@d["A"]))
    elif i==13:
        record("absolute merge agreement",np.max(np.abs(a["merged"]-a["factor"])),1e-12)
        before,after,first = a["flops"]
        dense = d["W"].shape[1]*(2*d["W"].shape[0]-1)
        extra = (after-dense*d["N"])/d["N"]
        prep = before-dense*d["N"]
        bound("previous repetition not cheaper",(first-1)*extra,prep)
        record("first strictly cheaper",float(not first*extra>prep),.5)
    elif i==14:
        extra = d["A2"][-1]
        close("Gram contribution",a["A2"]-a["A"],-d["eta"]*d["C"]**2*(d["G"]@np.outer(extra,extra)))
        s = np.linalg.svd(a["A"],compute_uv=False)
        record("first update rank tail",np.linalg.norm(s[len(d["A"]):]),
               1e-12 * max(1,s[0]))
    elif i==15:
        record("frozen bit pattern",float(not np.array_equal(a["W"].view(np.uint64),d["W"].view(np.uint64))),.5)
        bound("quadratic descent",a["loss"],.5*np.linalg.norm(d["A"]-d["Y"])**2)
        close("reported objective",a["loss"],.5*np.linalg.norm(a["A"]-d["Y"])**2)
    elif i==16:
        close("discarded energy",np.linalg.norm(a["reconstruct"]-a["low"]),a["tail"])
        bound("truncated rank",sp.rank(a["low"]),d["K"])
        close("scale-free entropy",a["effective"],a["scaled"])
    elif i==17:
        bound("landmark rank",sp.rank(a["N"]),d["K"])
        bound("SVD optimality",a["tail"],a["error"])
        close("actual residual",np.linalg.norm(a["P"]-a["N"]),a["error"])
    elif i==18:
        bound("value width rank",sp.rank(a["M"]),d["V"].shape[1])
        close("context associativity",a["Y"],d["P"]@(d["X"]@a["M"]))
    elif i==19:
        bound("monotone energy",-np.diff(a["energy"]).min(),0)
        bound("adapter rank",sp.rank(a["update"]),d["K"])
        close("teacher residual",np.linalg.norm(a["update"]-(d["U"]*d["S"])@d["V"].T),a["residual"])
    else:
        close("right eigenvector",a["P"].sum(axis=1),np.ones(len(a["P"])))
        close("left stationary vector",a["pi"]@a["P"],a["pi"])
        close("unit mass",a["pi"].sum(),np.array(1.))
        bound("nonnegative stationary mass",-a["pi"].min(),0)
        bound("unit spectral radius",a["radius"],1)
    return finish()

