"""Seeded public inputs; the problem number selects a fixed solution structure."""
from dataclasses import dataclass
import numpy as np
from src.attention_lora.model import initialize, with_adapters

TITLES = (
    "Bilinear and logit rank", "Rank after softmax", "Stable row softmax",
    "Softmax Jacobian and reverse mode", "Convex attention context",
    "Attention derivatives", "Multi-head ordering", "Residual MLP derivatives",
    "Cross-entropy", "Complete model derivatives", "Adapter size and zero initialization",
    "LoRA derivatives", "Merge equivalence and FLOPs", "First SGD step",
    "Frozen parameters", "Eckart–Young and effective rank", "Attention approximation",
    "Value-output map", "Intrinsic rank and exact teacher", "Markov attention",
)
EDGES = (
    ("one_channel","zero_query"), ("repeated_nodes","close_nodes"),
    ("extreme","uniform"), ("saturated","singleton"),
    ("constant_values","singleton"), ("one_channel","zero_input"),
    ("single_head","zero_head"), ("saturated","zero_second"),
    ("equal_logits","extreme"), ("singleton","adapter_initialization"),
    ("zero_activation","oversized_rank"), ("zero_B","omit_scaling_trap"),
    ("rank_one","zero_B"), ("matched_gram","different_gram"),
    ("zero_gradient","frozen_drift_trap"), ("zero_matrix","tied_spectrum"),
    ("singular_landmarks","all_landmarks"), ("dependent_values","zero_output"),
    ("zero_target","below_rank"), ("uniform","nearly_identity"),
)


@dataclass
class Task:
    problem_id: int
    seed: int
    variant: str
    inputs: dict
    atol: float = 1e-10
    rtol: float = 1e-8


def generate(i,seed,variant="ordinary"):
    if variant not in ("ordinary",*EDGES[i-1]):
        raise ValueError(variant)
    rng = np.random.default_rng(seed)
    def n(*shape):
        return rng.uniform(-.8,.8,shape)

    t = 3 + seed%2
    if i in (1,6):
        k = 1 if variant=="one_channel" else 2+seed%2
        x = n(t,4)
        q,kmat,v = n(4,k),n(4,k),n(4,2)
        if variant=="zero_query": q *= 0
        if variant=="zero_input": x *= 0
        data = dict(X=x,Q=q,K=kmat,V=v,G=n(t,2))
    elif i==2:
        nodes = 1.4 + np.arange(t)*rng.uniform(.45,.7)
        if variant=="repeated_nodes": nodes[1] = nodes[0]
        if variant=="close_nodes": nodes[1] = nodes[0]+1e-13
        data = dict(nodes=nodes)
    elif i in (3,4,9):
        z = 2*n(t,1 if variant=="singleton" else t)
        if variant in ("extreme","saturated"): z[:,0] += 1000
        if variant in ("uniform","equal_logits"): z[:] = z[:,:1]
        data = dict(Z=z,G=n(*z.shape),shift=1000*n(t,1),Y=rng.integers(z.shape[1],size=t))
    elif i==5:
        if variant=="singleton": t = 1
        p = rng.uniform(.2,1,(t,t))
        p /= p.sum(axis=1,keepdims=True)
        v = n(t,2)
        if variant=="constant_values": v[:] = v[:1]
        data = dict(P=p,V=v)
    elif i==7:
        h = 1 if variant=="single_head" else 2+seed%3
        blocks = n(h,t,2)
        if variant=="zero_head": blocks[0] *= 0
        data = dict(C=blocks,W=n(h,2,3))
    elif i==8:
        p = dict(W1=n(3,2),W2=n(2,3),b1=n(2),b2=n(3))
        if variant=="saturated": p["b1"][0] = 40
        if variant=="zero_second": p["W2"] *= 0
        data = dict(P=p,X=n(t,3),G=n(t,3))
    elif i==10:
        h = 1+seed%2
        p = initialize(2,h,2,3,seed)
        c = 1.7
        if seed%2 or variant=="adapter_initialization":
            p = with_adapters(p,h,1,seed)
            if variant!="adapter_initialization":
                for key in p:
                    if key.endswith("B"): p[key][:] = n(*p[key].shape)
        data = dict(P=p,H=h,C=c,X=n(2,1 if variant=="singleton" else 2,2),Y=np.array([0,2]))
    elif i in (11,12,13):
        r = 1 if variant=="rank_one" else 4 if variant=="oversized_rank" else 2+seed%2
        a,b,x = n(r,3),n(2,r),n(t,3)
        if i==11 or variant=="zero_B": b *= 0
        if variant=="zero_activation": x *= 0
        c = 3.25 if variant=="omit_scaling_trap" else 1.7+seed%5/10
        data = dict(A=a,B=b,X=x,W=n(3,2),G=n(t,2),C=c,N=1+seed%12)
    elif i==14:
        # Both dimensions exceed every r, so the bound rank(update) <= r can fail.
        a = n(1+seed%3,5)
        if variant=="matched_gram":
            extra = np.zeros((1,5))
        elif variant=="different_gram":
            extra = a[:1].copy()
        else:
            extra = n(1,5)
        data = dict(A=a,A2=np.concatenate((a,extra)),G=n(4,5),C=1.7,eta=.15)
    elif i==15:
        a,base,target = n(2,3),n(2,3),n(2,3)
        if variant=="zero_gradient": target = a.copy()
        if variant=="frozen_drift_trap": base[0,0] = -0.0
        data = dict(A=a,W=base,Y=target,eta=.3)
    elif i in (16,19):
        u,_ = np.linalg.qr(n(4,4))
        v,_ = np.linalg.qr(n(4,4))
        s = np.sort(rng.uniform(.4,4,4))[::-1]
        if i==19: s[2:] = 0
        if variant in ("zero_matrix","zero_target"): s *= 0
        if variant=="tied_spectrum": s[:2] = s[0]
        data = dict(U=u,V=v,S=s,K=(1 if variant=="below_rank" else 2+seed%2) if i==19 else seed%5,
                    scale=rng.uniform(2,5),C=1.7)
    elif i in (17,20):
        if variant=="nearly_identity":
            z = np.eye(t)*rng.uniform(25,32)
        elif variant in ("uniform","singular_landmarks"):
            z = np.repeat(n(t,1),t,axis=1)
        else:
            z = n(t,t)
        data = dict(Z=z,K=t if variant=="all_landmarks" else 2)
    else:
        w,o = n(4,2),n(2,4)
        if variant=="dependent_values": w[:,1] = w[:,0]
        if variant=="zero_output": o *= 0
        p = rng.uniform(.2,1,(t,t))
        p /= p.sum(axis=1,keepdims=True)
        data = dict(V=w,O=o,P=p,X=n(t,4))
    return Task(i,seed,variant,data)

