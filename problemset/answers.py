"""Candidate solutions and forward-only oracles for mathematical verification."""
from math import fsum, exp, log, sqrt
import numpy as np
from src.attention_lora import attention, lora, model, ops, spectral as sp
from src.attention_lora.optim import sgd


def oracle_softmax(z):
    rows = []
    for row in z:
        terms = [exp(v-max(row)) for v in row]
        rows.append([v/fsum(terms) for v in terms])
    return np.array(rows)


def oracle_head(x,w):
    q,k,v = [x @ m for m in w]
    logits = np.array([[a @ b/sqrt(len(a)) for b in k] for a in q])
    return oracle_softmax(logits) @ v


def oracle_model(p,x,y,h,c):
    losses = []
    for sample,label in zip(x,y):
        context = []
        for j in range(h):
            w,adapters = model.head_parameters(p,j,c)
            w = [base + c*(adapters[name][1] @ adapters[name][0]).T if name in adapters
                 else base for name,base in zip("QKV",w)]
            context.append(oracle_head(sample,w))
        u = sample + np.concatenate(context,axis=1) @ p["O"]
        r = u + np.tanh(u @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
        z = r[-1] @ p["Wc"] + p["bc"]
        losses.append(np.logaddexp.reduce(z) - z[label])
    return fsum(losses)/len(y)


def derivatives(f,params):
    return {k:ops.differences(f,v) for k,v in params.items()}


def answer(task, reference=False):
    i,d = task.problem_id,task.inputs
    softmax = oracle_softmax if reference else ops.softmax
    if i in (1,6):
        x = d["X"]
        q,k,v = weights = [d[key] for key in "QKV"]
        if i==1:
            m = sum(np.outer(a,b) for a,b in zip(q.T,k.T)) if reference else q@k.T
            s = np.array([[a@m@b/sqrt(q.shape[1]) for b in x] for a in x]) if reference else attention.head(x[None],weights)[1][-2][0]
            return dict(M=m,S=s,rankM=sp.rank(m),rankS=sp.rank(s))
        if reference:
            return derivatives(lambda:float(np.sum(oracle_head(x,weights)*d["G"])),
                               {key:d[key] for key in ("Q","K","V","X")})
        _,cache = attention.head(x[None],weights)
        dx,g = attention.backward(x[None],weights,cache,d["G"][None])
        return dict(g,X=dx[0])
    if i==2:
        nodes = d["nodes"]
        powers = np.arange(len(nodes))
        s = np.outer(powers,np.log(nodes))
        if reference:
            v = nodes[None,:]**powers[:,None]
            p = v/v.sum(axis=1,keepdims=True)
            det = np.prod([b-a for j,b in enumerate(nodes) for a in nodes[:j]])/np.prod(v.sum(axis=1))
        else:
            p = softmax(s)
            det = np.linalg.det(p)
        return dict(S=s,P=p,det=det,log_odds=np.log(p[:,:-1]/p[:,-1:]))
    if i==3:
        return dict(P=softmax(d["Z"]),shifted=softmax(d["Z"]+d["shift"]))
    if i==4:
        z,g = d["Z"],d["G"]
        p = softmax(z)
        j = np.array([np.diag(row)-np.outer(row,row) for row in p])
        if reference:
            j = np.stack([np.stack([ops.differences(lambda:oracle_softmax(row[None])[0,k],row)
                                    for k in range(len(row))]) for row in z])
            return dict(J=j,G=ops.differences(lambda:float(np.sum(oracle_softmax(z)*g)),z))
        return dict(J=j,G=ops.softmax_backward(p,g))
    if i==5:
        p,v = d["P"],d["V"]
        c = np.array([sum(w*b for w,b in zip(row,v)) for row in p]) if reference else p@v
        return dict(C=c,uniform=np.broadcast_to(v.mean(axis=0),c.shape).copy())
    if i==7:
        c,w = d["C"],d["W"]
        cat = lambda a,b: np.concatenate(a,axis=1) @ np.concatenate(b,axis=0)
        if reference:
            out = sum(a@b for a,b in zip(c,w))
            return dict(out=out,perm=out.copy())
        return dict(out=cat(c,w),perm=cat(c[::-1],w[::-1]))
    if i==8:
        x,p,g = d["X"],d["P"],d["G"]
        if reference:
            return derivatives(lambda:float(np.sum((x+np.tanh(x@p["W1"]+p["b1"])@p["W2"]+p["b2"])*g)),dict(p,X=x))
        _,f = model.mlp(x,p)
        dx,grads = model.mlp_backward(x,f,p,g)
        return dict(grads,X=dx)
    if i==9:
        z,y = d["Z"],d["Y"]
        if reference:
            def loss():
                return float(np.mean(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]))
            value = loss()
            return dict(loss=value,G=ops.differences(loss,z),shifted=value)
        value,g = ops.cross_entropy(z,y)
        return dict(loss=value,G=g,shifted=ops.cross_entropy(z+d["shift"],y)[0])
    if i==10:
        p,x,y,h,c = (d[key] for key in ("P","X","Y","H","C"))
        if reference:
            f = lambda:oracle_model(p,x,y,h,c)
            return dict(derivatives(f,dict(p,X=x)),loss=f())
        loss,g,dx = model.loss_and_grad(p,x,y,h,c)
        return dict(g,X=dx,loss=loss)
    if i in (11,12,13):
        x,w,a,b,c,g = (d[key] for key in ("X","W","A","B","C","G"))
        projection = lambda: x @ (w+c*(b@a).T) if reference else lora.project(x,w,a,b,c)
        if i==11:
            da = np.zeros_like(a)
            db = c * sum(np.outer(gi,a@xi) for xi,gi in zip(x,g))
            if not reference:
                back = lora.gradients(x,w,a,b,c,g)
                da,db = back["A"],back["B"]
            count = sum(1 for v in (a,b) for _ in np.ndindex(v.shape)) if reference else a.size+b.size
            return dict(delta=c*b@a,output=projection(),A=da,B=db,count=count)
        if i==12:
            if reference:
                return derivatives(lambda:float(np.sum(projection()*g)),dict(X=x,A=a,B=b))
            return lora.gradients(x,w,a,b,c,g)
        din,dout = w.shape
        r = len(a)
        if reference:
            dense = sum(din+din-1 for _ in range(dout))
            extra = sum(din+din-1 for _ in range(r))+sum(r+r-1+2 for _ in range(dout))
            prep = sum(r+r-1+2 for _ in np.ndindex(w.shape))
            n = d["N"]
            first = next(j for j in range(1,prep+2) if j*extra>prep)
            flops = (prep+n*dense,n*(dense+extra),first)
        else:
            flops = lora.flop_counts(din,dout,r,d["N"])
        merged_output = projection() if reference else x@lora.merged(w,a,b,c)
        return dict(merged=merged_output,factor=projection(),flops=flops)
    if i==14:
        g,c,eta = d["G"],d["C"],d["eta"]
        result = {}
        for key in ("A","A2"):
            a = d[key]
            if reference:
                result[key] = -eta*c*c*(g@(a.T@a))
            else:
                b = np.zeros((g.shape[0],len(a)))
                p = dict(B=b)
                sgd(p,dict(B=c*g@a.T),p,eta)
                result[key] = c*b@a
        return result
    if i==15:
        a,w,y,eta = (d[key] for key in ("A","W","Y","eta"))
        p = dict(A=a.copy(),W=w.copy())
        if reference:
            p["A"] = (1-eta)*a+eta*y if task.variant!="zero_gradient" else a.copy()
        else:
            sgd(p,dict(A=a-y,W=np.ones_like(w)),("A",),eta)
        return dict(p,loss=.5*np.linalg.norm(p["A"]-y)**2)
    if i in (16,19):
        u,v,s,k,scale,c = (d[key] for key in ("U","V","S","K","scale","C"))
        m = (u*s)@v.T
        tail = sqrt(fsum(val*val for val in s[k:]))
        if i==16:
            if reference:
                positive = s[s>0]
                ent = exp(-fsum((v/fsum(positive))*log(v/fsum(positive)) for v in positive)) if len(positive) else 0
                low = sum((s[j]*np.outer(u[:,j],v[:,j]) for j in range(k)),np.zeros_like(m))
                return dict(s=s,reconstruct=m,low=low,tail=tail,effective=ent,scaled=ent)
            left,values,right = np.linalg.svd(m,full_matrices=False)
            low,err = sp.truncate(m,k)
            return dict(s=values,reconstruct=(left*values)@right,low=low,tail=err,
                        effective=sp.effective_rank(values),
                        scaled=sp.effective_rank(np.linalg.svd(scale*m,compute_uv=False)))
        if reference:
            a,b = v[:,:k].T.copy(),u[:,:k]*(s[:k]/c)
            values = s
            total = fsum(s*s)
            energy = np.array([fsum(s[:j]**2)/total if total else 0 for j in range(5)])
        else:
            a,b = sp.teacher(m,k,c)
            values = np.linalg.svd(m,compute_uv=False)
            energy = np.array([sp.energy(values,j) or 0 for j in range(5)])
        return dict(update=c*b@a,s=values,energy=energy,residual=float(np.linalg.norm(c*b@a-m)))
    if i==17:
        p = softmax(d["Z"])
        k = d["K"]
        if reference:
            vals = np.linalg.svd(p,compute_uv=False)
            block = p[:k,:k]
            if k==len(p):
                n = p.copy()
            elif task.variant=="singular_landmarks":
                n = np.full_like(p,1/len(p))
            else:
                n = p[:,:k]@np.linalg.solve(block,p[:k])
            return dict(P=p,N=n,tail=np.linalg.norm(vals[k:]),error=np.linalg.norm(p-n))
        _,tail = sp.truncate(p,k)
        n = sp.nystrom(p,np.arange(k))
        return dict(P=p,N=n,tail=tail,error=np.linalg.norm(p-n))
    if i==18:
        v,o,p,x = (d[key] for key in ("V","O","P","X"))
        m = sum(np.outer(a,b) for a,b in zip(v.T,o)) if reference else v@o
        y = p@((x@v)@o) if reference else (p@x)@m
        return dict(M=m,Y=y,s=np.linalg.svd(m,compute_uv=False))
    p = softmax(d["Z"])
    size = len(p)
    system = p.T-np.eye(size)
    if reference:
        # The positive fixture has a unique stationary distribution.
        pi = np.linalg.lstsq(np.vstack((system,np.ones(size))),np.r_[np.zeros(size),1.],rcond=None)[0]
        radius = 1.
    else:
        system[-1] = 1
        logits = d["Z"]
        if np.array_equal(logits,logits.T) and np.array_equal(
            np.sort(logits,axis=1), np.broadcast_to(np.sort(logits[0]),logits.shape)
        ):
            pi = np.full(size,1/size)
        else:
            pi = np.linalg.solve(system,np.r_[np.zeros(size-1),1.])
        radius = np.max(np.abs(np.linalg.eigvals(p)))
    # Exact spectra for the uniform and symmetric nearly-identity fixtures.
    singular = np.linalg.svd(p,compute_uv=False)
    if reference and task.variant=="nearly_identity":
        a = np.exp(-d["Z"][0,0])
        singular = np.r_[1.,np.full(size-1,(1-a)/(1+(size-1)*a))]
        pi = np.full(size,1/size)
    return dict(P=p,pi=pi,radius=radius,s=singular,rank=sp.rank(p))

