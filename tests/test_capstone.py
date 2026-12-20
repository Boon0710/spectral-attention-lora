import unittest
import numpy as np
from problemset.answers import answer
from problemset.checkers import check
from problemset.tasks import EDGES, TITLES, generate
from src.attention_lora import model, ops, spectral
from src.attention_lora.data import samples


class MathematicalChecks(unittest.TestCase):
    def test_all_adversarial_fixtures(self):
        for i, variants in enumerate(EDGES, 1):
            for seed, variant in enumerate(variants):
                with self.subTest(i=i, variant=variant):
                    task = generate(i, seed, variant)
                    result = check(answer(task), task)
                    self.assertTrue(result["passed"], result)

    def test_every_parameter_and_input_for_each_head_count(self):
        for h in range(1, 5):
            rng = np.random.default_rng(h)
            x = rng.normal(0,.3,(2,2,h))
            y = np.array([0,1])
            base = model.initialize(h,h,2,2,h)
            for adapters in (False,True):
                p = model.with_adapters(base,h,1,h) if adapters else base
                if adapters:
                    for k in p:
                        if k.endswith("B"):
                            p[k][:] = .2
                    np.testing.assert_allclose(model.forward(p,x,h,1.7)[0],
                                               model.forward(p,x,h,1.7,merge=True)[0],
                                               atol=1e-12,rtol=0)
                f = lambda:ops.cross_entropy(model.forward(p,x,h,1.7)[0],y)[0]
                _,grads,dx = model.loss_and_grad(p,x,y,h,1.7)
                for k,v in dict(p,X=x).items():
                    with self.subTest(heads=h,adapters=adapters,key=k):
                        error,tol = ops.gradient_error(dict(grads,X=dx)[k],ops.differences(f,v))
                        self.assertLess(error,tol)

    def test_seeded_disjoint_pairs(self):
        x,y,target,splits,ids = samples(7)
        self.assertEqual(len(np.unique(ids)),25)
        self.assertEqual(sum(len(ids[s]) for s in splits.values()),25)
        a,b = np.divmod(ids,5)
        np.testing.assert_array_equal(y,(a+b)%5)
        np.testing.assert_array_equal(target,(a+2*b)%5)
        np.testing.assert_array_equal(x.sum(axis=-1),2)

    def test_wrong_answers_are_rejected(self):
        for i in range(1,len(TITLES)+1):
            with self.subTest(i=i):
                task = generate(i,21)
                submitted = answer(task)
                key = next(iter(submitted))
                submitted[key] = np.asarray(submitted[key],dtype=float)+2
                self.assertFalse(check(submitted,task)["passed"])

    def test_stationary_vector_of_nearly_reducible_chains(self):
        # Two states with exit probabilities a and b have pi = (b, a)/(a + b).
        for a,b in ((.3,.1),(1e-12,3e-12),(1e-15,1e-13)):
            with self.subTest(a=a,b=b):
                pi = spectral.stationary(np.array([[1-a,a],[b,1-b]]))
                np.testing.assert_allclose(pi,np.array([b,a])/(a+b),rtol=1e-12,atol=0)
        for seed in range(10):
            p = ops.softmax(generate(20,seed,"nearly_identity").inputs["Z"])
            np.testing.assert_allclose(spectral.stationary(p),1/len(p),rtol=1e-12,atol=0)

    def test_first_update_rank_check_can_fail_for_every_adapter_rank(self):
        for seed in range(3):
            task = generate(14,seed)
            submitted = answer(task)
            r = len(task.inputs["A"])
            u,s,vt = np.linalg.svd(submitted["A"],full_matrices=False)
            s[r] = .1*s[0]
            submitted["A"] = (u*s)@vt
            tail = [v for v in check(submitted,task)["invariants"] if v["name"]=="first update rank tail"]
            with self.subTest(r=r):
                self.assertFalse(tail[0]["passed"])

    def test_targeted_mutants(self):
        mutations = (
            (12,"omit_scaling_trap",lambda a,d:a.update(A=a["A"]/d["C"],B=a["B"]/d["C"])),
            (3,"ordinary",lambda a,d:a.update(P=ops.softmax(d["Z"].T).T)),
            (15,"frozen_drift_trap",lambda a,d:a.update(W=np.nextafter(a["W"],np.inf))),
            (1,"one_channel",lambda a,d:a.update(rankS=2)),
            (1,"ordinary",lambda a,d:a.update(M=a["M"].T)),
            (5,"ordinary",lambda a,d:a["C"].fill(np.nan)),
            (16,"ordinary",lambda a,d:a.update(tail=a["tail"]+1)),
            (2,"ordinary",lambda a,d:a.pop("P")),
            (8,"ordinary",lambda a,d:a.update(X=a["X"].T)),
        )
        for i,variant,mutate in mutations:
            with self.subTest(i=i,variant=variant):
                task = generate(i,13,variant)
                submitted = answer(task)
                self.assertTrue(check(submitted,task)["passed"])
                mutate(submitted,task.inputs)
                self.assertFalse(check(submitted,task)["passed"])

