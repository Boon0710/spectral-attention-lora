"""SGD and bias-corrected Adam with explicit trainable keys."""
import numpy as np


def sgd(p,g,keys,eta):
    for key in keys:
        p[key] -= eta*g[key]


class Adam:
    def __init__(self,p,keys):
        self.m = {key:np.zeros_like(p[key]) for key in keys}
        self.v = {key:np.zeros_like(p[key]) for key in keys}
        self.t = 0

    def step(self,p,g,eta):
        self.t += 1
        for key in self.m:
            self.m[key] = .9*self.m[key] + .1*g[key]
            self.v[key] = .999*self.v[key] + .001*g[key]**2
            mean = self.m[key]/(1-.9**self.t)
            var = self.v[key]/(1-.999**self.t)
            p[key] -= eta * mean/(np.sqrt(var)+1e-8)

