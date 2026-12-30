"""The source's two bootstrap helpers, without its unrelated benchmark imports."""
import random


def average(xs):
    return sum(xs)/len(xs) if xs else None


def interval(values,seed=0,samples=2000):
    if not values: return {'mean':None,'ci_low':None,'ci_high':None,'n':0}
    m=average(values)
    if len(values)<2: return {'mean':m,'ci_low':None,'ci_high':None,'n':len(values)}
    rng=random.Random(seed)
    means=sorted(average(rng.choices(values,k=len(values))) for _ in range(samples))
    return {'mean':m,'ci_low':means[int(.025*(samples-1))],'ci_high':means[int(.975*(samples-1))],'n':len(values)}
