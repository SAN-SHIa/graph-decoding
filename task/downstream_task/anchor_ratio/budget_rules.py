"""Label-free square-root and rational power budgets shared by both experiments."""
import math

SQRT_COEFFICIENTS = (1, 5, 10, 15, 20, 25, 30)
POWER_EXPONENTS = ((3, 5), (2, 3), (3, 4), (4, 5), (5, 6), (9, 10))
SQRT_POWER_POLICIES = tuple('sqrt'+str(c) for c in SQRT_COEFFICIENTS) + tuple(
    'power'+str(p)+'_'+str(q) for p, q in POWER_EXPONENTS)
LABELS = {**{'sqrt'+str(c):f'ceil({c}*sqrt(N))' for c in SQRT_COEFFICIENTS},
          **{'power'+str(p)+'_'+str(q):f'ceil(N^({p}/{q}))' for p,q in POWER_EXPONENTS}}


def count_for(policy, n):
    if policy not in SQRT_POWER_POLICIES or isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError('Need a supported square-root/power rule and integer N>=2')
    if policy.startswith('sqrt'):
        coefficient=int(policy[4:])
        target=coefficient*coefficient*n
        root=math.isqrt(target)
        value=root+(root*root<target)
    else:
        numerator,denominator=map(int,policy[5:].split('_'))
        target=n**numerator
        low,high=0,n
        while low+1<high:
            middle=(low+high)//2
            if middle**denominator>=target:
                high=middle
            else:
                low=middle
        value=high
    return min(n,max(1,value))
