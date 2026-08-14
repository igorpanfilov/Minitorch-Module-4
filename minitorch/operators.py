"""Collection of the core mathematical operators used throughout the code base."""

import math

# ## Task 0.1
from typing import Callable, Iterable

#
# Implementation of a prelude of elementary functions.

# Mathematical functions:
# - mul
# - id
# - add
# - neg
# - lt
# - eq
# - max
# - is_close
# - sigmoid
# - relu
# - log
# - exp
# - log_back
# - inv
# - inv_back
# - relu_back
#
# For sigmoid calculate as:
# $f(x) =  \frac{1.0}{(1.0 + e^{-x})}$ if x >=0 else $\frac{e^x}{(1.0 + e^{x})}$
# For is_close:
# $f(x) = |x - y| < 1e-2$


# TODO: Implement for Task 0.1.
def mul(x: float, y: float) -> float:
    return float(x * y)

def id(x: float) -> float:
    return float(x)

def add(x: float, y: float) -> float:
    return float(x + y)

def neg(x: float) -> float:
    return float(-x)

def lt(x: float, y: float) -> bool:
    return x < y

def eq(x: float, y: float) -> bool:
    return x == y

def max(x: float, y: float) -> float:
    if x > y:
        return x
    else:
        return y

def is_close(x: float, y: float) -> bool:
    return abs(x - y) < 1e-2

def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        return math.exp(x) / (1.0 + math.exp(x))

def relu(x: float) -> float:
    return x if x > 0.0 else 0.0

def log(x: float) -> float:
    return math.log(x)

def exp(x: float) -> float:
    return math.exp(x)

def inv(x: float) -> float:
    return 1.0 / x

def log_back(x: float, y: float) -> float:
    return y / x

def inv_back(x: float, y: float) -> float:
    return -y / (x * x)

def relu_back(x: float, y: float) -> float:
    if x > 0:
        return y
    else:
        return 0.0
# ## Task 0.3

# Small practice library of elementary higher-order functions.

# Implement the following core functions
# - map
# - zipWith
# - reduce
#
# Use these to implement
# - negList : negate a list
# - addLists : add two lists together
# - sum: sum lists
# - prod: take the product of lists


# TODO: Implement for Task 0.3
def map(fn: Callable[[float], float], l: Iterable[float]) -> Iterable[float]:
    return [fn(x) for x in l]

def zipWith(fn: Callable[[float, float], float], l1: Iterable[float], l2: Iterable[float]) -> Iterable[float]:
    return [fn(x, y) for x, y in zip(l1, l2)]

def reduce(fn: Callable[[float, float], float], l: Iterable[float], start: float) -> float:
    result = start
    for x in l:
        result = fn(result, x)
    return result

def addLists(l1, l2):
    return zipWith(add, l1, l2)

def negList(l1):
    return map(neg, l1)

def sum(l1):
    return reduce(add, l1, 0.0)

def prod(l1):
    return reduce(mul, l1, 1.0)


