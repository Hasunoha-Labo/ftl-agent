"""JSON evidence must have unique keys and finite numbers."""

import json
import math


def _pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _constant(token):
    raise ValueError(f"invalid JSON number {token}")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        return _constant(token)
    return value


def loads(raw):
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_finite_float)
