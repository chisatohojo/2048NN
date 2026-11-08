"""Pure first-crossing reward layer; previews never mutate the paid flag."""

from numba import njit


@njit(cache=True)
def transition(gain, before_max, after_max, moved, paid, bonus):
    eligible = moved and not paid and before_max < 11 and after_max >= 11
    extra = bonus if eligible else 0
    return gain + extra, extra, paid or eligible
