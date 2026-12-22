"""Closed forms of the Hedin cycles, milestone 3, step 7: checks 1 to 4 of test_hedin_closed_forms_orders.py at v^5, on
the 1334 diagrams of the exact set from (HF), the 16 of cycle 1, the 188 of SG-I/L's cycle 2 and the 256 of
SG-Gamma/W's (the step-6 note's section 1). Slow by the 60 s rule: 62 s on one thread and 0.13 GB, most of it the 1334
diagrams' time orderings on the three molecules. The symbols, checks and bars are that file's, which runs its check 5
(cycle 3's static diagrams) at v^5 itself.
"""
import sys

from test_hedin_closed_forms_orders import run

#: the order checked here
ORDERS = (5,)


def test_hedin_closed_forms_orders_v5():
    assert run(ORDERS, cycle3=())


if __name__ == '__main__':
    sys.exit(0 if run(ORDERS, cycle3=()) else 1)
