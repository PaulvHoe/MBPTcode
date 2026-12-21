"""Closed forms of the Hedin cycles, milestone 3, step 7: the checks of test_hedin_closed_forms_backend_orders.py on
linear H4/STO-3G (atoms 1.4 bohr apart), whose four orbitals see sign patterns of the diagrams that H2's two cannot
(TEST_PLAN section 5.3), at the boxes 48, 72 and 108 at m_boson 256 and 108/512. The same couplings and bars. Slow by
the 60 s rule: about 4 minutes on one thread (235 s of backend runs, measured in four pieces of one coupling each,
0.36 GB a piece). The symbols, checks and measured values are in that file's docstring.
"""
import sys

from test_hedin_closed_forms_backend_orders import run


def test_hedin_closed_forms_backend_orders_h4():
    assert run('H4')


if __name__ == '__main__':
    sys.exit(0 if run('H4') else 1)
