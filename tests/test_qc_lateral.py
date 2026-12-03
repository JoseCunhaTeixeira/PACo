"""Lateral consistency (paco.qc.lateral): each window compared with its neighbours along the
line."""

import numpy as np

from paco.qc.lateral import Series, neighbourhoods, spread


def test_an_isolated_window_is_an_outlier_and_a_shared_change_is_geology() -> None:
    x = np.linspace(1.0, 20.0, 20)

    def series(xmid: float, scale: float) -> Series:
        return Series(unit=f"xmid_{xmid:.2f}", xmid=xmid, x=x, values=200.0 * scale + 0 * x)

    # Six windows agree, the fourth is 50 % faster; then the last three change together.
    ordered = [series(float(i), 1.5 if i == 3 else 1.0) for i in range(7)]
    ordered += [series(float(i), 1.5) for i in range(7, 10)]

    found = neighbourhoods(ordered, neighbours=4, max_misfit=0.1, min_shared=5)

    assert found[3].standing == "outlier"
    assert found[3].where == "on both sides"
    assert found[7].standing == "shared_change"
    assert found[0].standing == "fits"
    assert spread([1.0, 1.0, 1.0]) == 0.0


def test_misfits_in_the_values_own_unit_and_neighbours_close_enough() -> None:
    def table(xmid: float, depth: float) -> Series:
        return Series(f"xmid_{xmid:.2f}", xmid, np.array([0.0]), np.array([depth]))

    # A water table 1 m deeper than its neighbours' 1.5 m: 67 % relative, one 1 m step.
    ordered = [table(x, 2.5 if x == 3 else 1.5) for x in (1.0, 2.0, 3.0, 4.0, 5.0)]

    relative = neighbourhoods(ordered, neighbours=4, max_misfit=0.5, min_shared=1)
    metres = neighbourhoods(ordered, 4, max_misfit=1.0, min_shared=1, relative=False)
    far = [table(x, 2.5 if x == 30 else 1.5) for x in (1.0, 2.0, 30.0, 58.0, 59.0)]
    apart = neighbourhoods(far, 4, max_misfit=0.5, min_shared=1, max_distance=3.0)

    assert relative[2].standing == "outlier"
    assert metres[2].standing == "fits" and metres[2].worst == 1.0
    # 28 m from any other window: nothing to compare it with.
    assert apart[2].standing == "no_neighbours" and not apart[2].sides
