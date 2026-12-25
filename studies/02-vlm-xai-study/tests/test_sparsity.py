"""Stage 5: sparsity of attention. Pure arithmetic on grids."""
import numpy as np
import pytest

from xai_vlm.metrics.sparsity import gini, mass_inside_region, region_area_fraction


def test_uniform_attention_has_gini_zero():
    """Attention spread evenly over every patch is maximally unfocused."""
    assert gini(np.ones((8, 8))) == pytest.approx(0.0, abs=1e-9)


def test_all_mass_on_one_patch_approaches_one():
    g = np.zeros((8, 8))
    g[3, 4] = 1.0
    assert gini(g) > 0.98


def test_gini_of_a_hand_computed_case():
    """Four patches with mass 1,2,3,4. Gini for this is 0.25 exactly.

    Worked by hand: sum|xi-xj| over all ordered pairs = 40; 2*n^2*mean = 2*16*2.5
    = 80; 40/80 = 0.25.
    """
    assert gini(np.array([[1.0, 2.0], [3.0, 4.0]])) == pytest.approx(0.25)


def test_gini_is_scale_invariant():
    """Doubling every value changes nothing about the distribution's shape."""
    g = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert gini(g) == pytest.approx(gini(g * 7.0))


def test_gini_of_all_zeros_is_nan_not_zero():
    """No attention at all is not 'perfectly even attention'."""
    assert gini(np.zeros((4, 4))) != gini(np.zeros((4, 4)))  # nan


def test_mass_inside_region_counts_only_the_box():
    grid = np.zeros((10, 10))
    grid[0:5, 0:5] = 1.0          # all mass in the top-left quadrant
    # region covering exactly that quadrant of a 100x100 image
    assert mass_inside_region(grid, (0, 0, 50, 50), (100, 100)) == pytest.approx(1.0)


def test_mass_outside_region_is_zero():
    grid = np.zeros((10, 10))
    grid[8:10, 8:10] = 1.0        # mass in the bottom-right
    assert mass_inside_region(grid, (0, 0, 20, 20), (100, 100)) == pytest.approx(0.0)


def test_region_area_fraction_is_the_null_for_mass_inside():
    """If attention were uniform noise, mass-inside would equal the region's area
    fraction. That is the checkable null the metric is read against."""
    assert region_area_fraction((0, 0, 50, 50), (100, 100)) == pytest.approx(0.25)


def test_mass_inside_equals_area_fraction_for_uniform_attention():
    """The null, demonstrated: uniform attention puts exactly the area fraction
    of its mass inside any region."""
    grid = np.ones((20, 20))
    got = mass_inside_region(grid, (0, 0, 50, 50), (100, 100))
    assert got == pytest.approx(region_area_fraction((0, 0, 50, 50), (100, 100)), abs=0.01)


# --- sink-corrected scores (secondary analysis, 2026-11-22) -------------------
from xai_vlm.metrics.sparsity import (  # noqa: E402
    mass_inside_region_sinkfree,
    region_area_fraction_sinkfree,
)


def test_sinkfree_with_no_sinks_equals_original():
    rng = np.random.default_rng(0)
    for _ in range(200):
        rows, cols = rng.integers(4, 30, size=2)
        g = rng.random((rows, cols))
        w, h = 1200, 900
        x0, y0 = rng.uniform(0, w - 1), rng.uniform(0, h - 1)
        box = (x0, y0, rng.uniform(x0 + 1, w), rng.uniform(y0 + 1, h))
        assert mass_inside_region_sinkfree(g, box, (w, h), []) == pytest.approx(
            mass_inside_region(g, box, (w, h)), abs=1e-12)
        assert region_area_fraction_sinkfree(g.shape, box, (w, h), []) == pytest.approx(
            region_area_fraction(box, (w, h)), abs=1e-12)


def test_sinkfree_removes_mass_and_area():
    # Sink at (0, 3) holds half the mass; the other 15 cells share the rest. The
    # region is the left half (8 cells) and does not touch the sink.
    g = np.full((4, 4), 0.5 / 15)
    g[0, 3] = 0.5
    box, size = (0.0, 0.0, 600.0, 900.0), (1200, 900)
    assert mass_inside_region(g, box, size) == pytest.approx(8 / 30)
    assert region_area_fraction(box, size) == pytest.approx(0.5)
    # Without the sink, uniform attention is scored as uniform: mass equals null.
    assert mass_inside_region_sinkfree(g, box, size, [(0, 3)]) == pytest.approx(8 / 15)
    assert region_area_fraction_sinkfree(g.shape, box, size, [(0, 3)]) == pytest.approx(8 / 15)


def test_a_sink_inside_the_region_leaves_the_region_too():
    g = np.full((4, 4), 1.0)
    g[0, 0] = 100.0                                  # sink inside the region
    box, size = (0.0, 0.0, 600.0, 450.0), (1200, 900)  # top-left quarter: 4 cells
    assert mass_inside_region_sinkfree(g, box, size, [(0, 0)]) == pytest.approx(3 / 15)
    assert region_area_fraction_sinkfree(g.shape, box, size, [(0, 0)]) == pytest.approx(3 / 15)
