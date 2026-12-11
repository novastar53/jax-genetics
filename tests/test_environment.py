from io import BytesIO

import jax
import jax.numpy as jnp
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from jax_genetics import (
    computational_genomics,
    foundations,
    population_genetics,
    statistical_genetics,
)


def test_course_package_exposes_all_phases():
    phases = (
        foundations,
        population_genetics,
        statistical_genetics,
        computational_genomics,
    )
    assert all(phase.__package__.startswith("jax_genetics.") for phase in phases)


def test_jax_random_key_is_reproducible():
    key = jax.random.key(0)
    first = jax.random.uniform(key, shape=(4,))
    second = jax.random.uniform(key, shape=(4,))

    assert first.shape == (4,)
    assert bool(jnp.array_equal(first, second))


def test_matplotlib_renders_without_a_display():
    figure = Figure()
    FigureCanvasAgg(figure)
    figure.subplots().plot([0, 1], [0, 1])

    output = BytesIO()
    figure.savefig(output, format="png")

    assert output.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
