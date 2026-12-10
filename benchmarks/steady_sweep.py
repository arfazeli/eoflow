"""Time synchronized Williams–Otto steady solves over a feed B sweep (SPEC § 4.6)."""

import platform
from statistics import median
from time import perf_counter

import jax
import numpy as np

from benchmarks import williams_otto as wo
from eoflow import Flowsheet, prepare_steady, solve_steady
from tests.test_williams_otto import reference


def main():
    print(f"{platform.platform()}, JAX {jax.__version__}, {jax.devices()[0].device_kind}")
    plant = Flowsheet(*wo.flowsheet(*wo.X_OPT), wo.h_unit)
    prepared = prepare_steady(plant)
    one_shot_times, prepared_times = [], []
    max_difference = max_reference_error = 0.0
    for pct in range(11):
        x = (*wo.X_OPT[:4], wo.X_OPT[4] * (1 + pct / 100))
        streams, units, specs = wo.flowsheet(*x)
        jax.block_until_ready(streams)
        feeds = {"FB": streams["FB"]}

        start = perf_counter()
        direct, _, direct_info = jax.block_until_ready(
            solve_steady(streams, units, specs, wo.h_unit)
        )
        one_shot_times.append(perf_counter() - start)
        start = perf_counter()
        reused, _, reused_info = jax.block_until_ready(prepared(feeds, guess=streams))
        prepared_times.append(perf_counter() - start)

        assert direct_info.converged and reused_info.converged, f"FB +{pct}% did not converge"
        for name, stream in direct.items():
            difference = np.max(np.abs(np.asarray(reused[name].n) - np.asarray(stream.n)))
            assert difference < 1e-9, f"FB +{pct}% stream {name}: {difference:.2e}"
            max_difference = max(max_difference, difference)
        target = reference(x)
        error = max(np.max(np.abs(np.asarray(s["eff"].n) - target)) for s in (direct, reused))
        error /= np.max(np.abs(target))
        assert error < 1e-10, f"FB +{pct}% effluent vs SciPy: {error:.2e}"
        max_reference_error = max(max_reference_error, error)

    for name, times in (("one-shot", one_shot_times), ("prepared", prepared_times)):
        print(
            f"{name}: first {1000 * times[0]:.3f} ms, median of next ten {1000 * median(times[1:]):.3f} ms"
        )
    print(f"Max component-flow difference vs one-shot {max_difference:.2e} klb/h")
    print(f"Max relative effluent error vs SciPy {max_reference_error:.2e}")


if __name__ == "__main__":
    main()
