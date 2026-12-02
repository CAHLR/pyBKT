"""With parallel set, the C++ E-step and prediction run on one thread for small inputs, and large inputs match serial results."""
import numpy as np
import pytest

from helpers import IS_COMPILED

pytestmark = pytest.mark.skipif(not IS_COMPILED, reason="the pure Python build has no threads")

# min_parallel_answers in E_step.cpp and predict_onestep_states.cpp is 5,000.
SMALL_ANSWERS = 4_000
LARGE_ANSWERS = 200_000


def random_case(answer_count, seed=0):
    """A random model and answers with 3 guess/slip classes, 2 resources and sequences of 1 to 40 answers."""
    rng = np.random.default_rng(seed)
    model = {
        "prior": float(rng.uniform(0.1, 0.9)),
        "learns": rng.uniform(0.01, 0.3, 2),
        "forgets": rng.uniform(0.01, 0.3, 2),
        "guesses": rng.uniform(0.1, 0.4, 3),
        "slips": rng.uniform(0.1, 0.4, 3),
    }
    lengths = rng.integers(1, 41, answer_count)
    lengths = lengths[np.cumsum(lengths) <= answer_count].astype(np.int64)
    columns = int(lengths.sum())
    data = {
        "data": rng.integers(0, 3, (3, columns), dtype=np.int32),
        "resources": rng.integers(1, 3, columns, dtype=np.int64),
        "starts": np.r_[1, 1 + np.cumsum(lengths)[:-1]].astype(np.int64),
        "lengths": lengths,
        "gs_classes": rng.integers(0, 3, columns, dtype=np.int64),
    }
    return model, data


def e_step(data, model, is_parallel):
    from pyBKT.fit import E_step

    return E_step.run(data, model, 1, int(is_parallel), {})


def test_small_parallel_e_step_matches_serial_bit_for_bit():
    # Threads sum their counts in a different order than one thread does, so the bits match only on one thread.
    model, data = random_case(SMALL_ANSWERS)

    serial = e_step(data, model, False)
    parallel = e_step(data, model, True)

    for key, value in serial.items():
        np.testing.assert_array_equal(parallel[key], value, err_msg=key)


def test_large_parallel_e_step_matches_serial():
    model, data = random_case(LARGE_ANSWERS)

    serial = e_step(data, model, False)
    parallel = e_step(data, model, True)

    for key, value in serial.items():
        np.testing.assert_allclose(parallel[key], value, rtol=1e-12, err_msg=key)


def test_large_parallel_predictions_match_serial_bit_for_bit():
    from pyBKT.fit import predict_onestep

    model, data = random_case(LARGE_ANSWERS)

    serial_correct, serial_states = predict_onestep.run(model, data, parallel=False)
    parallel_correct, parallel_states = predict_onestep.run(model, data, parallel=True)

    np.testing.assert_array_equal(parallel_states, serial_states)
    np.testing.assert_array_equal(parallel_correct, serial_correct)
