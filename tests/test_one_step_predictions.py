"""One-step predictions match the predictions from enumerating every hidden path."""
from itertools import product

import numpy as np
import pytest

from helpers import IS_COMPILED
from pyBKT.fit import predict_onestep


def enumerated_state_predictions(data, model):
    """P(state at each step | the answers before it), from every hidden path, with no forward pass."""
    predictions = np.zeros((2, data["data"].shape[1]))
    for start, length in zip(data["starts"], data["lengths"]):
        first = int(start) - 1
        for step in range(int(length)):
            weights = np.zeros(2)
            for states in product((0, 1), repeat=step + 1):
                weight = model["prior"] if states[0] else 1 - model["prior"]
                for t in range(step):
                    for subpart, answer in enumerate(data["data"][:, first + t]):
                        if answer:
                            correct = 1 - model["slips"][subpart] if states[t] else model["guesses"][subpart]
                            emission = correct if answer == 2 else 1 - correct
                            # pyBKT leaves out an emission probability of exactly zero, in fitting and here.
                            weight *= emission if emission != 0 else 1
                    resource = data["resources"][first + t] - 1
                    known_next = 1 - model["forgets"][resource] if states[t] else model["learns"][resource]
                    weight *= known_next if states[t + 1] else 1 - known_next
                weights[states[-1]] += weight
            predictions[:, first + step] = weights / weights.sum()
    return predictions


def random_case(seed):
    """A random model and answers with 3 guess/slip classes, 2 resources and sequences of 1 to 8 answers."""
    rng = np.random.default_rng(seed)
    model = {
        "prior": float(rng.uniform(0.1, 0.9)),
        "learns": rng.uniform(0.01, 0.3, 2),
        "forgets": rng.uniform(0.01, 0.3, 2),
        "guesses": rng.uniform(0.1, 0.4, 3),
        "slips": rng.uniform(0.1, 0.4, 3),
    }
    lengths = np.array([1, 2, 5, 3, 8], dtype=np.int64)
    columns = int(lengths.sum())
    data = {
        "data": rng.integers(0, 3, (3, columns), dtype=np.int32),
        "resources": rng.integers(1, 3, columns, dtype=np.int64),
        "starts": np.r_[1, 1 + np.cumsum(lengths)[:-1]].astype(np.int64),
        "lengths": lengths,
        "gs_classes": rng.integers(0, 3, columns, dtype=np.int64),
    }
    return model, data


@pytest.mark.parametrize("seed", range(8))
def test_predictions_match_path_enumeration(seed):
    model, data = random_case(seed)

    correct, states = predict_onestep.run(model, data, parallel=False)

    expected_states = enumerated_state_predictions(data, model)
    np.testing.assert_allclose(states, expected_states, rtol=1e-12, atol=1e-12)
    guesses, slips = model["guesses"][data["gs_classes"]], model["slips"][data["gs_classes"]]
    expected_correct = guesses * expected_states[0] + (1 - slips) * expected_states[1]
    np.testing.assert_allclose(correct, expected_correct, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("zeroed", ["guesses", "slips"])
def test_predictions_leave_out_zero_emission_probabilities(zeroed):
    model, data = random_case(0)
    model[zeroed][:] = 0.0

    _, states = predict_onestep.run(model, data, parallel=False)

    np.testing.assert_allclose(states, enumerated_state_predictions(data, model), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not IS_COMPILED, reason="the pure Python build predicts on one process")
@pytest.mark.parametrize("seed", range(8))
def test_parallel_predictions_equal_serial_predictions(seed):
    model, data = random_case(seed)

    serial_correct, serial_states = predict_onestep.run(model, data, parallel=False)
    parallel_correct, parallel_states = predict_onestep.run(model, data, parallel=True)

    np.testing.assert_array_equal(parallel_states, serial_states)
    np.testing.assert_array_equal(parallel_correct, serial_correct)
