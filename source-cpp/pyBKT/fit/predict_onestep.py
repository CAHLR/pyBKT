import numpy as np
from pyBKT.fit import predict_onestep_states

# Returns T predicted probabilities of a correct answer, one per column of data, and the
# 2 x T state predictions.
def run(model, data, parallel = True):

    state_predictions = predict_onestep_states.run(data, model, int(parallel))
    gs_classes = data['gs_classes']
    correct_predictions = np.asarray(model["guesses"])[gs_classes] * state_predictions[0] + (1 - np.asarray(model["slips"]))[gs_classes] * state_predictions[1]
    return (correct_predictions, state_predictions)

