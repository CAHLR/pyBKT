#########################################
# predict_onestep.py                    #
# predict_onestep                       #
#                                       #
# @author Anirudhan Badrinath           #
# @author Christian Garay               #
# Last edited: 20 March 2020            #
#########################################

import numpy as np

# Returns T predicted probabilities of a correct answer, one per column of data, and the
# 2 x T state predictions.
# parallel is accepted so both builds take the same arguments; this one predicts on one process.
def run(model, data, parallel = True):

    state_predictions = predict_onestep_states(data, model)
    gs_classes = data['gs_classes']
    correct_predictions = np.asarray(model["guesses"])[gs_classes] * state_predictions[0] + (1 - np.asarray(model["slips"]))[gs_classes] * state_predictions[1]
    return (correct_predictions, state_predictions)

def predict_onestep_states(data, model):
    alldata, allresources, starts, lengths, learns, forgets, guesses, slips, prior = \
            data["data"], data["resources"], data["starts"], data["lengths"], \
            model["learns"], model["forgets"], model["guesses"], model["slips"], \
            model["prior"]
    bigT, num_subparts, num_sequences, num_resources = \
            len(alldata[0]), len(alldata), len(starts), len(learns)

    initial_distn = np.array([1 - prior, prior])

    As = np.empty((2, 2 * num_resources))
    interleave(As[0], 1 - learns, forgets)
    interleave(As[1], learns, 1 - forgets)

    Bn = np.empty((2, 2 * num_subparts))
    interleave(Bn[0], 1 - guesses, guesses)
    interleave(Bn[1], slips, 1 - slips)

    # outputs
    all_predictions = np.empty((2 * bigT, ))
    for sequence_index in range(num_sequences):
        sequence_start = starts[sequence_index] - 1
        T = lengths[sequence_index]
        predictions = all_predictions[2 * sequence_start: 2 * (sequence_start + T)].reshape((2, T), order = 'F')

        # The forward pass of EM_fit.inner, statement for statement, including its skip of zero emission
        # factors. Its product of a transition block and a forward message is the prediction itself.
        predictions[:, 0] = initial_distn
        for t in range(T - 1):
            likelihood = np.ones(2)
            for n in range(num_subparts):
                data_temp = alldata[n][sequence_start + t]
                if data_temp:
                    sl = Bn[:, 2 * n + int(data_temp == 2)]
                    likelihood *= np.where(sl == 0, 1, sl)
            alpha = predictions[:, t] * likelihood
            alpha /= np.sum(alpha)
            resources_temp = allresources[sequence_start+t]
            k = 2 * (resources_temp - 1)
            predictions[:, t + 1] = As[0: 2, k: k + 2].dot(alpha)

    return all_predictions.reshape((2, bigT), order = 'F')

def interleave(m, v1, v2):
        m[0::2], m[1::2] = v1, v2
