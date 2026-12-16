""" order parameter and local coherence metric """

import numpy as np

def order_parameter(phases):
    r = abs(sum(complex(np.cos(j),np.sin(j)) for j in phases)/len(phases))
    return r


def local_coherence(t, theta, loc_coh, order_all_t):
    '''
    takes in the full solution matrix

    calculates order parameter in a sliding local window

    returns matrix of local order parameters (number of nearest neighbors to
    include on each side set by loc_coh):
        - for_plot is padded with zeros for plotting purposes
        - avg_loc_coherence gives the average local coherence at each time point 
          (is nan when number of oscillators is less than window size)
    '''
    window = 2*loc_coh + 1   # loc_coh neighbors on each side, plus the center

    for_plot = np.zeros(np.shape(theta))
    avg_loc_coherence = np.full(len(t), np.nan)

    for i in np.arange(len(t)):
        # phases of the oscillators alive at time i, in spatial order along the line
        spatial_order = np.asarray(order_all_t[i], dtype=int)
        re_ordered = theta[i][spatial_order]

        if len(re_ordered) < window:
            continue

        # a window centered on m needs loc_coh neighbors on each side, so the
        # centers run from loc_coh through len(re_ordered)-loc_coh-1
        centers = np.arange(loc_coh, len(re_ordered) - loc_coh)

        for m in centers:
            neighbors = re_ordered[m-loc_coh : m+loc_coh+1]
            for_plot[i, m] = order_parameter(neighbors)

        avg_loc_coherence[i] = np.mean(for_plot[i, centers])

    return for_plot, avg_loc_coherence
