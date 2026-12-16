"""
generate_data function:
    sets up and runs cell_cycle_model.solve using standard and defined parameters
    (optional) saves a pickle of the generated data
    Inputs: start_N, N, K, omega_mean, omega_std, noise_diff, coupling_function, 
        num_forward, dt, network, save_pkl
    Outputs: everything, [pickle_filename]
"""

import learn_kuramoto_class_cell_cycle as lk
import cell_cycle_model

import numpy as np
from numpy.random import normal
import pickle
import importlib as imp

imp.reload(lk)

import warnings
warnings.filterwarnings("ignore")


##############################################################################

def generate_data(start_N = 10, N = 50, K = 0.1,
                  omega_mean = 1, omega_std = 0.3,
                  noise_diff = 0.0,
                  coupling_function = lambda x: np.sin(x),
                  dt = 0.01, network = 0,
                  save_pkl = True):
    
##############################################################################
        
    parameters = {
        'dt': dt,
        'theta0': np.concatenate((np.random.uniform(0, 2*np.pi, size=start_N), 
                              np.zeros(N-start_N))),     # initial conditions
        'omega': abs(normal(omega_mean, omega_std, N)),  # natural frequencies
        'K': K,                 # coupling constant
        'D': noise_diff,        # diffusivity of noise added to solution each time pt
    }
      
##############################################################################
    
    theta, t, order_all, A_all = cell_cycle_model.solve(start_N, N, parameters, coupling_function)

    old_enough = np.ones(N)
    
    order_flat = [n for e in order_all for n in e]
    for j in np.arange(N):
        temp = np.count_nonzero(order_flat == j)
        if temp < 2:
            old_enough[j] = 0

    t = t[:,np.newaxis]
    deriv, phases = lk.central_diff(t, theta, inactive=True, with_filter=False,
                                    return_phases=True)
    
    everything = [start_N, N, omega_std, parameters, phases, A_all, deriv, old_enough, t, order_all]
        
    if save_pkl:
        pickle_filename = f'synth_data_pickle/K_{K}_wstd_{omega_std}_network_{network}.pkl'
        with open(pickle_filename, 'wb') as h:
            pickle.dump(everything, h, protocol=pickle.HIGHEST_PROTOCOL)
        return everything, pickle_filename

    else:
        return everything

