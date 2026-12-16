"""
This file can be used to run sweeps of multiple networks per parameter value, 
looping over values of a network parameter while the other parameters are held constant.

In the LOOP PARAMETER section, uncomment the code for the loop that you want to run.
This file requires the folders synth_data_pickle/ and output_usea0/ for storage of outputs.
"""

import learn_kuramoto_class_cell_cycle as lk
import cell_cycle_model
from data_generation import generate_data
from baseline_learn import learn_from_data

import numpy as np
import importlib as imp
from numpy.random import uniform, normal, seed, random
import pickle
import time
from datetime import date

imp.reload(lk)

import warnings
warnings.filterwarnings("ignore")

today = date.today()

####################################
# NETWORK SETUP

# start_N = 10
N = 50              # end condition when division=True

# K = 0.1           # coupling strength scaling

# omega_mean = 1
# omega_std = 0.3   # variability of oscillator frequencies

# dt = 0.01

network_num = 30

coupling_function = lambda x: np.sin(x)
# coup_fn_str = 'np.sin(x)'       # define string for filename

####################################
# LEARN SETUP

n_epochs = 1000

####################################

# LOOP PARAMETER

loop = 'K'
loop_vals = [0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5]

# loop = 'omega_std'
# loop_vals = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 1.5, 2, 2.5, 3]

# loop = 'noise'
# loop_vals = [0, 10**(-5), 10**(-4), 10**(-3), 10**(-2), 10**(-1), 1]

# def piecewise_fn(x):
#     conds = [x <= -np.pi, (-np.pi < x) & (x <= 0), (0 < x) & (x <= np.pi), np.pi < x ]
#     vals = [lambda x: np.sin(x), lambda x: 0*x, lambda x: np.sin(x), lambda x: 0*x]
#     return np.piecewise(x, conds, vals)

# loop = 'coupling'
# loop_vals = [lambda x: np.sin(x), 
#              lambda x: -np.sin(x),
#              lambda x: 0*x,
#              lambda x: piecewise_fn(x)]
# fn_names = ['sine', 'negative-sine', 'zero', 'piecewise']

for i, val in enumerate(loop_vals):
    
     for network in np.arange(network_num):
     ####################################
          start = time.time()

          if loop == 'coupling':
               coupling_function = val
               data_everything = generate_data(K = K, omega_std = omega_std, 
                                             coupling_function = coupling_function, save_pkl = False)
               pickle_filename = f'synth_data_pickle/data_{loop}_{fn_names[i]}_network_{network}_date_{today}.pkl'
               pickle_filename2 = f'output_usea0/output_{loop}_{fn_names[i]}_network_{network}_date_{today}.pkl'
          else:
               if loop == 'K':
                    K = val
                    data_everything = generate_data(K = K, save_pkl = False)
               elif loop == 'omega_std':
                    omega_std = val
                    data_everything = generate_data(omega_std = omega_std, save_pkl = False)
               elif loop == 'noise':
                    noise_diff = val
                    data_everything = generate_data(noise_diff = noise_diff, save_pkl = False)
               pickle_filename = f'synth_data_pickle/data_{loop}_{val}_network_{network}_date_{today}.pkl'
               pickle_filename2 = f'output_usea0/output_{loop}_{val}_network_{network}_date_{today}.pkl'

          with open(pickle_filename, 'wb') as h:
               pickle.dump(data_everything, h, protocol=pickle.HIGHEST_PROTOCOL)

          # data_everything = [start_N, N, omega_std, ...]
          [parameters, all_phases, all_A, all_deriv, old_enough] = data_everything[3:8]
        
          my_data = lk.NetworkData(all_phases, all_A, vel = all_deriv)
          my_data.gen_training_test_data()
          my_data.find_neighbors()
        
          ####################################
          
          my_model, predw, pred_K, FC_weights = learn_from_data(my_data, N, old_enough, n_epochs=n_epochs, method='rk2')

          ####################################
          
          f_res, w_res, c, adj_vals = my_model.evaluate_w_kf_bias(old_enough, my_data.neighbors, 
                                                  predw, parameters['omega'], pred_K, K, 
                                                  FC_weights, coupling_function, use_a0=True,
                                                  print_results=True, show_plots=False) #####
        
          ####################################
          end = time.time()
          length = end - start

          model_everything = [my_model, predw, pred_K, FC_weights, f_res, w_res, c, adj_vals, length]

          with open(pickle_filename2, 'wb') as h:
               pickle.dump(model_everything, h, protocol=pickle.HIGHEST_PROTOCOL)
            
