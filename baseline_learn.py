# -*- coding: utf-8 -*-
"""
learn_from_data function:
    sets up and runs network inference my_model.learn using standard and defined parameters
    Inputs: my_data, N, old_enough, n_epochs, batch_size, num_attempts, n_coefficients, method
    Outputs: my_model, predw, pred_K, FC_weights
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

def learn_from_data(my_data, N, old_enough, 
                    n_epochs = 1000, batch_size = 50,
                    num_attempts = 1, 
                    n_coefficients = 5, # fourier harmonics
                    method = 'euler',
                    use_bias = False):

    learning_params = {'learning_rate': 0.005,
                       'n_epochs': n_epochs,
                       'batch_size': batch_size,
                       'num_osc': N,
                       'n_coeffs': n_coefficients,
                       'reg': 0.0001,
                       'prediction_method': method,
                       'n_attempts': num_attempts,
                       }

    my_model = lk.LearnModel(learning_params)

    init_K = 1
    init_freqs = None
    init_weights = None

    learn_K = True
    learn_weights = True
    learn_freqs = True

    predw, pred_K, FC_weights = my_model.learn(my_data, old_enough, init_K, learn_K, 
                                                init_freqs, learn_freqs, init_weights, learn_weights,
                                                use_bias)
    
    return my_model, predw, pred_K, FC_weights

