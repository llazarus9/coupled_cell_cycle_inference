# Coupled Cell Cycle Inference

Code to infer frequencies and coupling using time series data from a growing network of cell-cycle oscillators.

This code accompanies the manuscript:
"Inference of cell cycle coupling in a growing network of oscillators"
Authors: Grace McLaughlin, Amy S. Gladfelter, Timothy Elston, Lauren Lazarus, and Maria-Veronica Ciocanel

## Overview

Main example file: 

The files:

+ **cell_cycle_model.py**
+ extracted_params.py
+ run_model.ipynb
+ data_generation.py -- function generate_data

are provided to simulate the growing cell-cycle model of dividing nuclei. The notebook run_model.ipynb is for viewing/plotting, while the generate_data function is provided for an easy transition to the inference procedure.

The files:

+ **learn_kuramoto_class_cell_cycle.py**
+ baseline_learn.py -- function learn_from_data
+ **single_model_infer.ipynb**
+ **pickle_singleplot.ipynb**

implement the inference method and display the results in comparison to the original network data.

The files:

+ sweep_single_params.py
+ summary_pickle.py
+ summary_plots.ipynb

are set up to run, process, and display results from parameter sweeps -- multiple example networks from multiple values of network parameters -- as detailed in the paper.

## Requirements

The included Python code is expected to work with the following requirements:

tensorflow>=2.13,<2.16
numpy<2
scipy
matplotlib
pandas<2.2
scikit-learn

It was tested specifically with these versions:

tensorflow=2.15.1
numpy=1.26.4
scipy=1.17.1
matplotlib=3.10.9
pandas=2.1.4
scikit-learn=1.9.0 or 1.8.0

Some code is provided as Jupyter Notebooks (.ipynb) for easy viewing and plotting of results.

