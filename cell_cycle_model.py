'''
This file contains the primary function:
    theta, t, order_all_t, A_all_t = solve(start_N, N, parameters, coupling_function)
and all supporting functions to simulate the time series for the growing cell cycle model.
'''

import numpy as np

def make_new_eqns(N, order, period_complete):
    '''
    if any oscillator completed a period, removes that oscillator and adds two
    new ones by updating:

    order:      if order was [1,2] and oscillator 2 completed a period,
                order would become [1,3,4]
    A:          the adjacency matrix is updated based on the new values in
                order
    which_eqns: for the example above, which_eqns would go from
                [0,1,1,0,0,0,0,...N] to [0,1,0,1,1,0,0,...N]
    '''
    
    for i in np.nonzero(period_complete)[0]: # for each dividing oscillator:
        idx = np.argwhere(order==i)[0][0] # dividing oscillator index in order
        ## replace dividing oscillator with two new ones:
        order[idx] = np.max(order)+1 #[1,2] -> [1,3]
        order = np.insert(order, idx+1, np.max(order)+1) # [1,3] -> [1,3,4]
    
    ## remake adjacency matrix (NN coupling) and which_eqns based on updated order:
    A = np.zeros((N, N))
    which_eqns = np.zeros(N)
    if np.max(order) < N:
        ###########################
        for i in np.arange(len(order)-1):
            A[int(order[i]), int(order[i+1])] = 1
            A[int(order[i+1]), int(order[i])] = 1
        ####################
        for i in order:
            which_eqns[int(i)] = 1
        end_simulation = False
    else:
        end_simulation = True
    
    return A, which_eqns, order, end_simulation


def check_period_complete(which_eqns, A, order, k, theta, N, end_simulation):
    '''
    if oscillator i finished a period, period_complete[i] is set to 1
    '''

    period_complete = theta[k+1] >= 2*np.pi
    if any(period_complete) == 1:
        A, which_eqns, order, end_simulation = make_new_eqns(N, order, period_complete)

    return order, A, which_eqns, end_simulation, theta
            

def white_noise_array(N, parameters):
    '''
    Euler-Maruyama method
    white noise array to be added to solution at each time point (length N)
    '''

    D = parameters['D']
    dt = parameters['dt']

    noise = np.sqrt(2*D*dt)*np.random.normal(0, 1, size=N)

    return noise


def coupling_fn(phase_diffs, coupling_function):

    y = coupling_function(phase_diffs)
    return y


def d_theta_dt(A, k, theta, parameters, coupling_function):
        '''
        rhs of kuramoto ode
        '''

        theta_k = np.reshape(theta[k], (1,-1))
        omega = parameters['omega']
        K = parameters['K']
        
        phase_diffs = theta_k - theta_k.T

        coupling_matrix = coupling_fn(phase_diffs, coupling_function)
        coupling_sum = np.sum(K * A * coupling_matrix, axis=1)
        
        d_theta_dt = omega + coupling_sum.T

        return d_theta_dt


def forward_euler(which_eqns, A, k, theta, N, parameters, coupling_function):
    '''
    Forward euler with white noise
    '''

    dt = parameters['dt']
    
    theta_current = (theta[k] + 
                     dt * d_theta_dt(A, k, theta, parameters, coupling_function) + 
                     white_noise_array(N, parameters))
    
    return theta_current*which_eqns


def setup(start_N, N):
    '''
    Sets up order, A, which_eqns, K_pairs
    '''

    order = np.arange(start_N)
    
    A = np.zeros((N, N))
    for i in np.arange(len(order)-1): ## NN coupling
        A[int(order[i]), int(order[i+1])] = 1
        A[int(order[i+1]), int(order[i])] = 1
    
    which_eqns = np.zeros(N)
    for i in order:
        which_eqns[int(i)] = 1

    return order, A, which_eqns


def solve(start_N, N, parameters, coupling_function):
    '''
    Solve d_theta/dt=f(theta,t), theta(0)=theta0, 
    until the Nth oscillator comes into existence
    '''
    
    n = 10000 ## number of timesteps: set larger than needed, end condition is N, 
              ## this dimension will be truncated at end of simulation
        
    order, A, which_eqns = setup(start_N, N)
    #####################
    dt = parameters['dt']
    t = np.zeros(n+1)
    theta = np.zeros((n+1, N))
    theta[0] = parameters['theta0']
    ###############
    order_all_t = [order.copy()]
    A_all_t = [A.copy()]
    end_simulation = False
    
    for k in np.arange(n):
        t[k+1] = t[k] + dt
        theta[k+1] = forward_euler(which_eqns, A, k, theta, N, parameters, coupling_function)
        ###############################
        order, A, which_eqns, end_simulation, theta = check_period_complete(which_eqns, A, order, k, 
                                                                            theta, N, end_simulation)
        ##################
        if end_simulation:
            break
        order_all_t.append(order.copy())
        A_all_t.append(A.copy())

    return (theta[0:k+1], t[0:k+1], order_all_t, A_all_t)
    