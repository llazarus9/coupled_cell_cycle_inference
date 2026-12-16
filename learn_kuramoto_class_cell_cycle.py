"""
Creates classes NetworkData and LearnModel with relevant class methods.
Creates additional functions for central differencing (pre-processing) and evaluating the model.
"""

import numpy as np
from scipy import optimize
import matplotlib.pyplot as plt
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import pandas as pd
import warnings
import scipy.signal as sp
import sys

class NetworkData():
    def __init__(self, phase, all_A, vel=None, t=None, dt=None):
        '''
        input:  phase (# timesteps x # oscillators), 
                all_A (adjacency matrix at each timestep)
        '''

        self.phase = phase
        self.num_oscs = phase.shape[1]
        self.n_timestep = phase.shape[0]
        self.all_A = np.array(all_A)

        if (t is None) and (dt is None) and (vel is None):
            sys.exit('Require vel, t, or dt for velocity computation.')

        elif (vel is not None):
            self.vel = vel

        else:
            if (t is not None):
                self.t = t
            else:
                self.t = [(0+i*dt) for i in range(self.n_timestep)]

            # call central_diff prior to initialization if other options desired
            self.vel = central_diff(self.t, self.phase, inactive=False, with_filter=False)

        if dt is None:
            if t is None:
                self.dt = 0.1       # default if no time info given
            else:
                self.dt = t[1]-t[0] # assumed constant


    def gen_diffs(self):
        '''
        Constructs array (#timesteps x #oscs x #oscs) of phase differences 
        (theta_i - theta_j) calculated at each timestep of the simulation.
        '''

        finaldiffmat = np.zeros(shape=(self.n_timestep,self.num_oscs,self.num_oscs))

        for index in range(self.n_timestep):
            row = self.phase[index,:]
            rowvec = np.array(row,ndmin=2)
            colvec = np.transpose(rowvec)
            diffmat = -(rowvec-colvec)
            finaldiffmat[index,:,:] = diffmat

        self.diffs = finaldiffmat

    def find_neighbors(self):
        '''
        Constructs vector with number of connections for each oscillator
        2 = interior osc; 1 = end of a branch
        '''

        conn_mat = np.sum(self.all_A, axis=2)

        conn_vec = []
        for osc in np.arange(np.shape(conn_mat)[1]):
            alive = np.nonzero(conn_mat.T[osc])
            if np.shape(alive[0])[0] == 0:
                conn_vec.append(0)
            else:
                alive_ind = alive[0][0]
                conn_vec.append(conn_mat.T[osc][alive_ind])
        
        self.neighbors = np.array(conn_vec)

    def gen_training_test_data(self,frac=0.8):
        '''
        Generates random permutation of the timestep data. Designates "frac" 
        of this as training data and the remaining proportion as test data.

        Parameters
        ----------
        frac : TYPE, optional
            Proportion of data to use as training data. The default is 0.8.

        '''
        if not hasattr(self,'diffs'):
            self.gen_diffs()

        inds = np.random.permutation(self.n_timestep)
        stop = int(np.ceil(frac*self.n_timestep))
        traininds = inds[:stop]
        testinds = inds[stop:]

        self.diff_train = add_dim(self.diffs[traininds,:,:])
        self.phase_train = self.phase[traininds,:]
        self.vel_train = self.vel[traininds,:]
        self.all_A_train = self.all_A[traininds,:]

        self.diff_test = add_dim(self.diffs[testinds,:,:])
        self.phase_test = self.phase[testinds,:]
        self.vel_test = self.vel[testinds,:]
        self.all_A_test = self.all_A[testinds,:]


    def shuffle_batch(self,batch_size):
        '''
        Generates random permutation of the training data and splits it into batches.
        Yields one batch at a time until done with the training dataset.
        '''

        rnd_idx = np.random.permutation(len(self.phase_train))
        n_batches = len(self.phase_train) // batch_size

        for batch_idx in np.array_split(rnd_idx, n_batches):
            diff_batch = self.diff_train[batch_idx]
            phase_batch = self.phase_train[batch_idx]
            vel_batch = self.vel_train[batch_idx]
            all_A_batch = self.all_A_train[batch_idx]

            yield diff_batch, phase_batch, vel_batch, all_A_batch

class LearnModel():
    def __init__(self,learning_params):

        for key, value in learning_params.items():
            setattr(self, key, value)

    def learn(self, data, old_enough, init_K=None, learn_K=True, init_freqs=None, learn_freqs=True, 
                init_weights=None, learn_weights=True, use_bias=False):
        
        self.use_bias = use_bias

        best_error_val = float("inf")
        for att in range(self.n_attempts):      # default 1 attempt
            omega, K, error_val, error_train, FC_weights = \
            self.learn_once(data, old_enough, init_K, learn_K, init_freqs, learn_freqs, init_weights, learn_weights)

            if error_val < best_error_val:      # store the best outputs
                self.omega = omega
                self.K = K
                self.error_val = error_val
                self.error_train = error_train
                best_error_val = error_val
                self.FC_weights = FC_weights

        return self.omega, self.K, self.FC_weights
    
    def learn_once(self, data, old_enough, init_K, learn_K, init_freqs, learn_freqs, init_weights, learn_weights):

        # contruct model
        tf.reset_default_graph()
        tf.set_random_seed(0)
        # initialize placeholders for inputs
        X1 = tf.placeholder(dtype=tf.float32, shape=(None,self.num_osc,self.num_osc,1), name="X1")
        X2 = tf.placeholder(dtype=tf.float32, shape=(None,self.num_osc), name="X2")
        y = tf.placeholder(dtype=tf.float32, shape=(None,self.num_osc), name="y")
        A = tf.placeholder(dtype=tf.float32, shape=(None,self.num_osc,self.num_osc), name="A")
        
        # default initializations if a specific starting point is not chosen
        if init_freqs is None:
            init_freqs = tf.abs(tf.random.normal((1,self.num_osc), mean=0, stddev=1/self.num_osc, dtype=tf.float32))
        if init_weights is None:
            init_weights = np.zeros((1,1,2*self.n_coeffs,1))
        if init_K is None:
            init_K = tf.random_normal(shape=(1,), mean=1, stddev=1/self.num_osc, dtype=tf.float32)
        
        # trainable variables include omega, K, and the convolutional NN in single_network
        omega = tf.Variable(init_freqs, name='omega', dtype=tf.float32, trainable=learn_freqs)
        K = tf.Variable(init_K, name='K', dtype=tf.float32, trainable=learn_K)

        # compute phase velocities (preliminary / Euler's method)
        v = self.get_vel(omega, K, X1, A, init_weights, learn_weights)

        # compute predicted phase velocities
        if self.prediction_method=='rk2':
            k1=v
            k2=self.get_vel(omega,K,self.get_diff_tensor(X2+data.dt*k1/2.0),A, init_weights, learn_weights)[0]
            velpred=k2
        elif self.prediction_method=='rk4':
            k1=v
            k2=self.get_vel(omega,K,self.get_diff_tensor(X2+data.dt*k1/2.0),A, init_weights, learn_weights)[0]
            k3=self.get_vel(omega,K,self.get_diff_tensor(X2+data.dt*k2/2.0),A, init_weights, learn_weights)[0]
            k4=self.get_vel(omega,K,self.get_diff_tensor(X2+data.dt*k3),A, init_weights, learn_weights)[0]
            velpred=1/6.0*k1+1/3.0*k2+1/3.0*k3+1/6.0*k4
        elif self.prediction_method=='euler':
            velpred=v
        else:
            print('Invalid prediction method. Using default of Euler.')
            velpred=v

        ## compute regularization terms for neural network weights
        l2_loss = tf.losses.get_regularization_loss()

        ## loss function computation - includes regularization for small Fourier terms & positive frequencies
        with tf.name_scope("loss"):
            loss = self.loss_sse(old_enough, velpred, y, A, omega, pos_omega=True) + l2_loss

        ## initialize optimizer (use Adam)
        with tf.name_scope("train"):
            optimizer = tf.train.AdamOptimizer(learning_rate=self.learning_rate,
                                                beta1=0.9,beta2=0.999)
            training_op = optimizer.minimize(loss)

        ## compute error to be displayed - no regularization terms
        with tf.name_scope("eval"):
            error = self.loss_sse(old_enough, velpred, y, A, omega)

        init = tf.global_variables_initializer()

        ## initialize variables and optimize variables
        with tf.Session() as sess:
            init.run()

            ## loop for batch gradient descent
            for epoch in range(self.n_epochs):
                for X1_batch, X2_batch, y_batch, all_A_batch in data.shuffle_batch(self.batch_size):                    
                    sess.run(training_op, feed_dict={X1: X1_batch, X2: X2_batch, y: y_batch,
                                                      A: all_A_batch})

                error_batch = error.eval(feed_dict={X1: X1_batch, X2: X2_batch, y: y_batch,
                                                      A: all_A_batch})

                error_val = error.eval(feed_dict={X1: data.diff_test, X2: data.phase_test,
                                                  y: data.vel_test, A: data.all_A_test})

                if epoch % 20==0:
                    print('',end='\n')
                    print("Epoch:",epoch, "Batch error:", error_batch, "Val error:", error_val,end='')
                else:
                    print('.',end='')

            print('',end='\n')
            
            error_train = error.eval(feed_dict={X1: data.diff_train, X2: data.phase_train,
                                              y: data.vel_train, A: data.all_A_train})
            print(tf.trainable_variables())

            if self.use_bias:
                FC_weights = [tf.get_default_graph().get_tensor_by_name(
                                            "fourier0/kernel:0").eval()[0,0,:,0],
                                            tf.get_default_graph().get_tensor_by_name("fourier0/bias:0").eval()]
            else:
                FC_weights = tf.get_default_graph().get_tensor_by_name(
                                            "fourier0/kernel:0").eval()[0,0,:,0]
            
            return(omega.eval(),
                    K.eval(),
                    error_val,
                    error_train,
                    FC_weights)

    
    def loss_sse(self, old_enough, ypred, ytrue, A, omega, pos_omega=False):
        
        # mask for oscillators that are inactive or have insufficient data points
        which_eqns = tf.reduce_max(A, axis=2)
        mask = tf.math.multiply(which_eqns, old_enough)
        ypred2 = tf.boolean_mask(ypred, mask)
        ytrue2 = tf.boolean_mask(ytrue, mask)
        
        # sum squared deviations, scaled by standard batch size (not # of active oscillators)
        s1 = tf.subtract(ypred2, ytrue2)
        loss = tf.reduce_sum(tf.square(s1), name="loss")/self.batch_size

        # regularization for non-negative natural frequencies
        if pos_omega: 
            push_in = 10**(-3)
            reg_term = push_in*tf.reduce_mean(tf.maximum(-omega,0))
            loss += reg_term

        return loss

    def get_vel(self, omega, K, X, A, init_weights, learn_weights):
        G = self.single_network(X, init_weights, learn_weights)
        v = omega + K*tf.reduce_sum(tf.multiply(A,G),axis=1) # sum (no 1/N or averaging)
        return v

    def single_network(self,X, init_weights, learn_weights):
        # self.reg/2.0 scaling is used to keep this version consistent with prior TF1 version of code:
        # tf.contrib is removed in TF2; tf.keras.regularizers.l2(x) computes x*sum(w**2),
        # whereas the old contrib.l2_regularizer(scale) computed scale*sum(w**2)/2,
        # so we pass reg/2 to keep the regularization magnitude identical.
        regularizer = tf.keras.regularizers.l2(self.reg / 2.0)
        initializer = tf.keras.initializers.constant(init_weights)
        Xmerged = self.fourier_terms(X) # ntimesteps x num osc x num fourier coeffs
        with tf.name_scope("fourier"):
            fout = tf.layers.conv2d(inputs=Xmerged,
                                    filters=1,
                                    kernel_size=[1, 1],
                                    padding="same",
                                    strides=(1,1),
                                    activation=None,
                                    name="fourier0",
                                    kernel_regularizer=regularizer,
                                    kernel_initializer=initializer,
                                    use_bias=self.use_bias,
                                    bias_regularizer=regularizer,
                                    reuse=tf.AUTO_REUSE,
                                    trainable = learn_weights
                                    )
        
        return tf.cast(tf.squeeze(fout),tf.float32)

    def fourier_terms(self,X):
        
        Xmerged = tf.concat([tf.sin(X),tf.cos(X)],axis=3)
        for n in range(2,self.n_coeffs+1):
            Xmerged = tf.concat([Xmerged,tf.sin(n*X),tf.cos(n*X)],axis=3)
        return Xmerged

    def get_diff_tensor(self,y):

        finaldiffmat = tf.reshape(y,[-1,self.num_osc,1,1])-tf.reshape(y,[-1,1,self.num_osc,1])
        return finaldiffmat
    
    def evaluate_w_kf_bias(self, old_enough, neighbors, predw, truew, predK, trueK, predFC, trueG, use_a0=False, print_results=True, show_plots=False):
        
        if self.K < 0:
            self.FC_weights = -1.0*self.FC_weights
            self.K = -1.0*self.K

        mesh = np.linspace(-np.pi, np.pi, 1000, endpoint = True)
        a0 = np.trapz(trueG(mesh),mesh)/(2*np.pi)

        if len(predFC) == 2:
            # If we learned with a separate bias term included, but recognize identifiability.
            adj_truew = truew + trueK*a0*neighbors
            adj_predw = predw + predK*predFC[1]*neighbors

            adj_trueG = lambda x: trueG(x) - a0
            adj_predFC = predFC[0]

        elif use_a0:
            # If we didn't learn a bias term, but want to account for identifiability in evaluation.
            # For a function with average value 0 (so a0 = 0), this is identical to the next case.
            adj_truew = truew
            adj_predw = predw - trueK*a0*neighbors
            
            adj_trueG = lambda x: trueG(x) - a0
            adj_predFC = predFC
            
        else:
            # If we didn't learn a bias term and we don't know there should be one, use original values.
            # For a function with average value 0 (so a0 = 0), this is identical to the previous case.
            adj_truew = truew
            adj_predw = predw

            adj_trueG = lambda x: trueG(x)
            adj_predFC = predFC

        adj_vals = [adj_predw, adj_truew, adj_predFC, a0]

        f_res, c = evaluate_f(predK, trueK, adj_trueG, adj_predFC,
                                print_results = print_results, show_plots = show_plots)
        w_res = evaluate_w(old_enough, adj_predw, adj_truew, print_results = print_results)

        return f_res, w_res, c, adj_vals


def gamma_inf_FC(weights,ins):
    '''
    interprets vector of Fourier coefficients into truncated Fourier series
    for evaluation of the inferred interaction function
    '''
    outs = np.zeros(ins.shape)

    if len(weights) == 2: # constant/bias term was learned
        bias = weights[1]
        weights = weights[0]
        outs += bias
    # else no constant/bias term learned - no changes needed
    
    n_coeffs = int(len(weights)/2)
    
    for n in range(1,n_coeffs + 1):
        outs = outs + weights[2*n-2]*np.sin(n*ins)
        outs = outs + weights[2*n-1]*np.cos(n*ins)
    
    return outs

def add_dim(X,axis=3):
    '''
    add_dim(X,axis=3):
        add dimension to tensor
    '''
    return np.expand_dims(X,axis).copy()

def evaluate_w(old_enough, predw, truew, print_results=True):
    '''
    evaluate_w(predw,system_params, print_results=True):
        compute results for frequency estimation
    Inputs:
    predw: vector of estimated frequencies
    system_params: dictionary with:
                'w': scalar or (n,1)
                'A': (n,n)
                'K': scalar
                'Gamma': vectorized function
    print_results: boolean to determine if results should be displayed

    Outputs:
    w_res: series with labeled results

    '''
    predw = predw.reshape((-1,1))
    truew = truew.reshape((-1,1))
    
    # mask for oscillators with insufficient data points
    old_enough = old_enough.astype('bool')
    predw = predw[old_enough]
    truew = truew[old_enough]

    # calculate errors
    absolute_deviation = np.abs(truew-predw)
    relative_deviation = absolute_deviation/np.abs(truew)*100

    if print_results:
        print('')
        print('Evaluating natural frequencies:')
        print('')
        print('Maximum absolute deviation: %.5f' % (np.max(absolute_deviation)))
        print('Mean absolute deviation: %.5f' % (np.mean(absolute_deviation)))
        print('Maximum relative deviation (%%): %.5f' % (np.max(relative_deviation)))
        print('Mean relative deviation (%%): %.5f' % (np.mean(relative_deviation)))
        print('Correlation: %.5f' % (np.corrcoef(np.concatenate([truew,predw],axis=1).T)[0,1]))
        print('')

    w_res = pd.Series()
    w_res['Maximum absolute deviation'] = np.max(absolute_deviation)
    w_res['Mean absolute deviation'] = np.mean(absolute_deviation)
    w_res['Maximum relative deviation (%)'] = np.max(relative_deviation)
    w_res['Mean relative deviation (%)'] = np.mean(relative_deviation)
    w_res['Correlation'] = np.corrcoef(np.concatenate([truew,predw],axis=1).T)[0,1]

    return w_res

def evaluate_f(K, true_K, corr_G, weights, print_results=True,show_plots=False):
    '''
    evaluate_f(predw,system_params, print_results,show_plots):
        compute results for frequency estimation
    Inputs:
    K: estimated coupling strength
    true_K: actual coupling strength
    corr_G: actual coupling function
    weights: estimated Fourier coefficients / neural network weights
    print_results: boolean to determine if results should be displayed
    show_plots: boolean to determine if result should be plotted

    Outputs:
    f_res: series with labeled results
    c: magnitude correction that minimizes area difference
    '''

    FS = 16  # font size for plot generation
    n_pts = 1000 # points for interpolation

    # generate evenly distributed points
    x_for_fout = np.linspace(-np.pi,np.pi,n_pts,endpoint=True)
    predF = gamma_inf_FC(weights,x_for_fout)
    correctF = corr_G(x_for_fout)

    # find best scaling for coupling function
    area_diff_func = lambda c: np.trapz(np.abs(c*K*predF-true_K*correctF),x_for_fout)
    res = optimize.minimize(area_diff_func,x0=np.array([1]),bounds=[(-100,100)])
    c = res.x

    # compute areas
    area_between_predF_correctF = area_diff_func(c)
    area_between_null_correctF = np.trapz(np.abs(true_K*correctF),x_for_fout)

    f_res=pd.Series()
    f_res['Area between predicted and true coupling function']=area_between_predF_correctF
    f_res['Area between true coupling function and axis']=area_between_null_correctF

    area_difference = area_diff_func(1.0)
    f_res['Area difference'] = area_difference
    f_res['Area ratio'] = area_difference/area_between_null_correctF

    # display results
    if show_plots:
        plt.figure()
        plt.plot(x_for_fout,K*predF,'blue')         # estimated
        plt.plot(x_for_fout,true_K*correctF,'red')  # true
        plt.xlabel(r'Phase difference $\Delta\theta$',fontsize=FS)
        plt.ylabel(r'Coupling: $\Gamma(\Delta\theta)$',fontsize=FS)
        plt.title(f'area diff: {area_difference:.2}')
        plt.show()
    if print_results:
        print('')
        print('Evaluating coupling function:')
        print('')
        print("Area between rescaled prediction and true coupling function: %.5f" % (area_between_predF_correctF))
        print("Area between true coupling function and axis: %.5f" % (area_between_null_correctF))
        print('Area difference: %.5f' % (area_difference))
        print('')
    return f_res,c


def central_diff(t,y,inactive=False,with_filter=True,return_phases=True):
    '''
    central_diff(t,y,with_filter,truncate,return_phases):
        estimate derivative

    Inputs:
    t: time vector (n,1)
    y: phase vector (n,m)
    inactive: boolean -- detect when oscillators are inactive
    with_filter: boolean -- Savitzky-Golay filter
    return_phases: boolean

    Outputs:
    deriv: matrix with velocities at timestep i  (num_timesteps,num_osc)
    phases: matrix with phases at timestep i (num_timesteps,num_osc)

    '''
    num_ts = y.shape[0]
    num_osc = y.shape[1]
    deriv = np.zeros_like(y)

    if inactive:
        on = (y > 0)
        first_on = np.where(on.any(axis=0), on.argmax(axis=0), -20)
        first_on[first_on > 0] -= 1
        last_on = np.where(on.any(axis=0), num_ts - 1 - on[::-1,:].argmax(axis=0), -20)
    else:
        first_on = np.zeros(num_osc, dtype=int)
        last_on = np.ones(num_osc, dtype=int)*(num_ts-1)
    
    for osc in np.arange(num_osc):
        dt = (t[(first_on[osc]+2):(last_on[osc]+1)] - t[first_on[osc]:(last_on[osc]-1)]).flatten()
        dy = (y[(first_on[osc]+2):(last_on[osc]+1),osc] - y[first_on[osc]:(last_on[osc]-1),osc])
        deriv_temp = dy/dt

        first_end = (y[(first_on[osc]+1),osc] - y[(first_on[osc]),osc])/(t[(first_on[osc]+1)] - t[(first_on[osc])])
        last_end = (y[(last_on[osc]),osc] - y[(last_on[osc]-1),osc])/(t[(last_on[osc])] - t[(last_on[osc]-1)])

        deriv_temp = np.concatenate((first_end, deriv_temp, last_end))

        if with_filter:
            deriv_temp = sp.savgol_filter(deriv_temp, 5, 1, axis=0)
        if first_on[osc] == last_on[osc]:
            deriv_temp = [0]

        deriv[first_on[osc]:(last_on[osc]+1),osc] = deriv_temp

    if return_phases:
        return deriv,y
    else:
        return deriv

