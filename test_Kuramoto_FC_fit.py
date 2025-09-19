#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 12:19:11 2025

@author: goliath
"""

import numpy as np
from tvb.simulator.lab import models, connectivity, simulator, coupling, integrators, noise, monitors
from tvb.analyzers.fmri_balloon import BalloonModel
from tvb.datatypes.time_series import TimeSeriesRegion
import matplotlib.pyplot as plt
import scipy as sp
import time as time_measure

N_a = 5
N_V = 5

corr_arr = np.zeros((N_a, N_V))

a_arr = np.linspace(73, 77, N_a)
V_arr = np.linspace(0.4, 0.6, N_V)
# If no parameter search is needed.
# a_arr = [75.]
# V_arr = [0.5]
for i_V, _V in enumerate(V_arr):
    for i_a, _a in enumerate(a_arr):
        start = time_measure.time()
        
        # The first 100 nodes are cortex, so here we are.
        N = 100
        
        omega = np.array([2 * np.pi * 60 / 1000])
        WW = models.Kuramoto(omega=omega)  
        
        coup = coupling.Kuramoto(a=np.array([_a]))
        
        sigma = 0.000 * np.ones((1, N)) 
        
        conn_dir = '/home/goliath/projects/datasets/trigeminal_neuralgia_dataset/derivatives_postproc/atlases/atlas-4S156Parcels'
        conn = connectivity.Connectivity.from_file(f'{conn_dir}/Conn.zip')
        conn.speed = np.array([_V])
        conn.weights = conn.weights[0:N, 0:N]
        conn.tract_lengths = conn.tract_lengths[0:N, 0:N]
        conn.centres = conn.centres[0:N, 0:N]
        # conn.weights[:] = 0
        
        sim = simulator.Simulator(
            model=WW,
            connectivity=conn,
            coupling=coup, 
            integrator=integrators.HeunStochastic(dt=2 ** -4, noise=noise.Additive(nsig=sigma)),
            monitors=[monitors.Bold()],
            simulation_length=60e3,
            
        ).configure()
        
        (time, data), = sim.run()
        
        # balloon = BalloonModel(time_series=TimeSeriesRegion(data=data, time=time))
        # bold = balloon.evaluate()
        
        sim_FC = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                sim_FC[i, j] = sp.stats.pearsonr(data[:, 0, i, 0], data[:, 0, j, 0])[0]
                # sim_FC[i, j] = sp.stats.pearsonr(bold.data[:, 0, i, 0], bold.data[:, 0, j, 0])[0]
        func_dir = '/home/goliath/projects/datasets/trigeminal_neuralgia_dataset/derivatives_postproc/sub-009/func'
        func_file = f'{func_dir}/sub-009_task-rest_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-pearsoncorrelation_relmat.tsv'
        func_content = []
        with open(func_file) as f:
            func_content.extend(f.readlines())
        
        emp_FC = np.zeros((N, N))
        for i, line in enumerate(func_content[:N+1]):
            if i == 0: continue
            values = np.array([float(el) if el != 'n/a' and el != 'n/a\n' else 0 for el in line.split('\t')[1:N+1]])
            emp_FC[i - 1, :] = values
            
        plt.imshow(emp_FC)
        plt.colorbar()
        plt.show()
        plt.imshow(sim_FC)
        plt.colorbar()
        plt.show()
        
        stop = time_measure.time()
        print('__________________________________________________')
        print(f'V is {_V}, corr is {sp.stats.pearsonr(emp_FC.flatten(), sim_FC.flatten())}')
        print(f'Elapsed time is {(stop - start) / 60}')
        print('__________________________________________________')
        
        corr_arr[i_a, i_V] = sp.stats.pearsonr(emp_FC.flatten(), sim_FC.flatten()).statistic
        l = len(time)
        s = np.round(0.0 * l).astype(int)
        f = np.round(1 * l).astype(int)
        
        plt.plot(time[s:f], data[s:f, 0, :, 0], 'k', alpha=0.1)
        plt.show()
        plt.plot(time[s:f], data[s:f, 0, N-1, 0], 'k', alpha=0.8)
        plt.show()

plt.imshow(corr_arr)
plt.xlabel('Conduction speed')
plt.gca().set_xticks(range(len(V_arr)), np.round(V_arr, 2))
plt.ylabel('Global coupling')
plt.gca().set_yticks(range(len(a_arr)), np.round(a_arr, 2))
plt.colorbar()
plt.show()