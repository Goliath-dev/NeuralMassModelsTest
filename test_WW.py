#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 18:17:09 2025

@author: goliath
"""

import numpy as np
from tvb.simulator.lab import models, connectivity, simulator, coupling, integrators, noise, monitors
import matplotlib.pyplot as plt

WW = models.ReducedWongWangExcInh()   

coup = coupling.Linear(a=np.array([1]),b=np.array([0]))

sigma = 0.000 * np.ones((2, 156)) 

conn_dir = '/home/goliath/projects/datasets/trigeminal_neuralgia_dataset/derivatives_postproc/atlases/atlas-4S156Parcels'
conn = connectivity.Connectivity.from_file(f'{conn_dir}/Conn.zip')
# Single node. 
conn.weights[:] = 0

sim = simulator.Simulator(
    model=WW,
    connectivity=conn,
    coupling=coup, 
    integrator=integrators.HeunStochastic(dt=2 ** -4, noise=noise.Additive(nsig=sigma)),
    monitors=[monitors.Raw()],
    simulation_length=10e3,
).configure()

(time, data), = sim.run()

l = len(time)
s = np.round(0.6 * l).astype(int)
f = np.round(1 * l).astype(int)

plt.plot(time[s:f], data[s:f, 0, :, 0], 'k', alpha=0.1)
plt.show()
plt.plot(time[s:f], data[s:f, 0, 154, 0], 'k', alpha=0.8)
plt.show()