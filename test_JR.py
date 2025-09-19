#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 14:49:11 2025

@author: goliath
"""

import numpy as np
from tvb.simulator.lab import models, connectivity, simulator, coupling, integrators, noise, monitors
import matplotlib.pyplot as plt

# Comment this to leave the default parameters, or don't.
nu_max=np.array([.005])
JR = models.JansenRit(nu_max=nu_max)

coup = coupling.SigmoidalJansenRit()

phi_n_scaling = (JR.a * JR.A * (JR.p_max-JR.p_min) * 0.5 )**2 / 2.
sigma         = np.zeros(6) 
# Uncomment this to add noise. 
# sigma[3]      = phi_n_scaling[0]

conn_dir = '/home/goliath/projects/datasets/trigeminal_neuralgia_dataset/derivatives_postproc/atlases/atlas-4S156Parcels'
conn = connectivity.Connectivity.from_file(f'{conn_dir}/Conn.zip')
# Uncomment this to simulate an isolated node. 
# It's not a single isolated node per se, but with all conn weights down to zeros it becomes
# just a bunch of isolated nodes, so any can be chosen to explore the isolated node behaviour. 
# conn.weights[:] = 0

sim = simulator.Simulator(
    model=JR,
    connectivity=conn,
    coupling=coup, 
    integrator=integrators.HeunStochastic(dt=2 ** -4, noise=noise.Additive(nsig=sigma)),
    monitors=[monitors.Raw()],
    simulation_length=10e3,
).configure()

(time, data), = sim.run()

# All nodes.
plt.plot(time, data[:, 1, :, 0], 'k', alpha=0.1)
plt.show()
# One node.
plt.plot(time, data[:, 1, 154, 0], 'k', alpha=0.8)
plt.show()
# One node with transient skipped.
plt.plot(time[2000:], data[2000:, 1, 154, 0], 'k', alpha=0.8)
plt.show()