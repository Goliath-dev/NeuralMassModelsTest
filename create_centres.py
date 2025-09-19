#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 21 14:33:06 2025

@author: goliath
"""

# This script extracts labels and creates centers.txt for TVB.

def extract_labels(file):
    parcel_info = []
    with open(f'{file}') as f:
        parcel_info.extend(f.readlines())
    labels = [el.split('\t')[1] for el in parcel_info]
    return labels[1:] # Header is omitted.

data_dir = '/home/goliath/projects/datasets/trigeminal_neuralgia_dataset/derivatives_postproc/atlases/atlas-4S156Parcels'
parcel_file = f'{data_dir}/atlas-4S156Parcels_dseg.tsv'
labels = extract_labels(parcel_file)
centre_file = f'{data_dir}/Conn/sub-101_centers.txt'
label_centres = []
for label in labels:
    label_centres.append(f'{label}\t0\t0\t0\n')
with open(centre_file, 'w') as f:
    f.writelines(label_centres)
