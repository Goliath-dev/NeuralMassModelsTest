#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 21 13:32:42 2025

@author: goliath
"""

# This script converts the csv files produced by MRtrix to the format that TVB recognizes. 

# import io

def convert(file, output):
    data_dir = '/home/goliath/projects/datasets/trigeminal_neuralgia_dataset/derivatives_postproc/atlases/atlas-4S156Parcels'
    file_path = f'{data_dir}/{file}'
    output_path = f'{data_dir}/Conn/{output}'
    content = []
    with open(file_path) as f:
        content.extend(f.readlines())
    new_content = []
    for line in content:
        newline = line.replace(',', '\t')
        new_content.append(newline)
    with open(output_path, 'w') as f:
        f.writelines(new_content)
        
weights_file = 'sub-101_parcels_v3.csv'
weights_output = 'sub-101_weights.txt'
dist_file = 'sub-101_parcels_v3_length.csv'
dist_output = 'sub-101_tract_lengths.txt'
convert(weights_file, weights_output)
convert(dist_file, dist_output)