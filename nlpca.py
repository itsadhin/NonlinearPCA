"""
A simple reimplementation of Nonlinear PCA by Matthias Scholz

Modified by Adhin 
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def _mlp(x):
    layers = []
    n_layers = len(x) - 1    #accounts for number of linear layers

    for i in range(n_layers):
        input_size = x[i]
        output_size = x[i+1]
        layers.append(nn.Linear(input_size,output_size))
"""
This makes sure a non linear activation is done on all layers except the last one
"""
        final_layer = (i == n_layers -1)
        if not final_layer:
            layers.append(nn.Tanh())

    model = nn.Sequential()
    for k in range(len(layers)):
        model.add_module(str(k),layers(k)
    return model

class Autoencoder(nn.Module):
    def __init__(self,input_dim,output_dim,hl_dim):  #hl_dim - hiddenlayer dimension
        super().__intit__
        
        encoder_size = [input_dim] 
        decoder_size = [output_dim]
        for i in hl_dim:
            encoder_size.append(i)
        encoder_size.append(input_dim)

        for j in hl_dim[::-1]:
            decoder_size.append(j)
        decoder_size.append(output_dim)

        self.encoder = _mlp(encoder_size)
        self.decoder = _mlp(decoder_size)

    def forward(self,x):
        z = self.encoder(x)  # gives learned latent representation
        decoded = self.decoder(z)
        return z, decoded

class NLPCA:
    def __init__(self,n_components,hl_dim=None,device=None):
        self.n_components = int(n_components)
        if n_components < 1:
            raise ValueError("Please enter a value greater than 1 for number of components")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hl_dim = hl_dim
        
        def 2d_check(X):
            X = np.asarray(X,dtype=np.float32)
            if X.dim != 2:
                raise ValueError("Input must be 2D, reshape or flatten before passing")
            return X
        
        def tensor(self,array)
            return torch.tensor(array, dtype=torch.float32, device=self.device)

        def fit():



        def transform():



        def inverse_transform():



        ### Make plots for loss
