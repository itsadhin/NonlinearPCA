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
        model.add_module(str(k),layers(k))
    return model

class Autoencoder(nn.Module):
    def __init__(self,input_dim,output_dim,hl_dim):  #hl_dim - hiddenlayer dimension
        super().__intit__()
        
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
        def __init__(self, n_components, hl_dim=None, device=None,
                 max_iter=500, learning_rate=1e-3, batch_size=256,
                 val_size=0.1, random_state=None, verbose=False):
        self.n_components = int(n_components)
        if self.n_components < 1:
            raise ValueError("n_components must be at least 1")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hl_dim = hl_dim
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.val_size = val_size
        self.random_state = random_state
        self.verbose = verbose

        # learned in fit()
        self.model_ = None
        self.mean_ = None
        self.std_ = None
        self.hl_dim_ = None
        self.n_features_in_ = None
        self.loss_history_ = []
        self.val_loss_history_ = [] 
        
        @staticmethod
    def _as_2d(x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("Input must be 2D, reshape or flatten before passing")
        return x

    def _tensor(self, array):
        return torch.tensor(array, dtype=torch.float32, device=self.device)

    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("Call fit(X) first.")


    def fit(self, x, y=None):
        x = self._as_2d(x)
        self.n_features_in_ = x.shape[1]
        if self.n_components >= self.n_features_in_:
            raise ValueError("n_components must be smaller than the number of features")

        # default hidden sizes are decided here, once the feature count is known
        if self.hl_dim is None:
            self.hl_dim_ = (2 * self.n_features_in_, self.n_features_in_)
        else:
            self.hl_dim_ = tuple(self.hl_dim)

        if self.random_state is not None:
            torch.manual_seed(self.random_state)

        # split first so validation data never touches the mean/std
        if self.val_size and self.val_size > 0:
            x_tr, x_val = train_test_split(x, test_size=self.val_size,
                                           random_state=self.random_state)
        else:
            x_tr, x_val = x, None

        self.mean_ = np.nanmean(x_tr, axis=0)
        std = np.nanstd(x_tr, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std).astype(np.float32)

        def prepare(a):
            mask = np.isfinite(a)
            a_std = np.where(mask, (a - self.mean_) / self.std_, 0.0)
            return a_std.astype(np.float32), mask.astype(np.float32)

        def masked_loss(recon, target, m):
            return 0.5 * ((recon - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)

        xs, ms = prepare(x_tr)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(xs), torch.from_numpy(ms)),
            batch_size=min(int(self.batch_size or len(xs)), len(xs)),
            shuffle=True)

        if x_val is not None:
            xv, mv = prepare(x_val)
            xv, mv = self._tensor(xv), self._tensor(mv)

        self.model_ = Autoencoder(self.n_features_in_, self.n_components,
                                  self.hl_dim_).to(self.device)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)

        self.loss_history_, self.val_loss_history_ = [], []
        for epoch in range(self.max_iter):
            self.model_.train()
            total, seen = 0.0, 0
            for xb, mb in loader:
                xb, mb = xb.to(self.device), mb.to(self.device)
                opt.zero_grad()
                _, recon = self.model_(xb)
                loss = masked_loss(recon, xb, mb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
                seen += len(xb)
            self.loss_history_.append(total / seen)

            if x_val is not None:
                self.model_.eval()
                with torch.no_grad():
                    _, rv = self.model_(xv)
                    self.val_loss_history_.append(masked_loss(rv, xv, mv).item())

            if self.verbose and (epoch % 25 == 0 or epoch + 1 == self.max_iter):
                msg = f"Epoch {epoch + 1}/{self.max_iter}: loss={self.loss_history_[-1]:.6g}"
                if self.val_loss_history_:
                    msg += f"  val_loss={self.val_loss_history_[-1]:.6g}"
                print(msg)
        return self

    @torch.no_grad()
    def transform(self, x):
        self._check_fitted()
        x = self._as_2d(x)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training data.")
        x = np.where(np.isfinite(x), x, self.mean_)       # fill gaps with train mean
        x = (x - self.mean_) / self.std_
        self.model_.eval()
        return self.model_.encoder(self._tensor(x)).cpu().numpy()

    @torch.no_grad()
    def inverse_transform(self, z):
        self._check_fitted()
        z = self._as_2d(z)
        if z.shape[1] != self.n_components:
            raise ValueError(f"z must have {self.n_components} columns.")
        self.model_.eval()
        out = self.model_.decoder(self._tensor(z)).cpu().numpy()
        return out * self.std_ + self.mean_               # back to original units

    def fit_transform(self, x, y=None):
        return self.fit(x, y).transform(x)

    def reconstruct(self, x):
        return self.inverse_transform(self.transform(x))

    def plot_loss(self):
        fig, ax = plt.subplots()
        ax.plot(self.loss_history_, label="train")
        if self.val_loss_history_:
            ax.plot(self.val_loss_history_, label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel("masked loss")
        ax.set_yscale("log")
        ax.legend()
        return fig
