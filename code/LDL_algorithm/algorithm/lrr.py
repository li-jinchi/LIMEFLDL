import numpy as np
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
from sklearn.cluster import KMeans
from sklearn.svm import SVR
from torch import nn, optim
import torch.nn.functional as F
from LDL_algorithm.algorithm.base import BaseDeepLDL
from LDL_algorithm.algorithm.base import DeepBFGS
class LDL_LRR_1(BaseDeepLDL, DeepBFGS):
    def __init__(self, n_hidden=None, n_latent=None,max_iterations=None):
        super().__init__(n_hidden, n_latent)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_iterations=max_iterations
    def ranking_loss(self,y_pred, P, W):
        y_pred_diff = (y_pred.unsqueeze(-1) - y_pred.unsqueeze(1)) * 100

        Phat = torch.sigmoid(y_pred_diff)
        #print("Phat", Phat.shape)
        loss = ((1 - P) * torch.log(torch.clamp(1 - Phat, min=1e-9, max=1.0)) +
                P * torch.log(torch.clamp(Phat, min=1e-9, max=1.0))) * W
        #print("loss",loss.shape)
        return -torch.sum(loss)

    def rbf_kernel(self,X, Z, gamma=0.1):
        """
        Gaussian (RBF) Kernel implementation.
        X: torch.Tensor, shape [n_samples, n_features]
        Z: torch.Tensor, shape [m_samples, n_features]
        gamma: float, kernel coefficient
        Returns: torch.Tensor, shape [n_samples, m_samples]
        """
        X_norm = (X ** 2).sum(dim=1).view(-1, 1)  # Shape: [n_samples, 1]
        Z_norm = (Z ** 2).sum(dim=1).view(1, -1)  # Shape: [1, m_samples]
        return torch.exp(-gamma * (X_norm + Z_norm - 2 * torch.mm(X, Z.t())))
    def preprocessing(self,y):

        P = (torch.sigmoid(y.unsqueeze(-1) - y.unsqueeze(1)) > 0.5).float()
        #print("P",P)

        W = (y.unsqueeze(-1) - y.unsqueeze(1)).pow(2)

        return P, W

    def _loss(self, X, y):
        y_pred = self._model(X)
        kl = F.kl_div(y_pred.log(), y, reduction='sum')
        rank = self.ranking_loss(y_pred, self._P, self._W) / (2 * X.size(0))
        l2_reg = self._l2_reg(self._model)
        return kl + self._beta * l2_reg + self._alpha * rank
    def fit(self, X, y, alpha=1e-2, beta=1e-8, max_iterations=500,gamma=100):
        super().fit(X, y)

        self._alpha = alpha
        self._beta = beta
        self._gamma=gamma
        self._X_raw = torch.tensor(X, dtype=torch.float32).to(self._device)
        self._X = self.rbf_kernel(self._X_raw, self._X_raw, gamma=self._gamma)
        self._y = torch.tensor(y, dtype=torch.float32).to(self._device)
        self._P, self._W = self.preprocessing(self._y)
        self._model = torch.nn.Sequential(
            torch.nn.Linear(self._X.size(1), self._n_outputs),
            torch.nn.Softmax(dim=1))
        self._model.to(self._device)
        #self._optimize_bfgs(self._model, self._loss, self._X, self._y, max_iterations)
        optimizer = optim.LBFGS(self._model.parameters(), max_iter=self.max_iterations)
        # optimizer = optim.AdamW(self._model.parameters())
        def closure():
            optimizer.zero_grad()
            loss = self._loss(self._X, self._y)
            loss.backward()
            return loss

        optimizer.step(closure)
        #for _ in range(max_iterations):

    def forward(self, X):
        input_tensor = torch.Tensor(X).to(self._device)
        X_transformed = self.rbf_kernel(input_tensor, self._X_raw, gamma=self._gamma)
        return self._model(X_transformed)
    def predict(self, X):
        input_tensor= torch.Tensor(X).to(self._device)
        X_transformed = self.rbf_kernel(input_tensor, self._X_raw, gamma=self._gamma)
        return self._model(X_transformed).cpu().detach().numpy()

