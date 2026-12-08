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
class LDL_LRR(BaseDeepLDL, DeepBFGS):
    def __init__(self, n_hidden=None, n_latent=None,max_iterations=None):
        super().__init__(n_hidden, n_latent)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_iterations=max_iterations
    # def ranking_loss(self,y_pred, P, W):
    #     y_pred_diff = (y_pred.unsqueeze(-1) - y_pred.unsqueeze(1)) * 100
    #
    #     Phat = torch.sigmoid(y_pred_diff)
    #     #print("Phat", Phat.shape)
    #     loss = ((1 - P) * torch.log(torch.clamp(1 - Phat, min=1e-9, max=1.0)) +
    #             P * torch.log(torch.clamp(Phat, min=1e-9, max=1.0))) * W
    #     #print("loss",loss.shape)
    #     return -torch.sum(loss)

    # def preprocessing(self,y):
    #
    #     P = (torch.sigmoid(y.unsqueeze(-1) - y.unsqueeze(1)) > 0.5).float()
    #     #print("P",P)
    #
    #     W = (y.unsqueeze(-1) - y.unsqueeze(1)).pow(2)
    #
    #     return P, W

    def _loss(self, X, y):
        y_pred = self._model(X)
        kl = F.kl_div(y_pred.log(), y, reduction='sum')
        #rank = self.ranking_loss(y_pred, self._P, self._W) / (2 * X.size(0))
        l2_reg = self._l2_reg(self._model)
        return kl + self._beta * l2_reg #+ self._alpha * rank
    def fit(self, X, y, alpha=1e-2, beta=1e-8, max_iterations=500):
        super().fit(X, y)

        self._alpha = alpha
        self._beta = beta

        self._X = torch.tensor(X, dtype=torch.float32).to(self._device)
        self._y = torch.tensor(y, dtype=torch.float32).to(self._device)
        #self._P, self._W = self.preprocessing(self._y)
        self._model = torch.nn.Sequential(
            torch.nn.Linear(self._n_features, self._n_outputs),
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
        return self._model(input_tensor)
    def predict(self, X):
        input_tensor= torch.Tensor(X).to(self._device)
        return self._model(input_tensor).cpu().detach().numpy()

