import numpy as np
import os
import torch
from sklearn.cluster import KMeans
from sklearn.svm import SVR
from torch import nn, optim

from LDL_algorithm.algorithm.base import BaseDeepLDL
class LDL_SCL(BaseDeepLDL):
    def __init__(self, n_hidden=None, n_latent=None, random_state=None,epochs=None):
        super().__init__(n_hidden, n_latent, random_state)
        self._epochs = epochs
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def _loss(self,X,y):
        y_pred = torch.softmax(self._model(X) + torch.matmul(self._C, self._W), dim=1)

        kl = torch.mean(torch.kl_div(y_pred.log(), y))

        corr = torch.mean(self._C * torch.mean((y_pred.unsqueeze(1) - self._P.unsqueeze(0)) ** 2, dim=2))

        barr = torch.mean(1 / self._C)

        return kl + self.alpha * corr + self.beta * barr

    def fit(self, X, y, n_clusters=5, learning_rate=5e-2, epochs=3000, alpha=1e-3, beta=1e-6):
        self.X = torch.tensor(X, dtype=torch.float32).to(self._device)
        self.y = torch.tensor(y, dtype=torch.float32).to(self._device)
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.beta = beta

        kmeans = KMeans(n_clusters=self.n_clusters)
        kmeans.fit(y)
        self._P = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(self._device)

        self._C = nn.Parameter(torch.zeros((self.X.shape[0], self.n_clusters)).to(self._device) + 1e-6)
        self._W = nn.Parameter(torch.randn((self.n_clusters, self.y.shape[1])).to(self._device))
        if self._n_hidden is None:
            self._n_hidden = (self.X.shape[1] * 3) // 2
        self._model = nn.Sequential(
            nn.Linear(self.X.shape[1],  self.y.shape[1]),
                                        #nn.ReLU(),
                                        #nn.Linear(self._n_hidden, self.y.shape[1]),
                                        )
        self._model.to(self._device)
        self._optimizer = optim.Adam(self._model.parameters(), lr=learning_rate)

        for _ in range(self._epochs):
            self._optimizer.zero_grad()
            loss = self._loss(self.X, self.y)
            #print("loss",loss)
            loss.backward()
            self._optimizer.step()
    def forward(self, X):
        input_tensor = torch.Tensor(X).to(self._device)
        return self._model(input_tensor)
    def predict(self, X):
        C = np.zeros((X.shape[0], self.n_clusters))
        for i in range(self.n_clusters):
            lr = SVR()

            lr.fit(self.X.cpu().numpy(), self._C.detach().cpu().numpy()[:, i].reshape(-1))
            C[:, i] = lr.predict(X).reshape(1, -1)
        C = torch.tensor(C, dtype=torch.float32).to(self._device)

        return torch.softmax(self._model(torch.tensor(X, dtype=torch.float32).to(self._device)) + torch.matmul(C, self._W), dim=1).cpu().detach().numpy()
    def predict_1(self, X):
        C = np.zeros((X.shape[0], self.n_clusters))
        for i in range(self.n_clusters):
            lr = SVR()

            lr.fit(self.X.cpu().numpy(), self._C.detach().cpu().numpy()[:, i].reshape(-1))
            C[:, i] = lr.predict(X).reshape(1, -1)
        C = torch.tensor(C, dtype=torch.float32).to(self._device)

        return torch.softmax(self._model(torch.tensor(X, dtype=torch.float32).to(self._device)) + torch.matmul(C, self._W), dim=1).cpu().detach().numpy()

