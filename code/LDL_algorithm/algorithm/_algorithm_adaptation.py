import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder
from torch import nn, optim
from torch.optim import Optimizer

from LDL_algorithm.algorithm.base import BaseLDL, BaseDeepLDL
import torch.utils.data as Data


class AA_KNN(BaseLDL):

    def __init__(self,
                 k=5,
                 random_state=None):
        super().__init__(random_state)

        self.k = k
        self._model = NearestNeighbors(n_neighbors=self.k)

    def fit(self, X, y):
        super().fit(X, y)
        self._model.fit(self._X)

    def predict(self, X):
        _, inds = self._model.kneighbors(X)
        return np.average(self._y[inds], axis=1)


class AA_BP(BaseDeepLDL):
    def __init__(self, n_hidden=None, n_latent=None, random_state=None):
        super().__init__(n_hidden, n_latent, random_state)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _loss_fuction(self, y, y_pred):
        criterion = nn.MSELoss()
        return criterion(y, y_pred)

    def fit(self, X, y, learning_rate=1e-4, epochs=500, batch_size=64,
            model=None, activation='sigmoid', optimizer='Adam', X_test=None, y_test=None):
        super().fit(X, y)
        self._batch_size = batch_size
        if self._n_hidden is None:
            self._n_hidden = (self._n_features * 3) // 2
        if model is None:
            self._model = nn.Sequential(nn.Linear(self._n_features, self._n_hidden),
                                        nn.ReLU(),
                                        nn.Linear(self._n_hidden, self._n_outputs),
                                        nn.Softmax(dim=1))
        else:
            self._model = model
        self._model.to(self._device)
        if optimizer == 'SGD':
            self._optimizer = optim.SGD(self._model.parameters(), lr=learning_rate)
        elif optimizer == 'Adam':
            self._optimizer = optim.Adam(self._model.parameters(), lr=learning_rate)
        tensor_x = torch.Tensor(self._X).to(self._device)
        tensor_y = torch.Tensor(self._y).to(self._device)
        dataset = Data.TensorDataset(tensor_x, tensor_y)
        data_loader = Data.DataLoader(dataset, batch_size=self._batch_size, shuffle=True)
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in data_loader:
                batch_x, batch_y = batch_x.to(self._device), batch_y.to(self._device)
                self._optimizer.zero_grad()
                y_pred = self._model(batch_x)
                loss = self._loss_fuction(y_pred, batch_y)
                loss.backward()
                self._optimizer.step()
                total_loss += loss.item()

        self.classes_ = []
        self.n_classes_ = []
        y_store_unique_indices = np.zeros(y.shape, dtype=int)

        for k in range(self._n_outputs):
            classes_k, y_store_unique_indices[:, k] = np.unique(
                y[:, k], return_inverse=True)
            self.classes_.append(classes_k)
            self.n_classes_.append(classes_k.shape[0])

    def forward(self, X):
        input_tensor = torch.Tensor(X).to(self._device)
        return self._model(input_tensor)

    def predict(self, X):
        with torch.no_grad():
            input_tensor = torch.Tensor(X.values).to(self._device)
            return self._model(input_tensor).cpu().numpy()
    def predict_1(self, X):
        with torch.no_grad():
            input_tensor = torch.Tensor(X).to(self._device)
            return self._model(input_tensor).cpu().numpy()
    def predict_proba_1(self, X):
        with torch.no_grad():
            input_tensor = torch.Tensor(X).to(self._device)
            return self._model(input_tensor).cpu().numpy()
    def predict_proba(self, X):
        with torch.no_grad():
            input_tensor = torch.Tensor(X.values).to(self._device)
            return self._model(input_tensor).cpu().numpy()

class CAD(AA_BP):
    def __init__(self, n_hidden=None, n_latent=None, random_state=None):
        super().__init__(n_hidden, n_latent, random_state)

    def _loss_function(self, y, y_pred):
        def _CAD(y, y_pred):
            return torch.mean(torch.abs(
                torch.cumsum(y, dim=1) - torch.cumsum(y_pred, dim=1)
            ), dim=1)

        return torch.sum(torch.stack([_CAD(y[:, :i], y_pred[:, :i]) for i in range(1, self._n_outputs + 1)]))

    def fit(self, X, y, learning_rate=1e-4, epochs=500, batch_size=64, model=None,
            activation='relu', optimizer='Adam', X_test=None, y_test=None):
        super().fit(X, y)
        self._batch_size = batch_size
        if self._n_hidden is None:
            self._n_hidden = self._n_features * 3 // 2
        if model is None:
            self._model = nn.Sequential(nn.Linear(self._n_features, self._n_hidden),
                                        nn.ReLU(),
                                        nn.Linear(self._n_hidden, self._n_outputs),
                                        nn.Softmax(dim=1))
        else:
            self._model = model
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)

        if optimizer == 'SGD':
            self._optimizer = optim.SGD(self._model.parameters(), lr=learning_rate)
        elif optimizer == 'Adam':
            self._optimizer = optim.Adam(self._model.parameters(), lr=learning_rate)
        tensor_x = torch.Tensor(self._X).to(self._device)
        tensor_y = torch.Tensor(self._y).to(self._device)
        dataset = Data.TensorDataset(tensor_x, tensor_y)
        data_loader = Data.DataLoader(dataset, batch_size=self._batch_size, shuffle=True)
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in data_loader:
                batch_x, batch_y = batch_x.to(self._device), batch_y.to(self._device)
                self._optimizer.zero_grad()
                y_pred = self._model(batch_x)
                loss = self._loss_fuction(y_pred, batch_y)
                loss.backward()
                self._optimizer.step()
                total_loss += loss.item()

    def predict(self, X):
        with torch.no_grad():
            input_tensor = torch.Tensor(X).to(self._device)
            return self._model(input_tensor).cpu().numpy()


class CJS(AA_BP):

    def _kl_divergence(self, p, q):
        return torch.sum(p * torch.log(p / q), dim=1)

    def _loss_function(self, y, y_pred):
        def _CJS(y, y_pred):
            m = 0.5 * (y + y_pred)
            js = 0.5 * (self._kl_divergence(y, m).kl_divergence(y, m) + self._kl_divergence(y_pred, m))
            return torch.mean(js)

        losses = torch.stack([_CJS(y[:, :i], y_pred[:, :i]) for i in range(1, self._n_outputs + 1)])
        return torch.sum(losses)

    def fit(self, X, y, learning_rate=1e-4, epochs=500, batch_size=64, model=None,
            activation='relu', optimizer='Adam', X_test=None, y_test=None):
        super().fit(X, y)
        self._batch_size = batch_size
        if self._n_hidden is None:
            self._n_hidden = self._n_features * 3 // 2
        if model is None:
            self._model = nn.Sequential(nn.Linear(self._n_features, self._n_hidden),
                                        nn.ReLU(),
                                        nn.Linear(self._n_hidden, self._n_outputs),
                                        nn.Softmax(dim=1))
        else:
            self._model = model
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)

        if optimizer == 'SGD':
            self._optimizer = optim.SGD(self._model.parameters(), lr=learning_rate)
        elif optimizer == 'Adam':
            self._optimizer = optim.Adam(self._model.parameters(), lr=learning_rate)
        tensor_x = torch.Tensor(self._X).to(self._device)
        tensor_y = torch.Tensor(self._y).to(self._device)
        dataset = Data.TensorDataset(tensor_x, tensor_y)
        data_loader = Data.DataLoader(dataset, batch_size=self._batch_size, shuffle=True)
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, batch_y in data_loader:
                batch_x, batch_y = batch_x.to(self._device), batch_y.to(self._device)
                self._optimizer.zero_grad()
                y_pred = self._model(batch_x)
                loss = self._loss_fuction(y_pred, batch_y)
                loss.backward()
                self._optimizer.step()
                total_loss += loss.item()

    def predict(self, X):
        with torch.no_grad():
            input_tensor = torch.Tensor(X).to(self._device)
            return self._model(input_tensor).cpu().numpy()


'''class RProp(optim.Optimizer):
    def __init__(self,init_alpha=1e-3, scale_up=1.2, scale_down=0.5, min_alpha=1e-6, max_alpha=50., params=None):
        if params is None:
            params = []
        defaults = {'init_alpha': init_alpha, 'scale_up': scale_up, 'scale_down': scale_down,
                    'min_alpha': min_alpha, 'max_alpha': max_alpha}
        super(RProp, self).__init__(params, defaults)
        self.init_alpha = torch.tensor(init_alpha, requires_grad=False)
        self.scale_up = torch.tensor(scale_up, requires_grad=False)
        self.scale_down = torch.tensor(scale_down, requires_grad=False)
        self.min_alpha = torch.tensor(min_alpha, requires_grad=False)
        self.max_alpha = torch.tensor(max_alpha, requires_grad=False)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            init_alpha = group['init_alpha']
            scale_up = group['scale_up']
            scale_down = group['scale_down']
            min_alpha = group['min_alpha']
            max_alpha = group['max_alpha']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['old_grad'] = torch.zeros_like(p.data).cuda()
                    state['prev_weight_delta'] = torch.zeros_like(p.data).cuda()
                    state['alpha'] = torch.ones_like(p.data).cuda() * init_alpha

                old_grad = state['old_grad']
                alpha = state['alpha']
                prev_weight_delta = state['prev_weight_delta']

                state['step'] += 1

                new_alpha = torch.where(grad * old_grad > 0,
                                        torch.min(alpha * scale_up, max_alpha),
                                        torch.where(grad * old_grad < 0,
                                                    torch.max(alpha * scale_down, min_alpha),
                                                    alpha))

                new_delta = torch.where(grad > 0,
                                         -new_alpha,
                                         torch.where(grad < 0,
                                                     new_alpha,
                                                     torch.zeros_like(new_alpha)))

                weight_delta = torch.where(grad * old_grad < 0,
                                            -prev_weight_delta,
                                            new_delta)

                p.data.add_(weight_delta)

                grad = torch.where(grad * old_grad < 0, torch.zeros_like(grad), grad)

                state['old_grad'] = grad
                state['alpha'] = new_alpha
                state['prev_weight_delta'] = weight_delta

        return loss'''


class CPNN(BaseDeepLDL):

    def _not_proper_mode(self):
        raise ValueError("The argument 'mode' can only be 'none', 'binary' or 'augment'.")

    def __init__(self, mode='none', v=5, n_hidden=None, n_latent=None, random_state=None):
        super().__init__(n_hidden, n_latent, random_state)
        if mode == 'none' or mode == 'binary' or mode == 'augment':
            self._mode = mode
        else:
            self._not_proper_mode()
        self._v = v

    def fit(self, X, y, learning_rate=5e-3, epochs=3000):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        super().fit(X, y)

        if self._n_hidden is None:
            self._n_hidden = self._n_features * 3 // 2

        if self._mode == 'augment':
            one_hot = torch.nn.functional.one_hot(torch.argmax(y, axis=1), self.n_outputs)
            self._X = X.repeat(self._v, 1).to(device)
            self._y = y.repeat(self._v, 1).to(device)
            one_hot = one_hot.repeat(self._v, 1).to(device)
            v = torch.reshape(torch.tensor([1 / (i + 1) for i in range(self._v)]).repeat(X.shape[0]).to(device),
                              (-1, 1))
            self._y += self._y * one_hot * v

        input_shape = (self._n_features + (1 if self._mode == 'none' else self._n_outputs),)
        self._model = nn.Sequential(
            nn.Linear(input_shape[0], self._n_hidden),
            nn.Sigmoid(),
            nn.Linear(self._n_hidden, 1)).to(device)
        self._X = torch.tensor(self._X).float().to(device)
        self._y = torch.tensor(self._y).float().to(device)

        self._optimizer = optim.Rprop(self._model.parameters(), lr=5e-3, etas=(0.5, 1.2), step_sizes=(1e-06, 50))
        for _ in range(epochs):
            self._optimizer.zero_grad()
            loss = self._loss(self._X, self._y)
            loss.backward()
            self._optimizer.step()

    def _make_inputs(self, X):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        temp = torch.tensor([i + 1 for i in range(self._n_outputs)]).to(device).repeat(X.shape[0], 1)
        if self._mode != 'none':
            temp = torch.eye(self._n_outputs, device=device).index_select(dim=0, index=temp.flatten() - 1)
            X_repeated = X.repeat(self._n_outputs, 1).float().to(device)
            return torch.cat([X_repeated, temp.float()], dim=1)

    def _call(self, X):
        inputs = self._make_inputs(X)
        outputs = self._model(inputs)
        results = torch.reshape(outputs, (X.shape[0], self._n_outputs))
        b = torch.reshape(-torch.log(torch.sum(torch.exp(results), dim=1)), (-1, 1))
        return torch.exp(b + results)

    def _loss(self, X, y):
        return nn.KLDivLoss(reduction='mean')(self._call(X), y)

    def predict(self, X):
        return self.forward(X).detach().numpy().to('cpu')


class BCPNN(CPNN):

    def __init__(self, **params):
        super().__init__(mode='binary', **params)


class ACPNN(CPNN):

    def __init__(self, **params):
        super().__init__(mode='augment', **params)
