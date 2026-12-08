import os


import warnings

import torch
from torch import nn, optim
from torch.autograd import Variable

from LDL_algorithm.metrics import score
import torch.nn.functional as F
warnings.filterwarnings("ignore")

import logging
from abc import abstractmethod, ABC

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from torch.optim import LBFGS

class _Base(ABC):

    def __init__(self, random_state=None):
        if not random_state is None:
            np.random.seed(random_state)

        self._n_features = None
        self._n_outputs = None

    @abstractmethod
    def fit(self, X, y=None):
        self._X = X
        self._y = y
        self._n_features = self._X.shape[1]
        if not self._y is None:
            self._n_outputs = self._y.shape[1]

    def _not_been_fit(self):
        raise ValueError("The model has not yet been fit. "
                         "Try to call 'fit()' first with some training data.")

    @property
    def n_features(self):
        if self._n_features is None:
            self._not_been_fit()
        return self._n_features

    @property
    def n_outputs(self):
        if self._n_outputs is None:
            self._not_been_fit()
        return self._n_outputs

    def __str__(self):
        return self.__class__.__name__
class _BaseLDL(_Base):

    @abstractmethod
    def predict(self, X):
        pass

    def score(self, X, y, metrics=None):
        if metrics is None:
            metrics = ["chebyshev", "clark", "canberra", "kl_divergence",
                       "cosine", "intersection"]
        return score(y, self.predict(X), metrics=metrics)
class _BaseLE(_Base):

    @abstractmethod
    def fit_transform(self, X, l):
        super().fit(X, None)
        self._l = l
        self._n_outputs = self._l.shape[1]

    def score(self, X, l, y, metrics=None):
        if metrics is None:
            metrics = ["chebyshev", "clark", "canberra", "kl_divergence",
                       "cosine", "intersection"]
        return score(y, self.fit_transform(X, l), metrics=metrics)
class BaseLDL(_BaseLDL, BaseEstimator):

    def __init__(self, random_state=None):
        super().__init__(random_state)
class BaseLE(_BaseLE, TransformerMixin, BaseEstimator):

    def __init__(self, random_state=None):
        super().__init__(random_state)
class _BaseDeep(nn.Module):
    def __init__(self,n_hidden=None,n_latent=None,random_state=None):
        super(_BaseDeep,self).__init__()
        if not random_state is None:
            torch.manual_seed(random_state)
        self._n_hidden=n_hidden
        self._n_latent=n_latent
    @staticmethod
    def _l2_reg(model):
        reg = 0.
        for name, param in model.named_parameters():
            if 'weight' in name:
                reg += torch.sum(param.pow(2))
        return reg / 2.0

    @staticmethod
    def _l1_reg(model):
        reg = 0.
        for name, param in model.named_parameters():
            if 'weight' in name:
                reg += torch.sum(param.abs())
        return reg
class BaseDeepLDL(_BaseLDL, _BaseDeep):

    def __init__(self, n_hidden=None, n_latent=None, random_state=None):
        _BaseLDL.__init__(self, random_state)
        _BaseDeep.__init__(self, n_hidden, n_latent, random_state)

    def fit(self, X, y):
        _BaseLDL.fit(self, X, y)
        self._X = torch.tensor(X, dtype=torch.float32)
        self._y = torch.tensor(y, dtype=torch.float32)
class BaseDeepLE(_BaseLE, _BaseDeep):

    def __init__(self, n_hidden=None, n_latent=None, random_state=None):
        _BaseLE.__init__(self, random_state)
        _BaseDeep.__init__(self, n_hidden, n_latent, random_state)

    def fit_transform(self, X, l):
        _BaseLE.fit_transform(self, X, l)
        self._X = torch.tensor(X, dtype=torch.float32)
        self._l = torch.tensor(l, dtype=torch.float32)
class DeepBFGS():
    def __init__(self):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #
        self.model_shapes = None
        self.n_tensors = None
        self.idx = None
        self.part = None

    def _assign_new_model_parameters(self, params_1d, model):
        start_idx = 0
        for param in model.parameters():
            numel = param.numel()
            new_param = params_1d[start_idx:start_idx + numel].view_as(param)
            param.data = new_param.clone().detach()
            start_idx += numel



    def _get_obj_func(self, model, loss_function, X, y):

        def _f(params_1d):
            self._assign_new_model_parameters(params_1d, model)


            loss = loss_function(X, y)

            model.zero_grad()
            loss.backward(retain_graph=True)
            grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
            grads = torch.cat([grad.view(-1) for grad in grads])

            return loss, grads

        return _f

    def _optimize_bfgs(self, model, loss_function, X, y, max_iterations):

        params_1d = torch.cat([param.flatten() for param in model.parameters()], dim=0).detach().requires_grad_()
        self._optimizer = optim.LBFGS([params_1d], max_iter=max_iterations)

        def closure():
            self._optimizer.zero_grad()
            loss, grads = self._get_obj_func(model, loss_function, X, y)(params_1d)
            loss.backward()
            print(loss)
            print('grads',grads)
            return loss

        self._optimizer.step(closure)


        self._assign_new_model_parameters(params_1d, model)


class BaseDeepLDLClassifier(BaseDeepLDL):
    def __init__(self, n_hidden=None, n_latent=None, random_state=None):
        super(BaseDeepLDLClassifier, self).__init__(n_hidden, n_latent, random_state)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def predict_proba(self, X):
        self._X = torch.tensor(X,dtype=torch.float32).to(self._device)
        #self._y = torch.tensor(y, dtype=torch.float32)

        return self._model(self._X)


    def predict(self, X):
        return torch.argmax(self.predict_proba(X), dim=1)

    def score(self, X, y, metrics=None):

        if metrics is None:
            metrics = ["zero_one_loss", "error_probability"]

        y_pred_proba = self.predict_proba(X)
        y_pred = self.predict(X)

        loss = torch.nn.CrossEntropyLoss()
        loss_value = loss(torch.tensor(y), torch.tensor(y_pred_proba)).item()

        error_prob = 1.0 - torch.sum(torch.tensor(y) == torch.tensor(y_pred_proba)).item() / len(y)

        scores = {}
        if "zero_one_loss" in metrics:
            scores["zero_one_loss"] = loss_value

        if "error_probability" in metrics:
            scores["error_probability"] = error_prob

        return scores
class BaseEnsemble(BaseLDL):

    def __init__(self, estimator, n_estimators=None, random_state=None):
        super().__init__(random_state)
        self._estimator = estimator
        self._n_estimators = n_estimators
        self._estimators = None

    def __len__(self):
        return len(self._estimators)

    def __getitem__(self, index):
        return self._estimators[index]

    def __iter__(self):
        return iter(self._estimators)