import torch
from torch import nn, optim
import torch.nn.functional as F
from LDL_algorithm.algorithm.base import BaseDeepLDL
from LDL_algorithm.algorithm.base import DeepBFGS
class RidgeRegression(BaseDeepLDL, DeepBFGS):
    def __init__(self, n_hidden=None, n_latent=None,beta=1e-5, fit_intercept=True, random_state=None):
        super().__init__(n_hidden, n_latent)
        self._beta = beta
        self._fit_intercept = fit_intercept
        self._random_state = random_state
        if self._random_state is not None:
            torch.manual_seed(self._random_state)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._coef = None
        self._intercept = None  # 初始化 intercept 属性
    def forward(self, X):
        input_tensor = torch.Tensor(X).to(self._device)
        return self._model(input_tensor)
    def _loss(self, X, y,sample_weight,lmd,mu,alpha):
        y_pred = self._model(X)

        criterion = nn.MSELoss( reduction='none')
        mse = criterion(y_pred,y).sum(dim=1)
        l2_reg = self._l2_reg(self._model)

        weighted_mes = sample_weight * mse   # 对mse进行加权
        weighted_loss = weighted_mes.sum()
        # 等式约束的拉格朗日项
        row_sums = y_pred.sum(dim=1)

        eq_constraint = row_sums - 1 # 对所有样本的约束求和
        eq_constraint_loss = torch.norm(eq_constraint) ** 2
        eq_term =(lmd *eq_constraint).sum()  # lmd 是标量

        ineq_term = -mu *(torch.clamp(y_pred, max=0)).sum()  # mu 是标量

        return weighted_loss/(X.shape[0])+ self._beta/(X.shape[0]) * l2_reg + eq_term/(X.shape[0]) +alpha/(X.shape[0])*eq_constraint_loss+ ineq_term/(X.shape[0])
    def fit(self, X, y, sample_weight,alpha=1e-2, max_iterations=50):
        super().fit(X, y)
        self._alpha = alpha
        self._X = torch.tensor(X, dtype=torch.float32).to(self._device)
        self._y = torch.tensor(y, dtype=torch.float32).to(self._device)

        self._sample_weight = torch.tensor(sample_weight, dtype=torch.float32).to(self._device)

        self.lmd = torch.zeros(self._X.shape[0], requires_grad=True, device=self._device)
        self.mu = torch.tensor(0.01, requires_grad=True, device=self._device)

        self._model = torch.nn.Linear(self._n_features, self._n_outputs)
        self._model.to(self._device)

        # 优化器
        optimizer = optim.LBFGS(self._model.parameters(),
                                max_iter=max_iterations)
        def closure():
            optimizer.zero_grad()
            loss = self._loss(self._X, self._y,self._sample_weight,self.lmd,self.mu,self._alpha)
            #print("loss",loss.shape)
            loss.backward()
            #print("loss",loss)
            return loss

        for _ in range(max_iterations):
            optimizer.step(closure)
            with torch.no_grad():
                row_sums = self._model(self._X).sum(axis=1)
                self.lmd+= self._alpha * (row_sums - 1)

        self._coef = self._model.weight.detach().cpu().numpy()
        if self._fit_intercept:
            self._intercept = self._model.bias.detach().cpu().numpy()
        else:
            self._intercept = 0.0  # 如果不拟合截距，设为0

    def predict(self, X):
        with torch.no_grad():
            input_tensor = torch.tensor(X, dtype=torch.float32).to(self._device)
            return self._model(input_tensor)
    def score(self, X,y,sample_weight=None):
        self._X = torch.tensor(X, dtype=torch.float32).to(self._device)
        self._y = torch.tensor(y, dtype=torch.float32).to(self._device)
        with torch.no_grad():
            y_pred = self.predict(X)
            y_min=torch.mean(self._y, dim=0)
            y_min=F.softmax(y_min, dim=0)
            #print("y_min",y_min)
            ss_total=F.kl_div(y_min.log(),self._y)
            #print(ss_total)
            ss_residual = F.kl_div(y_pred.log(),self._y)
            #print(ss_residual)
            r2_score = 1 - (ss_residual / ss_total)
        return r2_score.item()

    @property
    def u_(self):
        return self.lmd
    @property
    def coef_(self):
        return self._coef

    @property
    def intercept_(self):
        return self._intercept