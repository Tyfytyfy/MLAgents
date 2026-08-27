import numpy as np


class ThompsonStrategyBandit:
    def __init__(self):
        self.strategies = ['HYPERPARAMETERS', 'ALGORITHM_SELECTION', 'feature_selection', 'scaling_method',
                           'encoding_method', 'class_balancing']
        self.reset()

    def reset(self):
        self.alpha = np.ones(len(self.strategies))
        self.beta = np.ones(len(self.strategies))

    def to_dict(self):
        return {
            'alpha': self.alpha.tolist(),
            'beta': self.beta.tolist()
        }

    def from_dict(self, d):
        self.alpha = np.array(d['alpha'])
        self.beta = np.array(d['beta'])

    def select_strategy(self):
        samples = [np.random.beta(self.alpha[i], self.beta[i]) for i in range(len(self.strategies))]
        return self.strategies[np.argmax(samples)]

    def update(self, strategy, reward):
        idx = self.strategies.index(strategy)
        normalized = (reward + 1) / 2  # [-1,1] -> [0,1]
        self.alpha[idx] += normalized
        self.beta[idx] += (1 - normalized)