"""Explicit opt-in learner; retain old model bytes and checkpoint state schema."""

import torch

from learning_2048.afterstate.local_fast import search
from learning_2048.afterstate.search import choose
from scripts.phase716_learning import LocalLearner, LocalNetwork


class FastLocalNetwork(LocalNetwork):
    def __init__(self, raw):
        super().__init__(raw)
        # Pure integer algebra, independent of weights; no value cache survives an update.
        self.register_buffer("local_offsets", self.offsets - self.cells[self.patterns], False)

    def local_features(self, active):
        w1, b1 = self.layers[:2]
        local_ids = active[:, self.patterns] + self.local_offsets
        return torch.tanh(w1[local_ids].sum(dim=2) + b1)


class FastLocalLearner(LocalLearner):
    def __init__(self, lineage, plan):
        super().__init__(lineage, plan)
        self.online = FastLocalNetwork(self.initial)
        self.target = FastLocalNetwork(self.initial).requires_grad_(False).eval()
        self.parameters = self.online.arrays()
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=plan["learning_rate"], foreach=False
        )

    def act(self, choices):
        legal = choices[2]
        if self.exploration.random() < self.plan["epsilon"]:
            self.random_actions += 1
            return int(self.exploration.choice(legal.nonzero()[0]))
        return choose(search(choices, self.parameters, 1)[0], legal)
