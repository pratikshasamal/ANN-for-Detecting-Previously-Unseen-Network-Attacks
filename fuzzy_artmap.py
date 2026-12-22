"""
fuzzy_artmap.py - Fuzzy ARTMAP in plain NumPy (supervised ART with match tracking).

Each category j is a hyper-box stored as weights w_j (complement-coded, length 2n).
  choice   T_j     = |I ^ w_j| / (alpha + |w_j|)      (which category is tried first)
  match    m_j     = |I ^ w_j| / |I|                  (compared with vigilance rho)
  update   w_j     = beta*(I ^ w_j) + (1-beta)*w_j
Each category carries a class label. If the winner resonates but has the wrong label,
vigilance is raised just above its match value (match tracking) and the search continues;
if nothing fits, a new category is committed. Learning never overwrites other categories,
which is why new classes can be added without forgetting old ones.
"""
import numpy as np


class FuzzyARTMAP:
    def __init__(self, n_features, rho=0.8, alpha=0.001, beta=1.0, eps=1e-4, capacity=512):
        self.n = n_features
        self.D = 2 * n_features
        self.rho = rho
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.W = np.ones((capacity, self.D), dtype=np.float32)
        self.labels = np.full(capacity, -1, dtype=np.int16)
        self.counts = np.zeros(capacity, dtype=np.int64)
        self.C = 0

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def complement(X):
        X = np.clip(np.asarray(X, dtype=np.float32), 0.0, 1.0)
        return np.hstack([X, 1.0 - X])

    def _grow(self):
        cap = self.W.shape[0] * 2
        W = np.ones((cap, self.D), dtype=np.float32)
        W[: self.C] = self.W[: self.C]
        lab = np.full(cap, -1, dtype=np.int16)
        lab[: self.C] = self.labels[: self.C]
        cnt = np.zeros(cap, dtype=np.int64)
        cnt[: self.C] = self.counts[: self.C]
        self.W, self.labels, self.counts = W, lab, cnt

    def _commit(self, I, label):
        if self.C == self.W.shape[0]:
            self._grow()
        self.W[self.C] = I
        self.labels[self.C] = label
        self.counts[self.C] = 1
        self.C += 1

    # ---- learning --------------------------------------------------------
    def learn_one(self, I, label):
        """I is already complement-coded. Returns the index of the category used."""
        if self.C == 0:
            self._commit(I, label)
            return 0
        W = self.W[: self.C]
        inter = np.minimum(W, I).sum(axis=1)
        match = inter / self.n
        T = inter / (self.alpha + W.sum(axis=1))
        rho = self.rho
        cand = np.argsort(-T)
        cand = cand[match[cand] >= rho]
        for j in cand:
            if match[j] < rho:
                continue
            if self.labels[j] == label:
                self.W[j] = self.beta * np.minimum(I, self.W[j]) + (1 - self.beta) * self.W[j]
                self.counts[j] += 1
                return int(j)
            rho = match[j] + self.eps          # match tracking
        self._commit(I, label)
        return self.C - 1

    def partial_fit(self, X, y):
        I = self.complement(X)
        for i in range(len(I)):
            self.learn_one(I[i], int(y[i]))

    def fit(self, X, y, seed=0, verbose=True):
        order = np.random.default_rng(seed).permutation(len(X))   # ART is order-dependent
        I = self.complement(X[order])
        y = np.asarray(y)[order]
        step = max(1, len(I) // 5)
        for i in range(len(I)):
            self.learn_one(I[i], int(y[i]))
            if verbose and (i + 1) % step == 0:
                print(f"    {i + 1:>7,}/{len(I):,} samples, {self.C:,} categories")
        return self

    # ---- inference -------------------------------------------------------
    def analyse(self, X, tau=0.0, chunk_elems=2e7):
        """
        For every sample return
          max_match : best match value over all categories (1 = inside a known box)
          win       : category with the highest choice value among those with match >= tau
          has       : True if at least one category has match >= tau (else 'unfamiliar')
        """
        N, C = len(X), self.C
        I = self.complement(X)
        W = self.W[:C]
        Wsum = W.sum(axis=1)
        max_match = np.empty(N, dtype=np.float32)
        win = np.zeros(N, dtype=np.int64)
        has = np.zeros(N, dtype=bool)
        b = max(1, int(chunk_elems // (C * self.D)))
        for s in range(0, N, b):
            inter = np.minimum(I[s:s + b, None, :], W[None, :, :]).sum(axis=2)
            match = inter / self.n
            T = inter / (self.alpha + Wsum)
            max_match[s:s + b] = match.max(axis=1)
            valid = match >= tau
            win[s:s + b] = np.where(valid, T, -np.inf).argmax(axis=1)
            has[s:s + b] = valid.any(axis=1)
        return max_match, win, has

    def label_of(self, win, has):
        return np.where(has, self.labels[win], -1)

    # ---- persistence -----------------------------------------------------
    def save(self, path):
        np.savez_compressed(path, W=self.W[: self.C], labels=self.labels[: self.C],
                            counts=self.counts[: self.C], rho=self.rho,
                            alpha=self.alpha, beta=self.beta)