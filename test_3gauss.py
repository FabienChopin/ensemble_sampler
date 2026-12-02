"""Cas test 2D : posterior = 3 gaussiennes.
Référence par acceptation-rejet depuis le prior, comparée à ES-MDA.

Problème inverse :
    prior       x ~ N(0, s^2 I)
    modèle      g(x) = L_k^{-1} (x - mu_k),   k = centre le plus proche de x
    donnée      d_obs = 0,  bruit C_D = I
=> vraisemblance dans la cellule k : exp(-1/2 (x-mu_k)^T C_k^{-1} (x-mu_k)),  C_k = L_k L_k^T
=> posterior = prior x vraisemblance = mélange de 3 gaussiennes (centres bien séparés).
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------------- cas test ----------------
s = 3.0                                         # écart-type du prior
MU = np.array([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]])
C = np.array([[[0.30, 0.15], [0.15, 0.20]],
              [[0.20, -0.10], [-0.10, 0.30]],
              [[0.40, 0.00], [0.00, 0.10]]])
Linv = np.linalg.inv(np.linalg.cholesky(C))     # L_k^{-1}
d_obs = np.zeros(2)


def g(X):
    """X: (N,2) -> (N,2)"""
    k = np.argmin(((X[:, None, :] - MU[None]) ** 2).sum(-1), axis=1)
    return np.einsum("nij,nj->ni", Linv[k], X - MU[k])


def sample_prior(n):
    return s * rng.standard_normal((n, 2))


# ---------------- posterior analytique (pour vérif) ----------------
def gauss_pdf(X, m, S):
    D = X - m
    return np.exp(-0.5 * np.einsum("ni,ij,nj->n", D, np.linalg.inv(S), D)) / (2 * np.pi * np.sqrt(np.linalg.det(S)))


P0 = s**2 * np.eye(2)
post_m, post_S, post_w = [], [], []
for k in range(3):
    Sk = np.linalg.inv(np.linalg.inv(P0) + np.linalg.inv(C[k]))
    post_S.append(Sk)
    post_m.append(Sk @ np.linalg.solve(C[k], MU[k]))
    post_w.append(gauss_pdf(MU[k][None], np.zeros(2), P0 + C[k])[0] * 2 * np.pi * np.sqrt(np.linalg.det(C[k])))
post_w = np.array(post_w) / sum(post_w)


def post_pdf(X):
    return sum(w * gauss_pdf(X, m, S) for w, m, S in zip(post_w, post_m, post_S))


# ---------------- acceptation-rejet ----------------
def rejection(n_prop):
    X = sample_prior(n_prop)
    r = g(X) - d_obs
    lik = np.exp(-0.5 * (r**2).sum(1))          # max = 1
    return X[rng.uniform(size=n_prop) < lik]


# ---------------- ES-MDA ----------------
def es_mda(Ne, Na):
    X = sample_prior(Ne)
    alphas = [Na] * Na                          # sum(1/alpha) = 1
    CD = np.eye(2)
    for a in alphas:
        G = g(X)
        D = d_obs + np.sqrt(a) * rng.standard_normal((Ne, 2))   # données perturbées (C_D = I)
        Xa, Ga = X - X.mean(0), G - G.mean(0)
        Cxd = Xa.T @ Ga / (Ne - 1)
        Cdd = Ga.T @ Ga / (Ne - 1)
        K = Cxd @ np.linalg.inv(Cdd + a * CD)
        X = X + (D - G) @ K.T
    return X


if __name__ == "__main__":
    Xr = rejection(2_000_000)
    Xe = es_mda(Ne=2000, Na=4)
    print(f"rejet : {len(Xr)} acceptés ({len(Xr)/2e6:.2%})")
    print("poids analytiques :", np.round(post_w, 3))
    k_r = np.argmin(((Xr[:, None] - MU) ** 2).sum(-1), 1)
    k_e = np.argmin(((Xe[:, None] - MU) ** 2).sum(-1), 1)
    print("poids rejet       :", np.round(np.bincount(k_r, minlength=3) / len(Xr), 3))
    print("poids ES-MDA      :", np.round(np.bincount(k_e, minlength=3) / len(Xe), 3))

    xx, yy = np.meshgrid(np.linspace(-6, 6, 300), np.linspace(-6, 6, 300))
    zz = post_pdf(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    Xp = sample_prior(2000)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for ax, (pts, title) in zip(axs, [(Xp, "Prior"), (Xr[:5000], "Acceptation-rejet"), (Xe, "ES-MDA (Na=4)")]):
        ax.contour(xx, yy, zz, levels=8, colors="k", linewidths=0.7)
        ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.4)
        ax.set_title(title)
        ax.set_aspect("equal")
    axs[0].set_xlim(-6, 6); axs[0].set_ylim(-6, 6)
    plt.tight_layout()
    plt.savefig("test_3gauss.png", dpi=120)
    print("figure -> test_3gauss.png")
