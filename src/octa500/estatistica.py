
from __future__ import annotations

import math

import numpy as np
import pandas as pd

try:
    from scipy import stats as _st
except ImportError:  # pragma: no cover
    _st = None


# --- funções auxiliares (apenas usadas sem SciPy) ---------------------------------
def _gammaincc(a: float, x: float) -> float:
    """Função gama incompleta superior regularizada Q(a, x)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:  # série
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(10_000):
            ap += 1; d *= x / ap; s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - gln)
    b = x + 1 - a; c = 1e300; d = 1 / b; h = d  # fração contínua
    for i in range(1, 10_000):
        an = -i * (i - a); b += 2
        d = an * d + b; d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c; c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d; delta = d * c; h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def _rankdata(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


# --- testes -----------------------------------------------------------------------
def qui_quadrado(tabela: pd.DataFrame, n_permutacoes: int = 0, semente: int = 42) -> dict:
    """Teste de independência do qui-quadrado de Pearson numa tabela de contingência.

    Devolve estatística, graus de liberdade, valor-p (assintótico), V de Cramér,
    percentagem de células com frequência esperada < 5 e, opcionalmente, um valor-p
    por permutação (robusto quando há frequências esperadas baixas).
    """
    obs = np.asarray(tabela, dtype=float)
    n = obs.sum()
    esp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / n
    chi2 = float(((obs - esp) ** 2 / esp).sum())
    gl = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    p = float(_st.chi2.sf(chi2, gl)) if _st else _gammaincc(gl / 2, chi2 / 2)
    res = {"Qui_quadrado": chi2, "gl": gl, "p": p,
           "V_Cramer": math.sqrt(chi2 / (n * (min(obs.shape) - 1))),
           "Pct_celulas_esperado_<5": float(100 * (esp < 5).mean()), "n": int(n)}
    if n_permutacoes:
        # reconstrói as observações individuais e permuta a variável das colunas
        linhas = np.repeat(np.arange(obs.shape[0]), obs.sum(1).astype(int))
        colunas = np.concatenate([np.repeat(np.arange(obs.shape[1]), obs[i].astype(int))
                                  for i in range(obs.shape[0])])
        rng = np.random.default_rng(semente)
        cont = 0
        for _ in range(n_permutacoes):
            t = np.zeros_like(obs)
            np.add.at(t, (linhas, rng.permutation(colunas)), 1)
            cont += ((t - esp) ** 2 / esp).sum() >= chi2 - 1e-12
        res["p_permutacao"] = (cont + 1) / (n_permutacoes + 1)
        res["Permutacoes"] = n_permutacoes
    return res


def mann_whitney(a, b) -> dict:
    """Teste U de Mann-Whitney bilateral e tamanho do efeito (correlação rank-biserial).

    r_rb = 2·U_a/(n_a·n_b) − 1, entre −1 e 1; positivo quando a tende a ser maior que b.
    """
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if _st:
        r = _st.mannwhitneyu(a, b, alternative="two-sided")
        u, p = float(r.statistic), float(r.pvalue)
    else:
        rk = _rankdata(np.concatenate([a, b]))
        u = float(rk[:na].sum() - na * (na + 1) / 2)
        _, t = np.unique(np.concatenate([a, b]), return_counts=True)
        n = na + nb
        sd = math.sqrt(na * nb / 12 * ((n + 1) - (t ** 3 - t).sum() / (n * (n - 1))))
        z = (abs(u - na * nb / 2) - 0.5) / sd if sd > 0 else 0.0
        p = math.erfc(z / math.sqrt(2))
    return {"n_a": na, "n_b": nb, "Mediana_a": float(np.median(a)), "Mediana_b": float(np.median(b)),
            "U": u, "p": p, "r_rank_biserial": 2 * u / (na * nb) - 1}


def kruskal_wallis(grupos: dict) -> dict:
    """Teste H de Kruskal-Wallis (com correção de empates) e tamanho do efeito ε² = H/(n−1)."""
    amostras = [np.asarray(v, dtype=float) for v in grupos.values()]
    n = sum(len(a) for a in amostras)
    if _st:
        r = _st.kruskal(*amostras)
        h, p = float(r.statistic), float(r.pvalue)
    else:
        tudo = np.concatenate(amostras)
        rk = _rankdata(tudo); i = 0; soma = 0.0
        for a in amostras:
            soma += rk[i:i + len(a)].sum() ** 2 / len(a); i += len(a)
        h = 12 / (n * (n + 1)) * soma - 3 * (n + 1)
        _, t = np.unique(tudo, return_counts=True)
        h /= 1 - (t ** 3 - t).sum() / (n ** 3 - n)
        p = _gammaincc((len(amostras) - 1) / 2, h / 2)
    return {"H": float(h), "gl": len(amostras) - 1, "p": float(p), "epsilon2": float(h / (n - 1)), "n": n}


def formatar_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
