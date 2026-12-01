
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:  # barra de progresso opcional
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **_):
        return it


def _cabecalho(args):
    dataset, rel = args
    try:
        with Image.open(dataset / rel) as img:
            return rel, img.width, img.height, img.mode, img.format, ""
    except Exception as exc:  # regista o erro em vez de interromper
        return rel, None, None, None, None, f"{type(exc).__name__}: {exc}"


def ler_cabecalhos(dataset: Path, caminhos_relativos, n_threads: int = 16) -> pd.DataFrame:
    """Lê largura, altura, modo e formato de cada imagem (sem descodificar píxeis).

    A leitura usa várias threads porque o custo é dominado pela abertura dos
    ficheiros. Um cabeçalho legível NÃO prova que os píxeis estão íntegros.
    """
    dataset = Path(dataset)
    caminhos = list(caminhos_relativos)
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        res = list(tqdm(ex.map(_cabecalho, ((dataset, c) for c in caminhos), chunksize=64),
                        total=len(caminhos), desc="Cabeçalhos"))
    return pd.DataFrame(res, columns=["Caminho", "Largura", "Altura", "Modo", "Formato", "Erro"])


def cabecalhos_com_cache(dataset: Path, caminhos_relativos, ficheiro_cache: Path,
                         reexecutar: bool = False, n_threads: int = 16) -> tuple[pd.DataFrame, str]:
    """Reutiliza a tabela de cabeçalhos guardada se corresponder ao inventário atual.

    A cache só é aceite se contiver exatamente o mesmo conjunto de caminhos.
    Devolve (tabela, origem), em que origem descreve se foi lida ou recalculada.
    """
    caminhos = pd.Index(list(caminhos_relativos))
    ficheiro_cache = Path(ficheiro_cache)
    if ficheiro_cache.is_file() and not reexecutar:
        cache = pd.read_csv(ficheiro_cache, dtype={"Erro": "string"}, keep_default_na=False,
                            na_values={"Largura": [""], "Altura": [""]})
        if len(cache) == len(caminhos) and set(cache["Caminho"]) == set(caminhos):
            return cache, f"cache reutilizada ({ficheiro_cache.name}, validada contra o inventário atual)"
        origem = "cache inválida (inventário diferente) — recalculado"
    else:
        origem = "calculado nesta execução"
    tab = ler_cabecalhos(dataset, caminhos, n_threads=n_threads)
    tab.to_csv(ficheiro_cache, index=False, encoding="utf-8")
    return tab, origem


def entropia_shannon(pixels: np.ndarray) -> float:
    """Entropia de Shannon (bits) do histograma de intensidades de 8 bits."""
    hist = np.bincount(pixels.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def metricas_imagem(caminho: Path) -> dict:
    """Intensidade média, desvio-padrão, % de píxeis nulos, entropia, nº de níveis de cinzento distintos, hash MD5 dos píxeis, min/max e percentis."""
    with Image.open(caminho) as img:
        px = np.asarray(img)
    if px.dtype != np.uint8:
        raise ValueError(f"Tipo de dados inesperado ({px.dtype}) em {caminho}")
    p25, p50, p75, p95, p99 = np.percentile(px, [25, 50, 75, 95, 99])
    return {
        "Tipo_dados": str(px.dtype), "Bits_por_pixel": px.dtype.itemsize * 8,
        "Minimo": int(px.min()), "Maximo": int(px.max()),
        "Intensidade_media": float(px.mean()), "Desvio_padrao": float(px.std()),
        "Percentagem_zeros": float(100 * np.mean(px == 0)),
        "Entropia": entropia_shannon(px),
        "Niveis_distintos": int(np.unique(px).size),
        "Hash_md5": hashlib.md5(px.tobytes() + str(px.shape).encode()).hexdigest(),
        "P25": p25, "P50": p50, "P75": p75, "P95": p95, "P99": p99,
    }


def histograma_acumulado(dataset: Path, caminhos_relativos) -> np.ndarray:
    """Soma dos histogramas de 256 níveis de um conjunto de imagens."""
    hist = np.zeros(256, dtype=np.int64)
    for c in caminhos_relativos:
        with Image.open(Path(dataset) / c) as img:
            hist += np.bincount(np.asarray(img).ravel(), minlength=256)
    return hist


def miniatura(caminho: Path, lado: int = 64) -> np.ndarray:
    """Imagem reduzida (lado × lado), normalizada (média 0, desvio 1), para comparação entre exames."""
    with Image.open(caminho) as img:
        a = np.asarray(img.resize((lado, lado), Image.BILINEAR), dtype=float).ravel()
    return (a - a.mean()) / (a.std() + 1e-9)
