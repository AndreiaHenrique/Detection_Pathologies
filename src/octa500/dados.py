
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

import pandas as pd

from .config import (EXAMES_POR_GRUPO, GRUPOS, IMAGENS_POR_SEQUENCIA,
                     PROJECOES, REPRESENTACOES, SEQUENCIAS)

COLUNAS_MANIFESTO = ["ID", "Grupo", "Disease", "Age", "Sex", "OS/OD",
                     "Representacao", "Caminho"]
_PARTE = re.compile(r"^OCTA_(3mm|6mm)_part(\d+)$")


# ---------------------------------------------------------------------------
# Inventário
# ---------------------------------------------------------------------------
def listar_ficheiros(dataset: Path) -> pd.DataFrame:
    """Lista todos os ficheiros do dataset (caminho relativo POSIX, ordenado)."""
    dataset = Path(dataset)
    registos = []
    for raiz, _, ficheiros in os.walk(dataset):
        for nome in ficheiros:
            rel = PurePosixPath(Path(raiz, nome).relative_to(dataset).as_posix())
            partes = rel.parts
            registos.append({
                "Grupo": partes[0] if len(partes) > 1 else "",
                "Parte": partes[1] if len(partes) > 2 else "",
                "Formato": rel.suffix.lower() or "[sem extensão]",
                "Caminho": str(rel),
            })
    df = pd.DataFrame(registos, columns=["Grupo", "Parte", "Formato", "Caminho"])
    return df.sort_values("Caminho", ignore_index=True)


def classificar_imagem(caminho_relativo: str) -> dict:
    """Classifica uma imagem BMP a partir do caminho relativo.

    Devolve um dicionário com Grupo, Parte, Representacao, ID, Corte e Motivo
    (Motivo é vazio quando a classificação é válida).
    """
    p = PurePosixPath(caminho_relativo)
    partes = p.parts
    res = {"Grupo": None, "Parte": None, "Representacao": None,
           "ID": None, "Corte": None, "Motivo": ""}
    if p.suffix.lower() != ".bmp":
        res["Motivo"] = "não é BMP"
        return res
    if len(partes) != 6:
        res["Motivo"] = f"profundidade inesperada ({len(partes)} níveis)"
        return res
    grupo, parte, sub, tipo, pasta, ficheiro = partes
    m = _PARTE.match(parte)
    if grupo not in GRUPOS or m is None or m.group(1) != grupo or sub != f"OCTA_{grupo}":
        res["Motivo"] = "grupo/parte/subpasta não reconhecidos"
        return res
    res.update(Grupo=grupo, Parte=parte)
    stem = PurePosixPath(ficheiro).stem
    if tipo in SEQUENCIAS:
        if not (pasta.isdigit() and stem.isdigit()):
            res["Motivo"] = "sequência sem pasta/ficheiro numéricos"
            return res
        res.update(Representacao=tipo, ID=int(pasta), Corte=int(stem))
    elif tipo == "Projection Maps":
        if pasta not in PROJECOES or not stem.isdigit():
            res["Motivo"] = "projeção não reconhecida ou nome não numérico"
            return res
        res.update(Representacao=pasta, ID=int(stem), Corte=0)
    else:
        res["Motivo"] = f"pasta de representação desconhecida: {tipo}"
    return res


def inventariar_imagens(ficheiros: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classifica todas as imagens BMP de ``listar_ficheiros``.

    Devolve (imagens_classificadas, nao_classificadas).
    """
    bmp = ficheiros.loc[ficheiros["Formato"] == ".bmp", "Caminho"]
    tab = pd.DataFrame([classificar_imagem(c) for c in bmp])
    tab.insert(0, "Caminho", bmp.to_numpy())
    validas = tab["Motivo"] == ""
    imagens = tab.loc[validas].drop(columns="Motivo").astype(
        {"ID": "int64", "Corte": "int64"}).reset_index(drop=True)
    nao_classificadas = tab.loc[~validas, ["Caminho", "Motivo"]].reset_index(drop=True)
    return imagens, nao_classificadas


# ---------------------------------------------------------------------------
# Metadados
# ---------------------------------------------------------------------------
def carregar_metadados(dataset: Path) -> pd.DataFrame:
    """Lê e consolida os ficheiros ``Text labels.xlsx`` (um por grupo).

    Normaliza apenas espaços e maiúsculas nas variáveis categóricas;
    não preenche nem altera valores.
    """
    dataset = Path(dataset)
    ficheiros = sorted(dataset.rglob("Text labels.xlsx"))
    tabelas = []
    for f in ficheiros:
        grupo = f.relative_to(dataset).parts[0]
        if grupo not in GRUPOS:
            raise ValueError(f"Grupo não reconhecido para {f}")
        t = pd.read_excel(f, sheet_name="Sheet1")
        t["Grupo"] = grupo
        t["Ficheiro_origem"] = f.relative_to(dataset).as_posix()
        tabelas.append(t)
    if not tabelas:
        raise FileNotFoundError("Nenhum ficheiro 'Text labels.xlsx' encontrado.")
    meta = pd.concat(tabelas, ignore_index=True)
    for c in ["Sex", "OS/OD", "Disease"]:
        meta[c] = meta[c].astype("string").str.strip().str.upper()
    return meta


# ---------------------------------------------------------------------------
# Manifesto
# ---------------------------------------------------------------------------
def construir_manifesto(imagens: pd.DataFrame, metadados: pd.DataFrame) -> pd.DataFrame:
    """Associa cada imagem classificada ao registo clínico do mesmo (ID, Grupo).

    A ligação exige correspondência exata de ID **e** grupo de aquisição
    (``validate='many_to_one'`` impede que uma imagem herde dois registos).
    Imagens sem metadados não são eliminadas silenciosamente: o resultado
    mantém-nas com valores clínicos ausentes para serem detetadas na validação.
    """
    meta = metadados[["ID", "Grupo", "Disease", "Age", "Sex", "OS/OD"]]
    m = imagens.merge(meta, on=["ID", "Grupo"], how="left", validate="many_to_one")
    ordem_rep = {r: i for i, r in enumerate(REPRESENTACOES)}
    m["_rep"] = m["Representacao"].map(ordem_rep)
    m = m.sort_values(["Disease", "Grupo", "ID", "_rep", "Corte"], ignore_index=True)
    return m[COLUNAS_MANIFESTO + ["Corte"]]


def validar_manifesto(manifesto: pd.DataFrame, imagens: pd.DataFrame,
                      nao_classificadas: pd.DataFrame, metadados: pd.DataFrame,
                      total_bmp_disco: int, dataset: Path | None = None,
                      verificar_existencia: bool = True) -> pd.DataFrame:
    """Executa as validações obrigatórias e devolve uma tabela-resumo.

    Cada linha contém a verificação, o valor observado, o valor esperado
    e o estado (OK/FALHA). Os valores esperados derivam da documentação do
    OCTA-500 e dos próprios metadados; nunca são usados para preencher dados.
    """
    linhas = []

    def reg(n, verificacao, observado, esperado):
        linhas.append({"N": n, "Verificacao": verificacao, "Observado": observado,
                       "Esperado": esperado,
                       "Estado": "OK" if observado == esperado else "FALHA"})

    ids_img = set(zip(imagens["Grupo"], imagens["ID"]))
    ids_meta = set(zip(metadados["Grupo"], metadados["ID"]))
    esperado_total = sum(EXAMES_POR_GRUPO[g] * (2 * IMAGENS_POR_SEQUENCIA[g] + len(PROJECOES))
                         for g in GRUPOS)

    # 1. Quantidade total
    reg(1, "Ficheiros BMP no disco", int(total_bmp_disco), esperado_total)
    reg(1, "Linhas do manifesto", len(manifesto), int(total_bmp_disco))
    # 2. Não classificados
    reg(2, "Ficheiros BMP não classificados", len(nao_classificadas), 0)
    # 3-4. Correspondência de IDs
    reg(3, "IDs nas imagens sem metadados", len(ids_img - ids_meta), 0)
    reg(4, "IDs nos metadados sem imagens", len(ids_meta - ids_img), 0)
    reg(4, "IDs distintos no manifesto", manifesto["ID"].nunique(), metadados["ID"].nunique())
    reg(4, "IDs presentes em mais de um grupo",
        int((imagens.groupby("ID")["Grupo"].nunique() > 1).sum()), 0)
    # 5. Imagens por grupo/representação/exame
    cont = manifesto.groupby(["Grupo", "ID", "Representacao"]).size().unstack(fill_value=0)
    cont = cont.reindex(columns=list(REPRESENTACOES), fill_value=0)
    for g in GRUPOS:
        cg = cont.loc[g] if g in cont.index.get_level_values(0) else cont.iloc[0:0]
        n = IMAGENS_POR_SEQUENCIA[g]
        reg(5, f"{g}: exames com {n} cortes OCT e {n} OCTA",
            int(((cg["OCT"] == n) & (cg["OCTA"] == n)).sum()), EXAMES_POR_GRUPO[g])
        tot = manifesto[manifesto["Grupo"] == g].groupby("ID").size()
        reg(5, f"{g}: exames com {2 * n + len(PROJECOES)} imagens no total",
            int((tot == 2 * n + len(PROJECOES)).sum()), EXAMES_POR_GRUPO[g])
    reg(5, "Representações distintas", manifesto["Representacao"].nunique(), len(REPRESENTACOES))
    # 6. Correspondência OCT/OCTA (mesmos índices de corte, contíguos 1..N)
    seq = manifesto[manifesto["Representacao"].isin(SEQUENCIAS)]
    cortes = seq.groupby(["Grupo", "ID", "Representacao"])["Corte"].agg(["min", "max", "count", "nunique"])
    n_esp = cortes.index.get_level_values("Grupo").map(IMAGENS_POR_SEQUENCIA)
    contiguos = ((cortes["min"] == 1) & (cortes["max"] == n_esp) &
                 (cortes["count"] == n_esp) & (cortes["nunique"] == n_esp))
    reg(6, "Sequências com cortes contíguos 1..N", int(contiguos.sum()), 2 * len(ids_meta))
    pares = seq.groupby(["Grupo", "ID", "Corte"])["Representacao"].nunique()
    reg(6, "Cortes OCT sem corte OCTA homólogo (ou vice-versa)", int((pares != 2).sum()), 0)
    # 7. Seis projeções por exame
    proj = cont[list(PROJECOES)]
    reg(7, "Exames com as seis projeções (1 imagem cada)", int((proj == 1).all(axis=1).sum()), len(ids_meta))
    # 8. Duplicações
    reg(8, "Caminhos duplicados", int(manifesto["Caminho"].duplicated().sum()), 0)
    reg(8, "Entradas duplicadas (grupo, ID, representação, corte)",
        int(manifesto.duplicated(["Grupo", "ID", "Representacao", "Corte"]).sum()), 0)
    # 9. Diagnóstico ↔ identificador
    reg(9, "Imagens sem diagnóstico", int(manifesto["Disease"].isna().sum()), 0)
    reg(9, "IDs com mais de um diagnóstico no manifesto",
        int((manifesto.groupby("ID")["Disease"].nunique() > 1).sum()), 0)
    diag = manifesto.drop_duplicates("ID").set_index("ID")["Disease"]
    ref = metadados.set_index("ID")["Disease"]
    comuns = diag.index.intersection(ref.index)
    reg(9, "IDs com diagnóstico diferente dos metadados",
        int((diag.loc[comuns].astype(str) != ref.loc[comuns].astype(str)).sum()), 0)
    # 10. Existência dos caminhos
    if verificar_existencia and dataset is not None:
        exist = verificar_caminhos(dataset, manifesto["Caminho"])
        reg(10, "Caminhos ausentes de uma nova listagem do disco", exist["ausentes_listagem"], 0)
        reg(10, f"Caminhos inexistentes na verificação direta ({exist['modo']})",
            exist["falhas_diretas"], 0)
    return pd.DataFrame(linhas)


def verificar_caminhos(dataset: Path, caminhos, amostra: int | None = 5000,
                       semente: int = 42) -> dict:
    """Confirma que os caminhos relativos existem no dataset.

    1. Compara TODOS os caminhos com uma nova listagem do disco (independente
       da listagem usada para construir o manifesto).
    2. Verifica diretamente com ``Path.is_file()`` uma amostra aleatória
       reprodutível (ou todos os caminhos, se ``amostra=None``).
    """
    dataset = Path(dataset)
    caminhos = pd.Series(list(caminhos), dtype="string")
    listagem = set(listar_ficheiros(dataset)["Caminho"])
    ausentes = int((~caminhos.isin(listagem)).sum())
    if amostra is None or amostra >= len(caminhos):
        alvo, modo = caminhos, f"todos os {len(caminhos)} caminhos"
    else:
        alvo, modo = caminhos.sample(n=amostra, random_state=semente), f"amostra de {amostra}"
    falhas = int(sum(not (dataset / c).is_file() for c in alvo))
    return {"ausentes_listagem": ausentes, "falhas_diretas": falhas, "modo": modo}
