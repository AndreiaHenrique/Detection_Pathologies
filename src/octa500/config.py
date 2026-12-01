
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

GRUPOS = ("3mm", "6mm")
SEQUENCIAS = ("OCT", "OCTA")
PROJECOES = (
    "OCT(FULL)", "OCT(ILM_OPL)", "OCT(OPL_BM)",
    "OCTA(FULL)", "OCTA(ILM_OPL)", "OCTA(OPL_BM)",
)
REPRESENTACOES = SEQUENCIAS + PROJECOES
ORDEM_DOENCAS_FREQ = ("NORMAL", "OTHERS", "DR", "AMD", "CNV", "CSC", "RVO")

# Valores de referência descritos pelos autores do OCTA-500 (Li et al., 2024).
# São usados apenas para COMPARAR com o que é efetivamente lido do disco.
IMAGENS_POR_SEQUENCIA = {"3mm": 304, "6mm": 400}
EXAMES_POR_GRUPO = {"3mm": 200, "6mm": 300}


def encontrar_raiz_projeto(inicio: Path | None = None) -> Path:
    """Sobe na árvore de diretórios até encontrar a pasta com ``src/octa500``."""
    inicio = (inicio or Path.cwd()).resolve()
    for pasta in (inicio, *inicio.parents):
        if (pasta / "src" / "octa500").is_dir():
            return pasta
    raise FileNotFoundError(
        "Raiz do projeto não encontrada (pasta com src/octa500). "
        "Abre o VS Code na pasta tese-octa500."
    )


@dataclass(frozen=True)
class Caminhos:
    projeto: Path
    dataset: Path
    resultados: Path
    figuras: Path
    tabelas: Path

    def absoluto(self, caminho_relativo: str) -> Path:
        """Reconstrói o caminho absoluto de uma imagem do manifesto."""
        return self.dataset / caminho_relativo


def obter_caminhos(inicio: Path | None = None, criar_resultados: bool = True) -> Caminhos:
    projeto = encontrar_raiz_projeto(inicio)
    dataset = Path(os.environ.get("OCTA500_DATASET", projeto.parent / "OCTA-500")).resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(
            f"Dataset não encontrado em {dataset}. Define a variável de ambiente "
            "OCTA500_DATASET ou coloca a pasta OCTA-500 ao lado do projeto."
        )
    resultados = projeto / "results"
    caminhos = Caminhos(projeto, dataset, resultados,
                        resultados / "figures", resultados / "tables")
    if criar_resultados:
        caminhos.figuras.mkdir(parents=True, exist_ok=True)
        caminhos.tabelas.mkdir(parents=True, exist_ok=True)
    return caminhos
