
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

CORES_GRUPO = {"3mm": "#315F87", "6mm": "#D18C45"}
CORES_MODALIDADE = {"OCT": "#4C72B0", "OCTA": "#C44E52"}


def aplicar_estilo() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.25, "legend.frameon": False,
        "font.family": "DejaVu Sans",
    })


def numero_pt(n) -> str:
    """Formata inteiros com espaço como separador de milhares (norma portuguesa)."""
    return f"{int(n):,}".replace(",", " ")


def numero_en(n) -> str:
    """Formata inteiros com vírgula como separador de milhares (figuras em inglês)."""
    return f"{int(n):,}"


def eixo_milhares(ax, eixo: str = "y") -> None:
    """Separador de milhares (vírgula) nos valores do eixo, como nas figuras em inglês."""
    from matplotlib.ticker import StrMethodFormatter
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def exportar_figura(fig, pasta: Path, nome: str) -> None:
    """Guarda a figura em PNG (300 dpi) e PDF vetorial com o mesmo nome."""
    for ext in ("png", "pdf"):
        fig.savefig(Path(pasta) / f"{nome}.{ext}", bbox_inches="tight", dpi=300)
