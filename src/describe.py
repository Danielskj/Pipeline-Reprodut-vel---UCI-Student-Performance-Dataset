"""Etapa 3 - Análise descritiva: tabelas de estatísticas, frequências e visualizações."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sem janela: funciona em qualquer ambiente
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.decisions import DecisionLog

ETAPA = "3-analise-descritiva"
# Remove o campo "Software" dos metadados do PNG (varia com a versão do matplotlib)
SAVE_KW = {"dpi": 120, "bbox_inches": "tight", "metadata": {"Software": None}}


def _numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        rows.append(
            {
                "variavel": c,
                "n": int(s.count()),
                "media": s.mean(),
                "mediana": s.median(),
                "desvio_padrao": s.std(),
                "minimo": s.min(),
                "q1": q1,
                "q3": q3,
                "iqr": q3 - q1,
                "maximo": s.max(),
            }
        )
    return pd.DataFrame(rows).round(4)


def _frequency_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        counts = df[c].value_counts(dropna=False)
        for cat, n in sorted(counts.items(), key=lambda kv: str(kv[0])):
            rows.append(
                {
                    "variavel": c,
                    "categoria": "(ausente)" if pd.isna(cat) else str(cat),
                    "contagem": int(n),
                    "percentual": round(100 * n / len(df), 2),
                }
            )
    return pd.DataFrame(rows)


def _histograms(df: pd.DataFrame, cols: list[str], label: str, path: Path) -> None:
    ncols = min(4, len(cols))
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        s = df[c].dropna()
        sns.histplot(s, ax=ax, discrete=s.nunique() <= 20)
        ax.set_title(c)
        ax.set_xlabel("")
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    fig.suptitle(f"Distribuição das variáveis numéricas — {label}")
    fig.tight_layout()
    fig.savefig(path, **SAVE_KW)
    plt.close(fig)


def _boxplots(df: pd.DataFrame, target: str, by: list[str], label: str, path: Path) -> None:
    ncols = min(4, len(by))
    nrows = math.ceil(len(by) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax, c in zip(axes.flat, by):
        sns.boxplot(data=df, x=c, y=target, ax=ax)
        ax.set_title(f"{target} por {c}")
    for ax in list(axes.flat)[len(by):]:
        ax.set_visible(False)
    fig.suptitle(f"Boxplots de {target} — {label}")
    fig.tight_layout()
    fig.savefig(path, **SAVE_KW)
    plt.close(fig)


def _scatterplots(df: pd.DataFrame, pairs: list[list[str]], label: str, path: Path) -> None:
    ncols = min(3, len(pairs))
    nrows = math.ceil(len(pairs) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows), squeeze=False)
    for ax, (x, y) in zip(axes.flat, pairs):
        sns.scatterplot(data=df, x=x, y=y, alpha=0.4, ax=ax)
        ax.set_title(f"{y} vs {x}")
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    fig.suptitle(f"Gráficos de dispersão — {label}")
    fig.tight_layout()
    fig.savefig(path, **SAVE_KW)
    plt.close(fig)


def describe(cleaned: dict[str, pd.DataFrame], config: dict, log: DecisionLog) -> None:
    pre = config["preprocessing"]
    desc = config.get("descriptive", {})
    tables_dir = Path(config["paths"]["tables"])
    figures_dir = Path(config["paths"]["figures"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    for label, df in cleaned.items():
        numeric = [c for c in pre.get("numeric_ranges", {}) if c in df.columns]
        categorical = [
            c
            for c in list(pre.get("binary_columns", {})) + list(pre.get("nominal_columns", []))
            if c in df.columns
        ]

        # Tabelas
        _numeric_summary(df, numeric).to_csv(
            tables_dir / f"descritiva_numericas_{label}.csv", index=False, lineterminator="\n"
        )
        _frequency_table(df, categorical).to_csv(
            tables_dir / f"frequencias_{label}.csv", index=False, lineterminator="\n"
        )
        log.record(
            ETAPA,
            f"[{label}] Estatísticas descritivas (média, mediana, desvio padrão, quartis e IQR) para "
            f"{len(numeric)} variáveis numéricas e distribuições de frequência para {len(categorical)} categóricas.",
            "Análise de caráter descritivo, sem testes inferenciais. Valores arredondados a 4 casas "
            "para evitar diferenças numéricas triviais entre ambientes.",
        )

        # Gráficos
        main = [c for c in desc.get("main_numeric", numeric) if c in df.columns]
        target = desc.get("target")
        by = [c for c in desc.get("boxplot_by", []) if c in df.columns]
        pairs = [
            p for p in desc.get("scatter_pairs", []) if len(p) == 2 and all(c in df.columns for c in p)
        ]
        made = []
        if main:
            _histograms(df, main, label, figures_dir / f"{label}_histogramas.png")
            made.append(f"histogramas de {len(main)} variáveis")
        if target in df.columns and by:
            _boxplots(df, target, by, label, figures_dir / f"{label}_boxplots.png")
            made.append(f"boxplots de {target} por {', '.join(by)}")
        if pairs:
            _scatterplots(df, pairs, label, figures_dir / f"{label}_dispersao.png")
            made.append("dispersão: " + ", ".join(f"{y} x {x}" for x, y in pairs))
        log.record(
            ETAPA,
            f"[{label}] Visualizações geradas: " + "; ".join(made) + "." if made else f"[{label}] Nenhuma visualização configurada.",
            "Variáveis escolhidas na seção 'descriptive' da configuração; as demais continuam nas tabelas.",
        )