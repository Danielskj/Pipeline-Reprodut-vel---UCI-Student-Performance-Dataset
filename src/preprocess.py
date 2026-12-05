"""Etapa 2 - Pré-processamento, verificações de qualidade e checagem de reidentificação."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.decisions import DecisionLog

ETAPA = "2-preprocessamento"


def _out_of_domain(df: pd.DataFrame, cfg: dict) -> dict[str, int]:
    """Conta valores fora do domínio declarado (faixas numéricas e pares binários)."""
    result: dict[str, int] = {}
    for col, (lo, hi) in cfg.get("numeric_ranges", {}).items():
        if col in df.columns:
            result[col] = int(((df[col] < lo) | (df[col] > hi)).sum())
    for col, pair in cfg.get("binary_columns", {}).items():
        if col in df.columns:
            result[col] = int((df[col].notna() & ~df[col].isin(pair)).sum())
    return result


def _convert_types(label: str, df: pd.DataFrame, cfg: dict, log: DecisionLog) -> pd.DataFrame:
    numeric = [c for c in cfg.get("numeric_ranges", {}) if c in df.columns]
    categorical = [
        c
        for c in list(cfg.get("binary_columns", {})) + list(cfg.get("nominal_columns", []))
        if c in df.columns
    ]

    coerced: dict[str, int] = {}
    for col in numeric:
        before = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        diff = int(df[col].isna().sum()) - before
        if diff:
            coerced[col] = diff

    trimmed = 0
    for col in categorical:
        s = df[col].astype("string")
        stripped = s.str.strip()
        trimmed += int((s != stripped).fillna(False).sum())
        df[col] = stripped.astype("category")

    detalhe = []
    if coerced:
        detalhe.append(
            "valores não numéricos convertidos em ausente: "
            + ", ".join(f"{c} ({n})" for c, n in coerced.items())
        )
    if trimmed:
        detalhe.append(f"{trimmed} valores categóricos com espaços extras corrigidos")
    log.record(
        ETAPA,
        f"[{label}] Tipos padronizados: {len(numeric)} colunas numéricas e "
        f"{len(categorical)} categóricas."
        + (" Ajustes: " + "; ".join(detalhe) + "." if detalhe else " Nenhum ajuste de conteúdo necessário."),
        "Tipos explícitos evitam erros silenciosos nas estatísticas e gráficos das etapas seguintes.",
    )
    return df


def _check_missing_and_duplicates(label: str, df: pd.DataFrame, cfg: dict, log: DecisionLog) -> pd.DataFrame:
    # Valores ausentes
    missing = df.isna().sum()
    total = int(missing.sum())
    policy = cfg.get("missing_policy", "keep")
    if total == 0:
        log.record(
            ETAPA,
            f"[{label}] Nenhum valor ausente encontrado; nenhuma imputação aplicada.",
            "Não há lacunas a tratar.",
        )
    else:
        cols = ", ".join(f"{c} ({int(n)})" for c, n in missing[missing > 0].items())
        if policy == "drop_rows":
            n_before = len(df)
            df = df.dropna().reset_index(drop=True)
            log.record(
                ETAPA,
                f"[{label}] Valores ausentes em: {cols}. {n_before - len(df)} linhas removidas.",
                "Política 'drop_rows' definida na configuração.",
            )
        else:
            log.record(
                ETAPA,
                f"[{label}] Valores ausentes em: {cols}. Linhas mantidas, sem imputação.",
                "Análise descritiva: ausências são reportadas, não preenchidas, para não introduzir valores artificiais.",
            )

    # Duplicatas
    dups = int(df.duplicated().sum())
    dpolicy = cfg.get("duplicates_policy", "keep")
    if dups == 0:
        log.record(ETAPA, f"[{label}] Nenhuma linha duplicada encontrada.", "Não há duplicatas a tratar.")
    elif dpolicy == "drop":
        df = df.drop_duplicates().reset_index(drop=True)
        log.record(
            ETAPA,
            f"[{label}] {dups} linhas duplicadas removidas.",
            "Política 'drop' definida na configuração.",
        )
    else:
        log.record(
            ETAPA,
            f"[{label}] {dups} linhas duplicadas encontradas e mantidas.",
            "Sem identificador único de registro, linhas idênticas podem ser casos distintos legítimos.",
        )
    return df


def _check_domain(label: str, df: pd.DataFrame, cfg: dict, log: DecisionLog) -> pd.DataFrame:
    problems = {c: n for c, n in _out_of_domain(df, cfg).items() if n > 0}
    if problems:
        txt = ", ".join(f"{c} ({n})" for c, n in problems.items())
        log.record(
            ETAPA,
            f"[{label}] Valores fora do domínio esperado em: {txt}. Valores sinalizados, não alterados.",
            "Sem fonte para corrigir os valores, a alteração seria arbitrária; a ocorrência fica registrada.",
        )
    else:
        log.record(
            ETAPA,
            f"[{label}] Todos os valores dentro do domínio esperado (faixas numéricas e categorias binárias).",
            "Domínios definidos na configuração a partir da documentação do dataset.",
        )
    return df


def _check_reidentification(label: str, df: pd.DataFrame, cfg: dict, log: DecisionLog) -> None:
    keywords = {k.lower() for k in cfg.get("identifier_keywords", [])}
    suspicious = [c for c in df.columns if keywords & set(re.split(r"[_\W]+", c.lower()))]
    if suspicious:
        log.record(
            ETAPA,
            f"[{label}] Colunas com nome sugestivo de identificador direto: {', '.join(suspicious)}.",
            "Requer revisão manual antes de qualquer divulgação (LGPD).",
        )
    else:
        log.record(
            ETAPA,
            f"[{label}] Nenhuma coluna com nome sugestivo de identificador direto (nome, CPF, e-mail etc.).",
            "Verificação por palavras-chave nos nomes das colunas, conforme aspectos éticos (LGPD).",
        )

    quasi = [c for c in cfg.get("quasi_identifiers", []) if c in df.columns]
    if quasi:
        sizes = df.groupby(quasi, observed=True, dropna=False).size()
        k_min = int(sizes.min())
        unicos = int((sizes == 1).sum())
        pct = 100 * unicos / len(df)
        log.record(
            ETAPA,
            f"[{label}] Risco de reidentificação por quase-identificadores ({', '.join(quasi)}): "
            f"menor grupo com {k_min} registro(s); {unicos} registro(s) únicos ({pct:.1f}%).",
            "Indicador aproximado (k-anonimato): grupos pequenos indicam combinações raras. "
            "Os dados já foram anonimizados pelos autores originais.",
        )


def _encode(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    enc = df.copy()
    for col, (a, b) in cfg.get("binary_columns", {}).items():
        if col in enc.columns:
            enc[col] = enc[col].astype("string").map({a: 0, b: 1}).astype("Int64")
    nominal = [c for c in cfg.get("nominal_columns", []) if c in enc.columns]
    if nominal:
        enc = pd.get_dummies(enc, columns=nominal, dtype=int)
    return enc


def _quality_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fora = _out_of_domain(df, cfg)
    return pd.DataFrame(
        {
            "variavel": df.columns,
            "tipo": [str(df[c].dtype) for c in df.columns],
            "ausentes": [int(df[c].isna().sum()) for c in df.columns],
            "valores_unicos": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "fora_do_dominio": [fora.get(c, "") for c in df.columns],
        }
    )


def preprocess(dfs: dict[str, pd.DataFrame], config: dict, log: DecisionLog) -> dict[str, pd.DataFrame]:
    cfg = config["preprocessing"]
    processed_dir = Path(config["paths"]["processed"])
    tables_dir = Path(config["paths"]["tables"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    if len(dfs) > 1:
        log.record(
            ETAPA,
            "Cada arquivo é processado como dataset independente; a pipeline não cruza registros entre arquivos.",
            config["dataset"].get(
                "overlap_note",
                "O cruzamento exigiria uma regra específica do dataset, o que reduziria a generalidade da pipeline.",
            ),
        )

    declared = (
        set(cfg.get("numeric_ranges", {}))
        | set(cfg.get("binary_columns", {}))
        | set(cfg.get("nominal_columns", []))
        | set(cfg.get("quasi_identifiers", []))
    )

    cleaned: dict[str, pd.DataFrame] = {}
    for label, raw in dfs.items():
        df = raw.copy()
        absent = sorted(c for c in declared if c not in df.columns)
        if absent:
            log.record(
                ETAPA,
                f"[{label}] Colunas previstas na configuração e ausentes no arquivo: {', '.join(absent)}.",
                "Essas colunas foram ignoradas nas verificações.",
            )
        undeclared = [c for c in df.columns if c not in declared]
        if undeclared:
            log.record(
                ETAPA,
                f"[{label}] Colunas sem regra na configuração (mantidas como estão): {', '.join(undeclared)}.",
                "Sem regra declarada, a pipeline não altera nem valida essas colunas.",
            )

        df = _convert_types(label, df, cfg, log)
        df = _check_missing_and_duplicates(label, df, cfg, log)
        df = _check_domain(label, df, cfg, log)
        _check_reidentification(label, df, cfg, log)

        encoded = _encode(df, cfg)
        log.record(
            ETAPA,
            f"[{label}] Gerada versão codificada: colunas binárias em 0/1 e nominais em variáveis indicadoras (one-hot). "
            "A versão com rótulos originais é mantida para a análise descritiva.",
            "Codificação só é necessária para usos numéricos posteriores; rótulos originais são mais legíveis em tabelas e gráficos.",
        )

        df.to_csv(processed_dir / f"{label}.csv", index=False, lineterminator="\n")
        encoded.to_csv(processed_dir / f"{label}_encoded.csv", index=False, lineterminator="\n")
        _quality_table(df, cfg).to_csv(
            tables_dir / f"qualidade_{label}.csv", index=False, lineterminator="\n"
        )
        cleaned[label] = df
    return cleaned