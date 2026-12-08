"""Ponto de entrada único: executa a pipeline de ponta a ponta."""
import argparse

import yaml

from src.decisions import DecisionLog
from src.describe import describe
from src.ingest import ingest
from src.preprocess import preprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline reprodutível de análise de dados educacionais")
    parser.add_argument("--config", default="config/student_performance.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    log = DecisionLog(config["paths"]["decisions_log"])

    dfs = ingest(config, log)
    clean = preprocess(dfs, config, log)
    describe(clean, config, log)

    for label, df in clean.items():
        print(f"{label}: {df.shape[0]} linhas x {df.shape[1]} colunas")

    log.save()
    print(f"Log de decisões salvo em {config['paths']['decisions_log']}")


if __name__ == "__main__":
    main()