"""Etapa 4 - Registro estruturado das decisões metodológicas."""
from __future__ import annotations

import json
from pathlib import Path


class DecisionLog:
    """Acumula decisões (etapa, decisão, justificativa) e grava em JSON.

    Não grava data/hora de propósito: assim o log é idêntico entre
    execuções e pode ser comparado por hash (critério de consistência).
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries: list[dict] = []

    def record(self, etapa: str, decisao: str, justificativa: str) -> None:
        self.entries.append(
            {"etapa": etapa, "decisao": decisao, "justificativa": justificativa}
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )