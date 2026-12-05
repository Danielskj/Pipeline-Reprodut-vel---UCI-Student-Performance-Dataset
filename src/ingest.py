"""Etapa 1 - Importação dos dados e registro de versão (manifesto)."""
from __future__ import annotations

import hashlib
import io
import json
import platform
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.decisions import DecisionLog


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract(data: bytes, dest: Path, wanted: set[str]) -> None:
    """Extrai só os arquivos desejados, inclusive de zips aninhados."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in wanted:
                (dest / name).write_bytes(zf.read(member))
            elif name.lower().endswith(".zip"):
                _extract(zf.read(member), dest, wanted)


def _download(url: str, dest: Path, wanted: set[str]) -> None:
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = resp.read()
    _extract(data, dest, wanted)


def ingest(config: dict, log: DecisionLog) -> dict[str, pd.DataFrame]:
    ds = config["dataset"]
    raw_dir = Path(config["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    names = [f["name"] for f in ds["files"]]

    # 1) Obtenção dos arquivos (download só se estiverem ausentes)
    missing = [n for n in names if not (raw_dir / n).exists()]
    origem = "arquivos já presentes em data/raw"
    if missing:
        url = ds.get("source_url")
        if not url:
            raise FileNotFoundError(f"Faltam {missing} em {raw_dir} e não há source_url.")
        try:
            _download(url, raw_dir, set(missing))
        except Exception as exc:
            raise FileNotFoundError(
                f"Falha no download ({exc}). Baixe manualmente {missing} "
                f"e coloque em {raw_dir}/."
            ) from exc
        still = [n for n in names if not (raw_dir / n).exists()]
        if still:
            raise FileNotFoundError(f"Arquivos não encontrados no download: {still}")
        origem = f"download de {url}"

    # 2) Manifesto de versão (hash + data de obtenção)
    manifest_path = Path(config["paths"]["manifest"])
    current = {n: sha256_file(raw_dir / n) for n in names}
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_hashes = {f["name"]: f["sha256"] for f in saved["files"]}
        if saved_hashes != current:
            raise RuntimeError(
                "Os arquivos em data/raw diferem do manifesto registrado. "
                "Os dados brutos devem permanecer imutáveis."
            )
    else:
        manifest = {
            "dataset": ds["name"],
            "citation": ds.get("citation"),
            "source_url": ds.get("source_url"),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "files": [
                {
                    "name": n,
                    "sha256": current[n],
                    "size_bytes": (raw_dir / n).stat().st_size,
                }
                for n in names
            ],
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    log.record(
        "1-importacao",
        f"Fonte dos dados: {origem}. Hash SHA-256 e data de obtenção registrados em manifest.json.",
        "Garante rastreabilidade da fonte e detecta alteração nos dados brutos.",
    )

    # 3) Leitura com parâmetros vindos da configuração
    dfs: dict[str, pd.DataFrame] = {}
    for f in ds["files"]:
        df = pd.read_csv(
            raw_dir / f["name"], sep=ds["separator"], encoding=ds["encoding"]
        )
        dfs[f["label"]] = df
        log.record(
            "1-importacao",
            f"{f['name']} lido como '{f['label']}': {df.shape[0]} linhas x {df.shape[1]} colunas.",
            f"Separador '{ds['separator']}' e encoding '{ds['encoding']}' definidos na configuração.",
        )
    return dfs