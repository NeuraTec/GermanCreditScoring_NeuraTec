from pathlib import Path
import pandas as pd
import yaml

def cargar_config(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def cargar_datos(ruta_csv, logger):
    logger.info("Cargando dataset desde %s", ruta_csv)
    df = pd.read_csv(ruta_csv)
    df.columns = df.columns.str.strip()
    logger.info("Dataset cargado. Shape: %s", df.shape)
    return df

def save_fig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
