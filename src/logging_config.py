import logging
from logging.handlers import RotatingFileHandler


def configurar_logging(project_root):
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s"
    )

    console = logging.StreamHandler()
    console.setFormatter(
        logging.Formatter("%(levelname)s %(message)s")
    )

    file_handler = RotatingFileHandler(
        logs_dir / "entrenamiento.log",
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(file_handler)

    return logger