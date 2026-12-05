import subprocess

import modal

app = modal.App("mlops-labs-mlflow")
volume = modal.Volume.from_name("mlflow-data", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.13").pip_install(
    "mlflow>=3.18.0", "gunicorn"
)


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=86400,
    max_containers=1,
)
@modal.web_server(port=5000, startup_timeout=120)
def serve() -> None:
    subprocess.Popen(
        [
            "mlflow",
            "server",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
            "--workers",
            "1",
            "--backend-store-uri",
            "sqlite:////data/mlflow.db",
            "--serve-artifacts",
            "--artifacts-destination",
            "/data/mlruns",
            "--allowed-hosts",
            "*",
            "--cors-allowed-origins",
            "*",
        ]
    )
