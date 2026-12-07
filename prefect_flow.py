from pathlib import Path
import subprocess, sys
from prefect import flow, task

ROOT=Path(__file__).resolve().parent

@task(name="Generate-versioned-datasets")
def generate():
    subprocess.run([sys.executable,"src/generate_data.py"],cwd=ROOT,check=True)

@task(name="Train-and-evaluate-models")
def train():
    subprocess.run([sys.executable,"src/train.py"],cwd=ROOT,check=True)

@flow(name="Network-Latency-MLOps-Pipeline")
def network_latency_pipeline():
    generate()
    train()

if __name__=="__main__":
    network_latency_pipeline()
