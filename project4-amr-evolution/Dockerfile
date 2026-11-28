FROM python:3.11-slim

LABEL maintainer="Computational Biology & Bioinformatics Portfolio"
LABEL description="Project 4: Evolutionary Dynamics of AMR, Collateral Sensitivity Steering, and Global Crisis LHS"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "run_all.py"]
