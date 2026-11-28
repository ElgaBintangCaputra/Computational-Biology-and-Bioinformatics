FROM condaforge/mambaforge:latest

LABEL maintainer="NusantaraBGC Research Team"
LABEL description="Comparative Extreme Microbiome BGC Mining & RDKit Scaffold Novelty Pipeline"

WORKDIR /workspace

COPY environment.yml /workspace/environment.yml
RUN mamba env create -f /workspace/environment.yml && mamba clean -afy

ENV PATH=/opt/conda/envs/nusantarabgc/bin:$PATH

COPY . /workspace

CMD ["python", "run_all.py"]
