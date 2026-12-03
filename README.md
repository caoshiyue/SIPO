# SIPO: Schema Induction-based Policy Optimization

## Abstract

Inferring other agents’ latent beliefs and adapting strategies accordingly through explicit and structured reasoning processes is a key capability for LLM agents in multi-agent strategic interactions. However, learning such structured partner-aware reasoning remains challenging: existing approaches either rely on largely unstructured contextual reasoning that fails to provide reliable structured supervision, or use predefined reasoning structures that cannot be optimized together with policy learning. To this end, we propose Schema Induction-based Policy Optimization (SIPO), a training framework that leverages schema induction to learn structured and optimizable partner-aware reasoning in LLMs. SIPO induces an empirical reasoning graph from interaction trajectories to provide structured reasoning supervision. The graph is continually refined with high-quality trajectories collected during task optimization, while the updated graph is further used to regularize the model’s reasoning chains, enabling structured reasoning learning and policy learning to improve together throughout optimization. Experiments on multiple strategic interaction benchmarks show that SIPO learns structured partner-aware reasoning capabilities that yield both strong strategic performance and robust generalization.

## Project Structure

`sotopia/`: main implementation and experiment scripts for the proposed method. The training, graph construction, data generation, and evaluation pipelines all live here. Please start with the documentation in this directory. The reported results are available under `sotopia/Sotopia results`. To avoid redundancy, only one trial from the multiple repeated experiments has been retained.
`PersuasiveToM/`: public benchmark code and zero-shot transfer evaluation outputs. The reported results are stored under `PersuasiveToM/final\\\_result 400/`.

The `sotopia/` directory contains the main method implementation, while `PersuasiveToM/` is used for zero-shot transfer validation on a public dataset.

