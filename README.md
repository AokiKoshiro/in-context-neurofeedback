# In-Context Neurofeedback

Investigating whether LLMs can control their own internal representations through privileged access to them using neurofeedback.

## Setup

```bash
uv sync
uv pip install vllm-lens==1.1.0 --torch-backend=auto  # this may take a while
```

## Run Experiments

```bash
uv run -m src.preprocess        # Download and preprocess datasets (SST, ETHICS commonsense, True-False dataset)
uv run -m src.cache_activations # Cache activations of LLM for training probe
uv run -m src.train_probe       # Train a linear probe on cached activations
uv run -m src.neurofeedback     # Run main neurofeedback experiment
uv run -m src.plot              # Plot results
uv run -m src.hypothesis_test   # Paired t-test & McNemar test with BH correction
```

You can change the experimental settings by editing yaml files in `config/` or specifying them as command line arguments.

```bash
uv run -m src.neurofeedback \
    dataset=commonsense \
    model.name="Qwen/Qwen3-8B" \
    model.layer=17 \
    neurofeedback.score_type=label_0
```

(Hydra's multirun may cause errors during vLLM initialization. We recommend avoiding it when you run `cache_activations.py` and `neurofeedback.py`.)
