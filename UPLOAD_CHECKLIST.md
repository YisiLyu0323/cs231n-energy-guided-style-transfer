# Public Release Checklist

This checklist is for keeping the GitHub version clean, reproducible, and useful for recruiters or technical reviewers.

## Include

- `README.md`
- `LICENSE`
- `requirements.txt`
- `src/`
- `docs/`
- `examples/`
- `method2_colab_runner.ipynb`
- `milestone3_method2_notes.md`

## Exclude

- Generated image batches
- Model checkpoints and Hugging Face caches
- Large zip files
- Local datasets
- Personal documents, resumes, transcripts, or credentials
- `.ipynb_checkpoints/`, `.DS_Store`, and other local noise

## Release Sanity Checks

Before pushing, run:

```bash
python -m py_compile src/*.py
```

For a GPU/Colab environment, run the notebook or a small command-line experiment with:

```bash
python src/run_method2_experiments.py \
  --pairs_csv examples/pairs_auto.csv \
  --output_dir method2_outputs \
  --max_pairs 2 \
  --steps 18 \
  --variants combined \
  --baseline_strength 0.55 \
  --baseline_ip_adapter_scale 0.6 \
  --prompt "" \
  --seed 0
```

The runner should keep baseline and guided settings matched unless the comparison is intentionally being changed.
