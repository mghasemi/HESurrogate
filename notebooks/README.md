# Example notebooks

Three executed-and-verified examples. The full description, the traps they document and the
claims they make live in the docs page — keep one source of truth:

**→ [`docs/notebooks.md`](../docs/notebooks.md)**

```bash
env -u PYTHONPATH ./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
    --stdout notebooks/01_fhe_tabular_classification.ipynb > /dev/null
```

The notebooks ship **without stored outputs**; "verified" here means "executed headlessly by
the author with `allow_errors=False`, 0 errors", not "here is the executed file". Everything
they write goes to a temporary directory: this folder holds only the `.ipynb` files and this
README.
