# Reporting problems

This is a one-off research repository, so active feature development and versioned releases are not planned.

Please use issues for reproducibility problems, incorrect outputs, broken scripts, or unclear documentation. Include:

- the command you ran;
- the operating system, Python version, and relevant dependency versions;
- the complete error message;
- a minimal description of the input schema, without publishing titles, abstracts, API keys, or other sensitive material.

Do not submit large datasets, model weights, source abstracts, credentials, or local paths. Report security-sensitive information privately as described in `SECURITY.md`.

For small corrections, you may open a pull request. Before submitting one, run:

```bash
python -m pip install -r requirements-dev.txt
python -m compileall scripts-local scripts-cluster
python -m pytest
```
