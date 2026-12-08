# Contributing

Please use GitHub Issues for questions and reproducible bug reports. Include the
MAISE version, Python version, operating system, installation command, and a small
example that reproduces the issue. Do not include confidential input data.

Create a branch for each change and open a pull request with a short description
and the validation performed. Add tests for changed computational behavior and
update the relevant API documentation or tutorial.

After following the installation guide, install the development tools:

```bash
python -m pip install -e '.[map,infer,plot,dev,docs]'
python -m pytest
python -m build
python -m twine check dist/*
python -m sphinx -W -b html docs docs/_build/html
```

The optional PyG sampler is installed separately as described in the installation
guide. The test suite marks sampler-dependent tests with `mapping`.
