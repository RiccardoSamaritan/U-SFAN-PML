"""Library code for the BayesianExoAdaptation project (flattened from the
former code_v2/src/ + amazon_reviews/*.py, plus bayesian.py/im_adapt.py/toy.py
restored from git history for notebooks/02_synthetic_track.ipynb, the only
consumer of the original torch-native Laplace/IM-adaptation implementation).

An actual package (not a namespace package) so that `im_adapt.py` and
`toy.py`'s relative import (`from .bayesian import ...`) resolves.
"""
