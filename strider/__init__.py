"""STRIDER classifies transients from their Roman prism spectra.

For each transient it gives the probability of each of 15 classes, the redshift with its range, the peak date and the
class confidence. `load_model` loads a model and `load_example` the bundled example; `Model.classify` classifies one
transient and `Model.classify_many` many; `read_results` reads a results file back as a table. On the command line,
``strider classify --help`` lists the options.
"""

from .io import Classification, Spectrum, Transient, load_example, read_results, select
from .model import Model, load_model

__all__ = ["load_model", "load_example", "select", "read_results", "Model", "Spectrum", "Transient", "Classification"]

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"
