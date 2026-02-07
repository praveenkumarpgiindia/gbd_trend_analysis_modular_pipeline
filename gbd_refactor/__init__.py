"""GBD notebook refactor.

File Organization
- io.py: file/network IO
- transform.py: cleaning + filtering + aggregation helpers
- analysis.py: modelling + slope calculations
- plots.py: figure generation
- tables.py: table generation + formatting
- main.py: end-to-end orchestration

The goal is to replicate outputs from Working_Notebook_2_Updated.ipynb.
"""

from .main import run_pipeline, PipelineConfig

__all__ = ["run_pipeline", "PipelineConfig"]
