"""Automated Japanese-to-Traditional Chinese manga translation system."""

from .cli import main
from .models import PageState, ProjectState, Region
from .pipeline import MangaPipeline

__all__ = ["MangaPipeline", "PageState", "ProjectState", "Region", "main"]
