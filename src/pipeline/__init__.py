"""Parser & Normalizer Pipeline.

A modular ingestion pipeline: parse -> clean -> normalize -> chunk -> embed ->
store -> retrieve -> answer. All stages work without external services; the AI
layer is enabled by adding an API key to .env later.
"""

from .models import Chunk, Element, NormalizedRecord, PipelineResult

__all__ = ["Chunk", "Element", "NormalizedRecord", "PipelineResult"]
__version__ = "0.1.0"
