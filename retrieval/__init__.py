"""
Retrieval package.

Azure Search components are loaded lazily.
"""

from .embeddings import embeddings

__all__ = [
    "embeddings",
]
