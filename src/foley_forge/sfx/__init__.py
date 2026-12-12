"""Sound-effect library, taxonomy, CLAP embeddings, and matching."""

from .clap import (
    DEFAULT_CLAP_MODEL,
    ClapEmbedder,
    ClapUnavailableError,
    HuggingFaceClapEmbedder,
    clap_available,
    cosine_similarity,
    get_clap_embedder,
    normalize_embedding,
)
from .library import VALID_EMBEDDINGS_FORMATS, SFXAsset, SFXLibrary
from .matcher import match_event
from .taxonomy import ALL_LABELS, EVENTS, normalize_label, tags_for

__all__ = [
    "ALL_LABELS",
    "DEFAULT_CLAP_MODEL",
    "EVENTS",
    "VALID_EMBEDDINGS_FORMATS",
    "ClapEmbedder",
    "ClapUnavailableError",
    "HuggingFaceClapEmbedder",
    "SFXAsset",
    "SFXLibrary",
    "clap_available",
    "cosine_similarity",
    "get_clap_embedder",
    "match_event",
    "normalize_embedding",
    "normalize_label",
    "tags_for",
]
