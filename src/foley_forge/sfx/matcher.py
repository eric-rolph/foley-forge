"""Match a detected event label to a sound-effect asset.

Supports two layers:

1. **Lexical matching** (default, zero ML deps): overlap between the event's
   taxonomy tags and each asset's tags (with a conservative partial-token fallback).
2. **Semantic CLAP matching** (opt-in via ``use_clap=True``): embeds the event
   phrase with a :class:`~foley_forge.sfx.clap.ClapEmbedder` and ranks assets by
   cosine similarity against precomputed audio embeddings stored at ``index-sfx``
   time. If an asset lacks a cached embedding or its cached model disagrees with
   the active CLAP model, the matcher can re-embed on the fly (when allowed) or
   fall back cleanly to lexical matching. If optional ``[clap]`` dependencies are
   absent, ``use_clap=True`` degrades gracefully to lexical matching.

Commercial runs exclude non-commercial (CC-BY-NC) assets and prefer CC0.
"""

from __future__ import annotations

from pathlib import Path

from ..models import SFXMatch
from .clap import (
    DEFAULT_CLAP_MODEL,
    ClapEmbedder,
    ClapUnavailableError,
    cosine_similarity,
    get_clap_embedder,
    normalize_embedding,
)
from .library import SFXAsset, SFXLibrary
from .taxonomy import tags_for

_FALLBACK_TAGS = ("impact", "whoosh", "thud", "hit")


def _lexical_score(event_tags: set[str], asset: SFXAsset) -> float:
    if not event_tags:
        return 0.0
    at = set(asset.tags)
    inter = event_tags & at
    if inter:
        score = len(inter) / len(event_tags)
    else:
        # Partial-token fallback, but only for longer tokens (so "car" doesn't match
        # "cardboard") and scored below the weakest exact-intersection so a partial
        # match never outranks a real tag hit.
        score = 0.0
        for e in event_tags:
            for a in at:
                if len(e) >= 5 and (e in a or a in e):
                    score = max(score, 0.25)
    return min(1.0, score)


def _event_query_text(label: str, query_text: str = "") -> str:
    clean = query_text.strip()
    if clean:
        return clean
    base = label.replace("_", " ").strip()
    extra = [t for t in tags_for(label) if t not in base.lower().split()]
    return " ".join([base, *extra]).strip() or label


_CLAP_RUNTIME_ERRORS = (
    ClapUnavailableError,
    OSError,
    ValueError,
    RuntimeError,
    ImportError,
)


def _match_clap(
    label: str,
    candidates: list[SFXAsset],
    min_score: float,
    embedder: ClapEmbedder,
    *,
    query_text: str = "",
    allow_on_the_fly_embed: bool = True,
    raise_on_clap_error: bool = False,
) -> SFXMatch | None:
    prompt = _event_query_text(label, query_text)
    try:
        raw_text_vec = embedder.embed_text(prompt)
    except _CLAP_RUNTIME_ERRORS:
        if raise_on_clap_error:
            raise
        return None
    text_vec = normalize_embedding(raw_text_vec)
    if not text_vec:
        return None
    target_dim = len(text_vec)
    target_model = str(embedder.model_id)

    scored: list[tuple[float, SFXAsset]] = []
    for asset in candidates:
        vec: list[float] | None = None
        if asset.has_valid_embedding(model_id=target_model, dim=target_dim):
            vec = asset.embedding
        elif allow_on_the_fly_embed and asset.path and Path(asset.path).is_file():
            try:
                raw_vec = embedder.embed_audio(asset.path)
            except _CLAP_RUNTIME_ERRORS:
                raw_vec = []
            normed = normalize_embedding(raw_vec)
            if normed and len(normed) == target_dim:
                asset.embedding = normed
                asset.embedding_model = target_model
                vec = normed

        if vec is None:
            continue
        raw_sim = cosine_similarity(text_vec, vec)
        if raw_sim <= 0.0:
            continue
        sim = min(1.0, raw_sim)
        scored.append((sim, asset))

    if not scored:
        return None

    scored.sort(key=lambda x: (x[0], -x[1].duration), reverse=True)
    best_score, best = scored[0]
    if best_score > 0.0 and best_score >= min_score:
        return _to_match(best, best_score, "clap")
    return None


def match_event(
    label: str,
    library: SFXLibrary,
    min_score: float = 0.2,
    commercial: bool = True,
    *,
    use_clap: bool = False,
    clap_embedder: ClapEmbedder | None = None,
    clap_model: str = DEFAULT_CLAP_MODEL,
    query_text: str = "",
    allow_on_the_fly_embed: bool = True,
    raise_on_clap_error: bool = False,
) -> SFXMatch | None:
    """Return the best SFX for an event label, or a fallback, or None if library empty."""
    candidates = [
        a for a in library.assets
        if not (commercial and a.is_noncommercial)
    ]
    if not candidates:
        return None

    if use_clap:
        embedder = clap_embedder
        if embedder is None:
            try:
                embedder = get_clap_embedder(model_id=clap_model)
            except _CLAP_RUNTIME_ERRORS:
                if raise_on_clap_error:
                    raise
                embedder = None
        if embedder is not None:
            clap_match = _match_clap(
                label,
                candidates,
                min_score,
                embedder,
                query_text=query_text,
                allow_on_the_fly_embed=allow_on_the_fly_embed,
                raise_on_clap_error=raise_on_clap_error,
            )
            if clap_match is not None:
                return clap_match

    event_tags = set(tags_for(label))
    scored = sorted(
        ((_lexical_score(event_tags, a), a) for a in candidates),
        key=lambda x: (x[0], -x[1].duration),
        reverse=True,
    )
    best_score, best = scored[0]

    if best_score >= min_score:
        return _to_match(best, best_score, "lexical")

    # Fallback: nearest generic impact/whoosh so every cue still gets a sound.
    fb_tags = set(_FALLBACK_TAGS)
    fb_scored = sorted(
        ((_lexical_score(fb_tags, a), a) for a in candidates),
        key=lambda x: x[0], reverse=True,
    )
    fb_score, fb = fb_scored[0]
    if fb_score > 0:
        return _to_match(fb, fb_score * 0.5, "fallback")
    # Last resort: first asset.
    return _to_match(candidates[0], 0.1, "fallback")


def _to_match(asset: SFXAsset, score: float, match_type: str) -> SFXMatch:
    return SFXMatch(
        asset_id=asset.id,
        name=asset.name,
        path=asset.path,
        license=asset.license,
        attribution=asset.attribution,
        score=round(float(score), 3),
        match_type=match_type,
        duration=asset.duration,
    )
