"""Leakage-free match, temporal, and player splits for behavioural datasets (§2.8, §7.7)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from pydantic import BaseModel, ConfigDict

from player_model.behaviour.extractor import (
    _normalize_behaviour_cohort,
    _raw_profile_from_examples,
)
from player_model.behaviour.schemas import (
    BehaviouralDataset,
    ContextualBehaviourExample,
    PlayerBehaviouralProfile,
)
from player_model.ingestion.schemas import (
    IngestedDatasetBundle,
    PlayerIdentityRecord,
)


class BehaviouralSplitResult(BaseModel):
    """Disjoint train/validation/test partitions preserving split provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split_strategy: str
    train: BehaviouralDataset
    validation: BehaviouralDataset
    test: BehaviouralDataset


def _identities_from_dataset(dataset: BehaviouralDataset) -> tuple[PlayerIdentityRecord, ...]:
    return tuple(
        PlayerIdentityRecord(
            player_id=prof.player_id,
            player_name=prof.player_name,
            team_id=prof.team_id,
            team_name=prof.team_id,
            competition=prof.competition,
            season=prof.season,
            primary_position=prof.canonical_role.value,
            canonical_role=prof.canonical_role,
        )
        for prof in dataset.player_profiles
    )


def _rebuild_profiles_for_examples(
    base_dataset: BehaviouralDataset,
    subset_examples: Sequence[ContextualBehaviourExample],
) -> tuple[PlayerBehaviouralProfile, ...]:
    if not subset_examples:
        return ()
    by_player: dict[tuple[str, str], list[ContextualBehaviourExample]] = defaultdict(list)
    for ex in subset_examples:
        by_player[(ex.player_id, ex.team_id)].append(ex)

    dummy_bundle = IngestedDatasetBundle(
        provenance=base_dataset.source_references,
        matches=(),
        identities=_identities_from_dataset(base_dataset),
        season_stats=(),
        events=(),
    )
    raw = [
        _raw_profile_from_examples(ident, by_player[(ident.player_id, ident.team_id)], dummy_bundle, base_dataset.config)
        for ident in dummy_bundle.identities
        if (ident.player_id, ident.team_id) in by_player
    ]
    return _normalize_behaviour_cohort(raw, base_dataset.config) if raw else ()


def _subset_dataset(
    base_dataset: BehaviouralDataset,
    examples: Sequence[ContextualBehaviourExample],
    *,
    recompute_profiles: bool,
) -> BehaviouralDataset:
    ordered_matches = tuple(
        dict.fromkeys(ex.match_id for ex in examples)
    )
    profiles = (
        _rebuild_profiles_for_examples(base_dataset, examples)
        if recompute_profiles
        else ()
    )
    return BehaviouralDataset(
        competition=base_dataset.competition,
        season=base_dataset.season,
        config=base_dataset.config,
        source_references=base_dataset.source_references,
        transformation_version=base_dataset.transformation_version,
        match_ids=ordered_matches,
        examples=tuple(examples),
        player_profiles=profiles,
    )


def _split_by_key(
    dataset: BehaviouralDataset,
    *,
    strategy: str,
    key_fn: Callable[[ContextualBehaviourExample], str],
    val_keys: Iterable[str],
    test_keys: Iterable[str],
) -> BehaviouralSplitResult:
    val_set = set(val_keys)
    test_set = set(test_keys)
    if val_set & test_set:
        raise ValueError(f"Validation and test {strategy} identifiers must be disjoint.")

    train_ex = [ex for ex in dataset.examples if key_fn(ex) not in val_set and key_fn(ex) not in test_set]
    val_ex = [ex for ex in dataset.examples if key_fn(ex) in val_set]
    test_ex = [ex for ex in dataset.examples if key_fn(ex) in test_set]
    result = BehaviouralSplitResult(
        split_strategy=strategy,
        train=_subset_dataset(dataset, train_ex, recompute_profiles=True),
        validation=_subset_dataset(dataset, val_ex, recompute_profiles=False),
        test=_subset_dataset(dataset, test_ex, recompute_profiles=False),
    )
    assert_disjoint_splits(result)
    return result


def split_behaviour_by_matches(
    dataset: BehaviouralDataset,
    *,
    val_match_ids: Iterable[str] = (),
    test_match_ids: Iterable[str] = (),
) -> BehaviouralSplitResult:
    """Partition dataset by match_id; derive train fingerprints strictly from train matches."""
    return _split_by_key(
        dataset,
        strategy="match",
        key_fn=lambda ex: ex.match_id,
        val_keys=val_match_ids,
        test_keys=test_match_ids,
    )


def split_behaviour_temporal(
    dataset: BehaviouralDataset,
    *,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> BehaviouralSplitResult:
    """Partition dataset chronologically across and within matches (§7.7)."""
    if not (0.0 < train_fraction < 1.0) or val_fraction < 0.0 or (train_fraction + val_fraction) >= 1.0:
        raise ValueError("Fractions must satisfy 0 < train_fraction, train + val < 1.0.")

    match_order = {mid: idx for idx, mid in enumerate(dataset.match_ids)}
    ordered = sorted(
        dataset.examples,
        key=lambda ex: (
            match_order.get(ex.match_id, len(match_order)),
            ex.period,
            ex.timestamp_seconds,
            ex.example_id,
        ),
    )
    n_total = len(ordered)
    n_train = int(n_total * train_fraction)
    n_val = int(n_total * (train_fraction + val_fraction))
    result = BehaviouralSplitResult(
        split_strategy="temporal",
        train=_subset_dataset(dataset, ordered[:n_train], recompute_profiles=True),
        validation=_subset_dataset(dataset, ordered[n_train:n_val], recompute_profiles=False),
        test=_subset_dataset(dataset, ordered[n_val:], recompute_profiles=False),
    )
    assert_disjoint_splits(result)
    return result


def split_behaviour_by_players(
    dataset: BehaviouralDataset,
    *,
    val_player_ids: Iterable[str] = (),
    test_player_ids: Iterable[str] = (),
) -> BehaviouralSplitResult:
    """Hold out specific players for generalization evaluation (Experiment E8)."""
    return _split_by_key(
        dataset,
        strategy="player",
        key_fn=lambda ex: ex.player_id,
        val_keys=val_player_ids,
        test_keys=test_player_ids,
    )


def assert_disjoint_splits(split: BehaviouralSplitResult) -> None:
    """Assert zero example overlap across splits and strategy-specific separation."""
    train_ids = {ex.example_id for ex in split.train.examples}
    val_ids = {ex.example_id for ex in split.validation.examples}
    test_ids = {ex.example_id for ex in split.test.examples}
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise AssertionError("Leakage detected: overlapping example_ids across splits.")

    if split.split_strategy == "match":
        tr_m = {ex.match_id for ex in split.train.examples}
        va_m = {ex.match_id for ex in split.validation.examples}
        te_m = {ex.match_id for ex in split.test.examples}
        if (tr_m & va_m) or (tr_m & te_m) or (va_m & te_m):
            raise AssertionError("Leakage detected: overlapping match_ids in match split.")
    elif split.split_strategy == "player":
        tr_p = {ex.player_id for ex in split.train.examples}
        va_p = {ex.player_id for ex in split.validation.examples}
        te_p = {ex.player_id for ex in split.test.examples}
        if (tr_p & va_p) or (tr_p & te_p) or (va_p & te_p):
            raise AssertionError("Leakage detected: overlapping player_ids in player split.")
