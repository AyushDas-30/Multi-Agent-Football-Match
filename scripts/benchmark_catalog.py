"""Benchmark CatalogService reload, season-aware lookup latency, and concurrency (Backlog item 7)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import time

from backend.services.catalog_service import CatalogService
from player_model.features.per90 import PlayerFeatureRow
from player_model.ingestion.schemas import DataProvenance, RawSeasonStatsRecord
from player_model.profiles.schemas import (
    PlayerProfile,
    PlayerProfileCohort,
    ProfileDataQuality,
    ProfileGenerationConfig,
)
from player_model.profiles.storage import save_player_profiles
from simulation.player_state import PlayerRole


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _build_synthetic_five_league_data(root: Path, clubs: int = 96, squad_size: int = 25, seasons: tuple[str, ...] = ("2025/26", "2026/27")) -> int:
    total = 0
    for season in seasons:
        prov = DataProvenance(
            provider="synthetic_bench",
            source_url_or_id=f"bench:{season}",
            retrieval_date="2026-12-19",
            competition="Top 5 Benchmark",
            season=season,
            data_version="1.0",
            license_reference="synthetic-benchmark",
            is_synthetic_test_fixture=True,
        )
        profiles: list[PlayerProfile] = []
        for c in range(clubs):
            tid = f"clb_{c:03d}"
            for p in range(squad_size):
                pid = f"ply_{c:03d}_{p:02d}"
                raw = RawSeasonStatsRecord(
                    player_id=pid,
                    team_id=tid,
                    competition="Top 5 Benchmark",
                    season=season,
                    minutes_played=1200.0,
                    appearances=15,
                    starts=14,
                )
                feat = PlayerFeatureRow(
                    player_id=pid,
                    team_id=tid,
                    competition="Top 5 Benchmark",
                    season=season,
                    minutes_played=1200.0,
                    appearances=15,
                )
                profiles.append(
                    PlayerProfile(
                        player_id=pid,
                        player_name=f"Player {c:03d}-{p:02d}",
                        team_id=tid,
                        team_name=f"Club {c:03d}",
                        season=season,
                        competition="Top 5 Benchmark",
                        position="CM",
                        canonical_role=PlayerRole.CM,
                        primary_position="Center Midfield",
                        minutes_played=1200.0,
                        raw_statistics=raw,
                        feature_row=feat,
                        data_quality=ProfileDataQuality(
                            sample_confidence=0.75,
                            minutes_played=1200.0,
                            smoothing_k_minutes=450.0,
                            is_synthetic_test_fixture=True,
                        ),
                        source_references=prov,
                    )
                )
        total += len(profiles)
        cohort = PlayerProfileCohort(
            competition="Top 5 Benchmark",
            season=season,
            config=ProfileGenerationConfig(),
            source_references=prov,
            profiles=tuple(profiles),
        )
        save_player_profiles(cohort, root / "profiles" / f"bench_{season.replace('/', '_')}")
    return total


def run_benchmark(workers: int = 16, reads_per_worker: int = 500) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp)
        total_profiles = _build_synthetic_five_league_data(data_root)

        t0 = time.perf_counter()
        catalog = CatalogService(data_dir=data_root)
        reload_ms = (time.perf_counter() - t0) * 1000.0

        exact_us: list[float] = []
        team_us: list[float] = []
        for i in range(500):
            cid = f"clb_{i % 96:03d}"
            pid = f"ply_{i % 96:03d}_{i % 25:02d}"
            season = "2026/27" if i % 2 == 0 else "2025/26"
            s = time.perf_counter()
            hit = catalog.get_profile(pid, team_id=cid, competition="Top 5 Benchmark", season=season)
            exact_us.append((time.perf_counter() - s) * 1e6)
            assert hit is not None

            s2 = time.perf_counter()
            squad = catalog.list_team_players(cid, competition="Top 5 Benchmark", season=season)
            team_us.append((time.perf_counter() - s2) * 1e6)
            assert len(squad) == 25

        def _worker(wid: int) -> int:
            ok = 0
            for j in range(reads_per_worker):
                idx = wid * reads_per_worker + j
                cid = f"clb_{idx % 96:03d}"
                pid = f"ply_{idx % 96:03d}_{idx % 25:02d}"
                if catalog.get_profile(pid, team_id=cid, competition="Top 5 Benchmark", season="2026/27") is not None:
                    ok += 1
            return ok

        tc = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            counts = list(pool.map(_worker, range(workers)))
        concurrent_s = time.perf_counter() - tc
        total_reads = sum(counts)
        return {
            "total_profiles": total_profiles,
            "reload_ms": round(reload_ms, 2),
            "exact_lookup_p50_us": round(_percentile(exact_us, 50), 2),
            "exact_lookup_p95_us": round(_percentile(exact_us, 95), 2),
            "exact_lookup_p99_us": round(_percentile(exact_us, 99), 2),
            "team_list_p50_us": round(_percentile(team_us, 50), 2),
            "team_list_p95_us": round(_percentile(team_us, 95), 2),
            "concurrent_workers": workers,
            "concurrent_total_reads": total_reads,
            "concurrent_elapsed_ms": round(concurrent_s * 1000.0, 2),
            "concurrent_reads_per_sec": round(total_reads / concurrent_s, 1),
            "storage_decision": "keep_file_storage_indexed_in_memory",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CatalogService lookup latency & concurrency.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--reads-per-worker", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(workers=args.workers, reads_per_worker=args.reads_per_worker), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
