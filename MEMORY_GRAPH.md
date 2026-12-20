# Football simulation memory graph

Milestone 0–8 and Section 23 Steps 1–25 (full simulation engine, physics, rules, AI/utility/imitation/MAPPO agents, E1–E8 experiments, FastAPI backend, PySide6 Desktop Studio Screens 1–7, match analytics xG/heatmaps/passing networks/ratings, packaging, §24.4 documentation, and reproducibility verification) are implemented and verified with unit tests.

## Feature graph

```mermaid
graph TD
  G --> Desktop["Step 23: FastAPI Backend & PySide6 Desktop Interface"]
  G["guide.md.md"] --> F1["Step 1: Coordinate System & Transforms"]
  G --> F2["Step 1: Typed State Contracts"]
  G --> F3["Step 1: Action & Event Contracts"]
  G --> F4["Milestone 0: Simulation Config & Repo Skeleton"]
  G --> F5["Step 2: Pitch Geometry & Markings"]
  G --> F6["Step 2: 22-Player Formation & Kick-off Setup"]
  G --> F7["Step 3: Player Movement & Stamina Physics"]
  G --> F8["Step 3: Ball Motion, Friction & Bounce Physics"]
  G --> F9["Step 3: Collisions & Swept Contacts"]
  G --> F10["Step 4: Authoritative Possession & Tie-Breaks"]
  G --> F11["Step 5: Action Validation, Lifecycle & Pass/Shot Execution"]
  G --> F12["Step 6: Goals, Boundary Restarts & Match Clock"]
  G --> F13["Step 7: Goalkeeper Saves, Distribution & Baseline Policy"]
  G --> F14["Step 8: Observations, Bounded Memory & 22 Baseline Agents"]
  G --> F15["Step 9: Simultaneous Action Collection & SimulationEngine"]

  F1 --> coordinates["simulation/coordinates.py"]
  F1 --> test_coords["tests/unit/test_coordinates.py"]

  F2 --> player_state["simulation/player_state.py"]
  F2 --> ball_state["simulation/ball_state.py"]
  F2 --> world_state["simulation/world_state.py"]
  F2 --> test_state["tests/unit/test_state_schemas.py"]

  F3 --> action_schemas["simulation/actions/schemas.py"]
  F3 --> role_space["simulation/actions/role_space.py"]
  F3 --> action_space["agents/action_space.py"]
  F3 --> event_schemas["simulation/events/schemas.py"]
  F3 --> test_act_evt["tests/unit/test_action_and_event_schemas.py"]

  F4 --> pyproject["pyproject.toml"]
  F4 --> sim_config["simulation/config.py"]
  F4 --> default_yaml["configs/simulation_default.yaml"]
  F4 --> arch_doc["docs/architecture.md"]
  F4 --> test_cfg["tests/unit/test_simulation_config.py"]

  F5 --> pitch_mod["simulation/pitch.py"]
  F5 --> sim_config
  F5 --> test_pitch["tests/unit/test_pitch.py"]

  F6 --> formations["tactics/formations.py"]
  F6 --> world_state
  F6 --> test_form["tests/unit/test_formations_and_player_setup.py"]

  F7 --> movement["simulation/physics/movement.py"]
  F7 --> test_move["tests/unit/test_movement_physics.py"]

  F8 --> ball_phys["simulation/physics/ball.py"]
  F8 --> test_ball["tests/unit/test_ball_physics.py"]

  F9 --> collisions["simulation/physics/collisions.py"]
  F9 --> test_coll["tests/unit/test_collision_physics.py"]

  F10 --> possession["simulation/physics/possession.py"]
  F10 --> test_poss["tests/unit/test_possession.py"]

  F11 --> act_val["simulation/actions/validation.py"]
  F11 --> act_exec["simulation/actions/execution.py"]
  F11 --> test_pass_shot["tests/unit/test_pass_and_shot_actions.py"]

  F12 --> rules_goals["simulation/rules/goals.py"]
  F12 --> rules_bounds["simulation/rules/boundaries.py"]
  F12 --> rules_periods["simulation/rules/periods.py"]
  F12 --> test_rules["tests/unit/test_rules_goals_boundaries_clock.py"]

  F13 --> gk_phys["simulation/physics/goalkeeper.py"]
  F13 --> gk_policy["agents/policies/goalkeeper.py"]
  F13 --> test_gk["tests/unit/test_goalkeeper.py"]

  F14 --> instr["tactics/instructions.py"]
  F14 --> ag_mem["agents/memory.py"]
  F14 --> ag_obs["agents/observations.py"]
  F14 --> ag_base["agents/base.py"]
  F14 --> rule_pol["agents/policies/rule_based.py"]
  F14 --> pl_agent["agents/player_agent.py"]
  F14 --> test_obs["tests/unit/test_observations_and_memory.py"]
  F14 --> test_ag22["tests/unit/test_baseline_agents.py"]

  F15 --> engine["simulation/engine.py"]
  F15 --> test_sim["tests/unit/test_simultaneous_collection.py"]

  F16["Step 10: Team Tactical Controllers & Hysteresis"] --> roles["tactics/roles.py"]
  F16 --> adaptation["tactics/adaptation.py"]
  F16 --> controller["tactics/controller.py"]
  F16 --> instr
  F16 --> rule_pol
  F16 --> tactics_init["tactics/__init__.py"]
  F16 --> test_tac["tests/unit/test_tactical_controllers.py"]
  G --> F16

  F17["Step 11: Headless Match Runner & Replay"] --> replay_schemas["simulation/replay/schemas.py"]
  F17 --> replay_trans["simulation/replay/period_transition.py"]
  F17 --> replay_rec["simulation/replay/recorder.py"]
  F17 --> replay_play["simulation/replay/player.py"]
  F17 --> replay_init["simulation/replay/__init__.py"]
  F17 --> run_match["simulation/run_match.py"]
  F17 --> test_headless["tests/unit/test_headless_matches_and_replay.py"]
  G --> F17

  F18["Step 12: 2D Pygame Visualization & Replay Viewer"] --> vis_init["visualization/__init__.py"]
  F18 --> vis_rep_init["visualization/replay/__init__.py"]
  F18 --> vis_play["visualization/replay/playback.py"]
  F18 --> vis_pg_init["visualization/pygame_viewer/__init__.py"]
  F18 --> vis_pg_main["visualization/pygame_viewer/__main__.py"]
  F18 --> vis_proj["visualization/pygame_viewer/projection.py"]
  F18 --> vis_hud["visualization/pygame_viewer/hud.py"]
  F18 --> vis_rend["visualization/pygame_viewer/renderer.py"]
  F18 --> vis_app["visualization/pygame_viewer/app.py"]
  F18 --> test_vis["tests/unit/test_visualization_2d.py"]
  G --> F18

  F19["Step 13: 60 FPS Display Interpolation"] --> vis_play
  F19 --> vis_app
  F19 --> test_vis
  G --> F19

  F20["Step 13: Real Player Data Ingestion & Validation"] --> pm_init["player_model/__init__.py"]
  F20 --> pm_ing_init["player_model/ingestion/__init__.py"]
  F20 --> pm_ing_main["player_model/ingestion/__main__.py"]
  F20 --> pm_sch["player_model/ingestion/schemas.py"]
  F20 --> pm_prov["player_model/ingestion/provider.py"]
  F20 --> pm_sb["player_model/ingestion/statsbomb.py"]
  F20 --> pm_store["player_model/ingestion/storage.py"]
  F20 --> pm_val_init["player_model/validation/__init__.py"]
  F20 --> pm_val["player_model/validation/coverage.py"]
  F20 --> data_sources["docs/data_sources.md"]
  F20 --> test_ingest["tests/unit/test_player_data_ingestion.py"]
  G --> F20

  F21["Step 14: Season-Specific Player Profiles & Shrinkage"] --> pm_feat_init["player_model/features/__init__.py"]
  F21 --> pm_per90["player_model/features/per90.py"]
  F21 --> pm_norm_init["player_model/normalization/__init__.py"]
  F21 --> pm_pct["player_model/normalization/percentiles.py"]
  F21 --> pm_prof_init["player_model/profiles/__init__.py"]
  F21 --> pm_prof_main["player_model/profiles/__main__.py"]
  F21 --> pm_prof_sch["player_model/profiles/schemas.py"]
  F21 --> pm_prof_gen["player_model/profiles/generator.py"]
  F21 --> pm_prof_st["player_model/profiles/storage.py"]
  F21 --> test_prof["tests/unit/test_season_profiles.py"]
  G --> F21

  F22["Step 15: Player-Conditioned Utility AI & Profile Tactics"] --> pm_emb_init["player_model/embeddings/__init__.py"]
  F22 --> pm_cond["player_model/embeddings/conditioning.py"]
  F22 --> util_pol["agents/policies/utility.py"]
  F22 --> policies_init
  F22 --> pl_agent
  F22 --> roles
  F22 --> controller
  F22 --> test_util["tests/unit/test_utility_ai.py"]
  G --> F22

  F23["Step 16: Behavioural Event Data & Splits"] --> pm_beh_init["player_model/behaviour/__init__.py"]
  F23 --> pm_beh_sch["player_model/behaviour/schemas.py"]
  F23 --> pm_beh_ext["player_model/behaviour/extractor.py"]
  F23 --> pm_beh_spl["player_model/behaviour/splits.py"]
  F23 --> pm_beh_st["player_model/behaviour/storage.py"]
  F23 --> pm_beh_main["player_model/behaviour/__main__.py"]
  F23 --> pm_cond
  F23 --> util_pol
  F23 --> pl_agent
  F23 --> test_beh["tests/unit/test_behavioural_event_data.py"]
  G --> F23

  F24["Step 17: Behavioural Imitation Models & Policies"] --> tr_init["training/__init__.py"]
  F24 --> tr_im_init["training/imitation/__init__.py"]
  F24 --> tr_im_sch["training/imitation/schemas.py"]
  F24 --> tr_im_feat["training/imitation/features.py"]
  F24 --> tr_im_mod["training/imitation/model.py"]
  F24 --> tr_im_trn["training/imitation/trainer.py"]
  F24 --> tr_im_st["training/imitation/storage.py"]
  F24 --> tr_im_main["training/imitation/__main__.py"]
  F24 --> im_pol["agents/policies/imitation.py"]
  F24 --> policies_init
  F24 --> pl_agent
  F24 --> test_im["tests/unit/test_imitation_learning.py"]
  G --> F24
  F25["Feature: Behavioural Fidelity & Realism Evaluation"] --> tr_ev_sch["training/evaluation/schemas.py"]
  F25 --> tr_ev_met["training/evaluation/metrics.py"]
  F25 --> tr_ev_run["training/evaluation/runner.py"]
  F25 --> tr_ev_eval["training/evaluation/evaluator.py"]
  F25 --> tr_ev_main["training/evaluation/__main__.py"]
  F25 --> tr_ev_init["training/evaluation/__init__.py"]
  F25 --> run_match
  F25 --> im_pol
  F25 --> util_pol
  G --> F25
  F26["Feature: Multi-Agent RL Environment, Rewards & Policy API"] --> rl_pol["agents/policies/rl_policy.py"]
  F26 --> policies_init
  F26 --> pl_agent
  F26 --> tr_rw_sch["training/rewards/schemas.py"]
  F26 --> tr_rw_calc["training/rewards/calculator.py"]
  F26 --> tr_rw_init["training/rewards/__init__.py"]
  F26 --> tr_ro_sch["training/rollout/schemas.py"]
  F26 --> tr_ro_enc["training/rollout/encoding.py"]
  F26 --> tr_ro_env["training/rollout/env.py"]
  F26 --> tr_ro_bench["training/rollout/benchmark.py"]
  F26 --> tr_ro_main["training/rollout/__main__.py"]
  F26 --> tr_ro_init["training/rollout/__init__.py"]
  F26 --> test_marl["tests/unit/test_multi_agent_api.py"]
  G --> F26
  F27["Feature: CTDE MAPPO Training, Checkpoints & Decentralized Execution"] --> tr_mp_cfg["training/configs/mappo_default.yaml"]
  F27 --> tr_mp_sch["training/mappo/schemas.py"]
  F27 --> tr_mp_net["training/mappo/networks.py"]
  F27 --> tr_mp_buf["training/mappo/buffer.py"]
  F27 --> tr_mp_st["training/mappo/storage.py"]
  F27 --> tr_mp_trn["training/mappo/trainer.py"]
  F27 --> tr_mp_pol["training/mappo/policy.py"]
  F27 --> tr_mp_main["training/mappo/__main__.py"]
  F27 --> tr_mp_init["training/mappo/__init__.py"]
  F27 --> tr_ev_run
  F27 --> test_mp["tests/unit/test_mappo.py"]
  G --> F27
  F28["Feature: Controlled Research Experiment Suite (E1-E8)"] --> exp_cfg["experiments/configs/research_suite.yaml"]
  F28 --> tr_exp_sch["training/experiments/schemas.py"]
  F28 --> tr_exp_trk["training/experiments/tracker.py"]
  F28 --> tr_exp_rep["training/experiments/report.py"]
  F28 --> tr_exp_run["training/experiments/runner.py"]
  F28 --> tr_exp_main["training/experiments/__main__.py"]
  F28 --> tr_exp_init["training/experiments/__init__.py"]
  F28 --> doc_exp["docs/experiment_protocol.md"]
  F28 --> tr_ev_sch
  F28 --> tr_ev_run
  F28 --> test_exp["tests/unit/test_research_experiments.py"]
  G --> F28
  F29["Step 22: Advanced Rules (Offside, Fouls, Cards, Penalties) & Substitutions"] --> rules_off["simulation/rules/offside.py"]
  F29 --> rules_foul["simulation/rules/fouls.py"]
  F29 --> rules_sub["simulation/rules/substitutions.py"]
  F29 --> rules_init
  F29 --> sim_config
  F29 --> default_yaml
  F29 --> player_state
  F29 --> event_schemas
  F29 --> world_state
  F29 --> act_exec
  F29 --> engine
  F29 --> replay_play
  F29 --> rule_pol
  F29 --> util_pol
  F29 --> test_adv_rules["tests/unit/test_advanced_rules_and_substitutions.py"]
  G --> F29
  Desktop --> bk_main["backend/main.py"]
  Desktop --> bk_sch["backend/api/schemas/api_models.py"]
  Desktop --> bk_cat["backend/services/catalog_service.py"]
  Desktop --> bk_mgr["backend/services/match_manager.py"]
  Desktop --> bk_exp["backend/services/experiment_service.py"]
  Desktop --> bk_r_cat["backend/api/routes/catalog.py"]
  Desktop --> bk_r_mat["backend/api/routes/matches.py"]
  Desktop --> bk_r_exp["backend/api/routes/experiments.py"]
  Desktop --> bk_ws["backend/api/websocket/matches_ws.py"]
  Desktop --> dt_init["visualization/desktop/__init__.py"]
  Desktop --> dt_cli["visualization/desktop/client.py"]
  Desktop --> dt_pitch["visualization/desktop/pitch_widget.py"]
  Desktop --> dt_win["visualization/desktop/main_window.py"]
  Desktop --> dt_main["visualization/desktop/__main__.py"]
  Desktop --> dt_scr_home["visualization/desktop/screens/home_screen.py"]
  Desktop --> dt_scr_team["visualization/desktop/screens/team_selection_screen.py"]
  Desktop --> dt_scr_lineup["visualization/desktop/screens/lineup_builder_screen.py"]
  Desktop --> dt_scr_tac["visualization/desktop/screens/tactical_setup_screen.py"]
  Desktop --> dt_scr_view["visualization/desktop/screens/match_viewer_screen.py"]
  Desktop --> dt_scr_rep["visualization/desktop/screens/match_report_screen.py"]
  Desktop --> test_bk["tests/unit/test_backend_api.py"]
  Desktop --> test_ui["tests/unit/test_pyside6_desktop_ui.py"]
  G --> F30["Step 24: Match Analytics & Screen 7 Research Dashboard"]
  F30 --> an_xg_sch["analytics/xg/schemas.py"]
  F30 --> an_xg_mod["analytics/xg/model.py"]
  F30 --> an_hm["analytics/heatmaps/generator.py"]
  F30 --> an_net["analytics/passing_networks/network.py"]
  F30 --> an_rat["analytics/player_ratings/ratings.py"]
  F30 --> an_rep["analytics/reports/match_analytics.py"]
  F30 --> bk_r_an["backend/api/routes/analytics.py"]
  F30 --> dt_an_cv["visualization/desktop/analytics_canvas.py"]
  F30 --> dt_scr_res["visualization/desktop/screens/research_dashboard_screen.py"]
  F30 --> test_an["tests/unit/test_analytics_and_dashboard.py"]
  G --> F31["Step 25: Packaging, §24.4 Docs & Reproducibility Verification"]
  F31 --> scr_ver["scripts/verify_reproducibility.py"]
  F31 --> test_pkg["tests/unit/test_packaging_and_reproducibility.py"]
  G --> F32["Step 26 (v2.0 Phase 1): Provider Coverage Audit & Probe"]
  F32 --> pm_ing_cov["player_model/ingestion/provider_coverage.py"]
  F32 --> pm_ing_init["player_model/ingestion/__init__.py"]
  F32 --> doc_ds["docs/data_sources.md"]
  F32 --> test_cov["tests/unit/test_provider_coverage.py"]
  G --> F33["Step 27 (v2.0 Phase 1): Season-Aware Player Registry & Catalog"]
  F33 --> pm_ing_reg["player_model/ingestion/registry.py"]
  F33 --> pm_ing_init
  F33 --> bk_cat
  F33 --> bk_r_cat
  F33 --> bk_sch
  F33 --> bk_mgr
  F33 --> dt_cli
  F33 --> scr_bench["scripts/benchmark_catalog.py"]
  F33 --> test_s27["tests/unit/test_season_aware_catalog.py"]
  G --> F34["Step 28 (v2.0 Phase 1): Squad Registrations, Transfers & Eligibility"]
  F34 --> pm_ing_regs["player_model/ingestion/registrations.py"]
  F34 --> pm_ing_init
  F34 --> bk_cat
  F34 --> bk_r_cat
  F34 --> bk_sch
  F34 --> bk_mgr
  F34 --> test_s28["tests/unit/test_squad_registrations.py"]
  G --> F35["Step 29 (v2.0 Phase 1): Evidence-Blended Profiles & Offline xG Artifact"]
  F35 --> pm_prof_ev["player_model/profiles/evidence.py"]
  F35 --> pm_prof_gen
  F35 --> pm_prof_sch
  F35 --> an_xg_mod
  F35 --> an_xg_sch
  F35 --> scr_xg["scripts/fit_xg_model.py"]
  F35 --> mod_xg["models/xg/logistic_xg_v1.json"]
  F35 --> bk_cat
  F35 --> test_s29["tests/unit/test_step29_profiles_and_xg.py"]
  G --> F36["Step 30 (v2.0 Phase 1): Dated Snapshot Sync & Offline Mode"]
  F36 --> pm_ing_sync["player_model/ingestion/sync.py"]
  F36 --> pm_ing_init
  F36 --> bk_cat
  F36 --> bk_r_cat
  F36 --> bk_mgr
  F36 --> test_s30["tests/unit/test_snapshot_sync.py"]
  G --> F37["Steps 31-35 (v2.0 Phase 2): Global Search, Manual XIs & Manual Substitutions"]
  F37 --> bk_cat
  F37 --> bk_r_cat
  F37 --> bk_r_mat
  F37 --> bk_mgr
  F37 --> bk_sch
  F37 --> engine
  F37 --> replay_schemas
  F37 --> replay_rec
  F37 --> replay_play
  F37 --> dt_cli
  F37 --> dt_scr_team
  F37 --> dt_scr_lineup
  F37 --> dt_scr_tac
  F37 --> dt_win
  F37 --> test_p2["tests/unit/test_phase2_manual_xi.py"]
  G --> F38["Steps 36-42 (v2.0 Phase 3): Ball Movement, Timing, WS Push & Gameplay"]
  F38 --> scr_diag["scripts/diagnose_ball_movement.py"]
  F38 --> scr_val3["scripts/validate_phase3_gameplay.py"]
  F38 --> dt_scr_view
  F38 --> bk_ws
  F38 --> bk_mgr
  F38 --> ball_phys
  F38 --> possession
  F38 --> act_exec
  F38 --> rules_fk["simulation/rules/free_kicks.py"]
  F38 --> an_rep
  F38 --> test_p3["tests/unit/test_phase3_ball_and_gameplay.py"]
  G --> F39["Steps 43-46 (v2.0 Phase 4): AI Audit, Benchmarks, Bench Panel & Release"]
  F39 --> scr_ev4["scripts/evaluate_phase4_ai.py"]
  F39 --> scr_bm4["scripts/benchmark_phase4_performance.py"]
  F39 --> dt_scr_view
  F39 --> doc_rel["docs/release_validation.md"]
  F39 --> test_p4["tests/unit/test_phase4_release.py"]
  G --> F40["Step 47: Live v2 Physics Integration & Replay Versioning"]
  F40 --> sim_config
  F40 --> ball_phys
  F40 --> possession
  F40 --> act_exec
  F40 --> rules_fk
  F40 --> engine
  F40 --> bk_sch
  F40 --> bk_mgr
  F40 --> test_s47["tests/unit/test_step47_live_physics_v2.py"]
  G --> F41["Step 48: Monotonic Visual Playback Interpolation"]
  F41 --> dt_scr_view
  F41 --> dt_scr_rep
  F41 --> vis_play
  F41 --> test_s48_49["tests/unit/test_step48_49_playback_and_sub_replay.py"]
  G --> F42["Step 49: Non-Mutating Replay Finalization & Substitution Parity"]
  F42 --> replay_schemas
  F42 --> replay_rec
  F42 --> replay_play
  F42 --> bk_mgr
  F42 --> vis_play
  F42 --> test_s48_49
  G --> F43["Step 50: Preserve Bench Selections"]
  F43 --> dt_scr_view
  F43 --> test_s50["tests/unit/test_step50_bench_selections.py"]
  G --> F44["Step 51: Authoritative Clock & Bounded WS Streaming"]
  F44 --> bk_mgr
  F44 --> bk_rt_m["backend/api/routes/matches.py"]
  F44 --> bk_ws["backend/api/websocket/matches_ws.py"]
  F44 --> dt_scr_view
  F44 --> test_s51["tests/unit/test_step51_timing_and_streaming.py"]
  G --> F45["Step 52: Library Player Data & Coverage Matrix"]
  F45 --> pm_lib["player_model/ingestion/library_adapters.py"]
  F45 --> pm_ing_init
  F45 --> doc_lib["docs/library_data_coverage.md"]
  F45 --> test_s52["tests/unit/test_step52_library_pipeline.py"]
  G --> F46["Step 53: Journaled Snapshot Recovery & Non-Blocking Analytics"]
  F46 --> pm_sync["player_model/ingestion/sync.py"]
  F46 --> bk_mgr
  F46 --> test_s53["tests/unit/test_step53_recovery_and_analytics.py"]
  G --> F47["Step 54: Integrated Baseline & Throughput Fix"]
  F47 --> scr_bm4
  F47 --> scr_s54["scripts/run_step54_baseline.py"]
  F47 --> doc_s54["docs/step54_integrated_baseline.md"]
  G --> F48["Step 55: Observation Hot-Path Profiling & Optimization"]
  F48 --> ag_obs
  F48 --> doc_s55["docs/step55_performance_report.md"]
  G --> F49["Step 56: Regression Suite Hardening"]
  F49 --> doc_s56["docs/step56_regression_report.md"]
  F49 --> test_p4
  F49 --> test_s47
  G --> F50["Step 57: Full 90-Min Matches & player_skills Replay Fix"]
  F50 --> replay_schemas
  F50 --> replay_play
  F50 --> engine
  F50 --> bk_mgr
  F50 --> scr_s57["scripts/run_step57_full_matches.py"]
  F50 --> doc_s57["docs/step57_full_matches_report.md"]
  G --> F51["Step 58: Football & Ball Movement Realism Validation"]
  F51 --> scr_s58["scripts/run_step58_realism_validation.py"]
  F51 --> doc_s58["docs/step58_realism_report.md"]
  G --> F52["Step 59: Player Behavioural Differences Evaluation"]
  F52 --> scr_s59["scripts/run_step59_player_behaviour_eval.py"]
  F52 --> doc_s59["docs/step59_player_behaviour_report.md"]
  G --> F53["Step 60: IL & MAPPO Training Expansion"]
  F53 --> scr_s60["scripts/run_step60_il_and_mappo.py"]
  F53 --> doc_s60["docs/step60_il_mappo_report.md"]
  G --> F54["Step 61: Unseen-Match & Competition Validation"]
  F54 --> scr_s61["scripts/run_step61_heldout_validation.py"]
  F54 --> doc_s61["docs/step61_heldout_validation_report.md"]
  G --> F55["Step 62: Full Desktop & Replay Regression Testing"]
  F55 --> test_s62["tests/unit/test_step62_full_desktop_and_replay_regression.py"]
  G --> F56["Step 63: Release Documentation & Research Evaluation"]
  F56 --> doc_rel
  F56 --> readme_md["README.md"]
  F56 --> etf_md["error_to_fix.md"]
  G --> F57["Step 64: Install & Validate Football Data Libraries"]
  F57 --> pyproject
  F57 --> doc_lib
  F57 --> scr_s64["scripts/validate_step64_libraries.py"]
  F57 --> test_s64["tests/unit/test_step64_libraries_and_cache.py"]
  G --> F58["Step 65: Multi-League 2026/27 Player Collection"]
  F58 --> pm_espn["player_model/ingestion/espn_top5.py"]
  F58 --> scr_s65["scripts/collect_step65_top5_players.py"]
  F58 --> pm_reg["player_model/ingestion/registry.py"]
  G --> F59["Step 66: Player Attribute Mapping Audit & Fixes"]
  F59 --> pm_cond
  F59 --> pm_ev["player_model/profiles/evidence.py"]
  F59 --> pm_espn
  F59 --> doc_s66["docs/step66_attribute_audit.md"]
  F59 --> test_s66["tests/unit/test_step66_attribute_mappings.py"]
  G --> F60["Step 67: Passing Frequency, Possession & Attacking Intelligence"]
  F60 --> sim_config
  F60 --> ball_phys
  F60 --> engine
  F60 --> rule_pol
  F60 --> scr_s67["scripts/run_step67_gameplay_calibration.py"]
  F60 --> doc_s67["docs/step67_gameplay_report.md"]
  F60 --> test_s67_69["tests/unit/test_step67_68_69.py"]
  G --> F61["Step 68: Calibrated Ball Friction, Drag, Bounce & Settling"]
  F61 --> sim_config
  F61 --> ball_phys
  F61 --> scr_s68["scripts/run_step68_ball_calibration.py"]
  F61 --> doc_s68["docs/step68_ball_calibration_report.md"]
  F61 --> test_s67_69
  G --> F62["Step 69: Goalkeeper & Defensive Behaviour"]
  F62 --> gk_pol
  F62 --> util_pol
  F62 --> roles
  F62 --> engine
  F62 --> scr_s69["scripts/run_step69_gk_defense_eval.py"]
  F62 --> doc_s69["docs/step69_gk_defense_report.md"]
  F62 --> test_s67_69
  G --> F63["Step 70: Simulation Performance Optimization"]
  F63 --> obs
  F63 --> player_agent
  F63 --> engine
  F63 --> doc_s70["docs/step70_performance_report.md"]
  G --> F64["Step 71: Uncompressed 90-Minute Matches"]
  F64 --> scr_s71["scripts/run_step71_uncompressed_matches.py"]
  F64 --> doc_s71["docs/step71_uncompressed_matches_report.md"]
  G --> F65["Step 72: IL & MAPPO Retraining on v2.1.0"]
  F65 --> tr_ro_sch
  F65 --> tr_ro_env
  F65 --> scr_s72["scripts/run_step72_retrain_v2_1.py"]
  F65 --> doc_s72["docs/step72_retrain_v2_1_report.md"]
  G --> F66["Step 73: Unseen Cross-League Validation"]
  F66 --> scr_s73["scripts/run_step73_unseen_validation.py"]
  F66 --> doc_s73["docs/step73_unseen_validation_report.md"]
  G --> F67["Step 74: Beta Packaging & Release Candidate"]
  F67 --> scr_ver
  F67 --> doc_beta["docs/beta_release_notes.md"]
```

## File relation graph

```mermaid
graph TD
  action_schemas["simulation/actions/schemas.py"] --> coordinates["simulation/coordinates.py"]
  role_space["simulation/actions/role_space.py"] --> action_schemas
  role_space --> player_state["simulation/player_state.py"]
  player_state --> coordinates
  player_state --> action_schemas
  ball_state["simulation/ball_state.py"] --> coordinates
  ball_state --> action_schemas
  sim_config["simulation/config.py"] --> coordinates
  sim_config --> action_schemas
  sim_config --> player_state
  sim_config --> default_yaml["configs/simulation_default.yaml"]
  pitch_mod["simulation/pitch.py"] --> coordinates
  pitch_mod --> sim_config
  world_state["simulation/world_state.py"] --> coordinates
  world_state --> player_state
  world_state --> ball_state
  world_state --> pitch_mod
  event_schemas["simulation/events/schemas.py"] --> coordinates
  event_schemas --> world_state
  events_init["simulation/events/__init__.py"] --> event_schemas
  action_space["agents/action_space.py"] --> role_space
  formations["tactics/formations.py"] --> coordinates
  formations --> pitch_mod
  formations --> player_state
  instr["tactics/instructions.py"] --> coordinates
  instr --> formations
  instr --> roles["tactics/roles.py"]
  roles --> coordinates
  roles --> pitch_mod
  roles --> player_state
  roles --> world_state
  roles --> formations
  adaptation["tactics/adaptation.py"] --> player_state
  adaptation --> world_state
  adaptation --> instr
  controller["tactics/controller.py"] --> sim_config
  controller --> pitch_mod
  controller --> world_state
  controller --> adaptation
  controller --> instr
  controller --> roles
  tactics_init["tactics/__init__.py"] --> adaptation
  tactics_init --> controller
  tactics_init --> formations
  tactics_init --> instr
  tactics_init --> roles

  movement["simulation/physics/movement.py"] --> coordinates
  movement --> sim_config
  movement --> pitch_mod
  movement --> player_state
  ball_phys["simulation/physics/ball.py"] --> coordinates
  ball_phys --> sim_config
  ball_phys --> ball_state
  ball_phys --> player_state
  collisions["simulation/physics/collisions.py"] --> coordinates
  collisions --> pitch_mod
  collisions --> player_state
  possession["simulation/physics/possession.py"] --> coordinates
  possession --> sim_config
  possession --> ball_state
  possession --> player_state
  possession --> ball_phys
  possession --> collisions
  gk_phys["simulation/physics/goalkeeper.py"] --> action_schemas
  gk_phys --> ball_state
  gk_phys --> sim_config
  gk_phys --> coordinates
  gk_phys --> ball_phys
  gk_phys --> collisions
  gk_phys --> player_state
  phys_init["simulation/physics/__init__.py"] --> movement
  phys_init --> ball_phys
  phys_init --> collisions
  phys_init --> possession
  phys_init --> gk_phys

  act_val["simulation/actions/validation.py"] --> role_space
  act_val --> action_schemas
  act_val --> ball_state
  act_val --> sim_config
  act_val --> coordinates
  act_val --> event_schemas
  act_val --> pitch_mod
  act_val --> player_state
  act_val --> world_state
  act_exec["simulation/actions/execution.py"] --> action_schemas
  act_exec --> act_val
  act_exec --> ball_state
  act_exec --> sim_config
  act_exec --> coordinates
  act_exec --> event_schemas
  act_exec --> gk_phys
  act_exec --> movement
  act_exec --> possession
  act_exec --> pitch_mod
  act_exec --> player_state
  act_exec --> world_state
  actions_init["simulation/actions/__init__.py"] --> action_schemas
  actions_init --> role_space
  actions_init --> act_val
  actions_init --> act_exec

  rules_goals["simulation/rules/goals.py"] --> act_exec
  rules_goals --> ball_state
  rules_goals --> sim_config
  rules_goals --> coordinates
  rules_goals --> event_schemas
  rules_goals --> pitch_mod
  rules_goals --> player_state
  rules_goals --> world_state
  rules_bounds["simulation/rules/boundaries.py"] --> act_exec
  rules_bounds --> ball_state
  rules_bounds --> sim_config
  rules_bounds --> coordinates
  rules_bounds --> event_schemas
  rules_bounds --> pitch_mod
  rules_bounds --> player_state
  rules_bounds --> world_state
  rules_periods["simulation/rules/periods.py"] --> act_exec
  rules_periods --> ball_state
  rules_periods --> sim_config
  rules_periods --> event_schemas
  rules_periods --> pitch_mod
  rules_periods --> world_state
  rules_off["simulation/rules/offside.py"] --> act_exec
  rules_off --> ball_state
  rules_off --> coordinates
  rules_off --> event_schemas
  rules_off --> possession
  rules_off --> pitch_mod
  rules_off --> player_state
  rules_off --> world_state
  rules_foul["simulation/rules/fouls.py"] --> act_exec
  rules_foul --> action_schemas
  rules_foul --> ball_state
  rules_foul --> sim_config
  rules_foul --> coordinates
  rules_foul --> event_schemas
  rules_foul --> pitch_mod
  rules_foul --> player_state
  rules_foul --> world_state
  rules_sub["simulation/rules/substitutions.py"] --> action_schemas
  rules_sub --> ball_state
  rules_sub --> sim_config
  rules_sub --> event_schemas
  rules_sub --> player_state
  rules_sub --> world_state
  rules_init["simulation/rules/__init__.py"] --> rules_goals
  rules_init --> rules_bounds
  rules_init --> rules_periods
  rules_init --> rules_off
  rules_init --> rules_foul
  rules_init --> rules_sub

  ag_mem["agents/memory.py"] --> action_schemas
  ag_mem --> ball_state
  ag_mem --> coordinates
  ag_mem --> player_state
  ag_obs["agents/observations.py"] --> ag_mem
  ag_obs --> ball_state
  ag_obs --> coordinates
  ag_obs --> event_schemas
  ag_obs --> pitch_mod
  ag_obs --> player_state
  ag_obs --> world_state
  ag_base["agents/base.py"] --> ag_mem
  ag_base --> ag_obs
  ag_base --> action_schemas
  ag_base --> player_state
  ag_base --> world_state
  ag_base --> instr
  gk_policy["agents/policies/goalkeeper.py"] --> ag_obs
  gk_policy --> action_schemas
  gk_policy --> ball_state
  gk_policy --> sim_config
  gk_policy --> coordinates
  gk_policy --> pitch_mod
  gk_policy --> player_state
  gk_policy --> world_state
  gk_policy --> instr
  rule_pol["agents/policies/rule_based.py"] --> ag_mem
  rule_pol --> ag_obs
  rule_pol --> gk_policy
  rule_pol --> action_schemas
  rule_pol --> ball_state
  rule_pol --> sim_config
  rule_pol --> coordinates
  rule_pol --> pitch_mod
  rule_pol --> player_state
  rule_pol --> world_state
  rule_pol --> formations
  rule_pol --> instr
  rule_pol --> roles
  policies_init["agents/policies/__init__.py"] --> gk_policy
  policies_init --> rule_pol
  policies_init --> util_pol["agents/policies/utility.py"]
  util_pol --> ag_mem
  util_pol --> ag_obs
  util_pol --> gk_policy
  util_pol --> rule_pol
  util_pol --> pm_beh_sch["player_model/behaviour/schemas.py"]
  util_pol --> pm_cond["player_model/embeddings/conditioning.py"]
  util_pol --> pm_prof_sch
  util_pol --> action_schemas
  util_pol --> ball_state
  util_pol --> sim_config
  util_pol --> coordinates
  util_pol --> pitch_mod
  util_pol --> player_state
  util_pol --> world_state
  util_pol --> instr
  util_pol --> roles
  pl_agent["agents/player_agent.py"] --> ag_base
  pl_agent --> ag_mem
  pl_agent --> ag_obs
  pl_agent --> rule_pol
  pl_agent --> util_pol
  pl_agent --> pm_beh_sch
  pl_agent --> pm_prof_sch
  pl_agent --> action_schemas
  pl_agent --> sim_config
  pl_agent --> event_schemas
  pl_agent --> pitch_mod
  pl_agent --> player_state
  pl_agent --> world_state
  pl_agent --> instr

  test_obs["tests/unit/test_observations_and_memory.py"] --> ag_mem
  test_obs --> ag_obs
  test_obs --> action_schemas
  test_obs --> ball_state
  test_obs --> pitch_mod
  test_obs --> player_state
  test_obs --> world_state
  test_ag22["tests/unit/test_baseline_agents.py"] --> ag_mem
  test_ag22 --> ag_obs
  test_ag22 --> pl_agent
  test_ag22 --> actions_init
  test_ag22 --> ball_state
  test_ag22 --> sim_config
  test_ag22 --> pitch_mod
  test_ag22 --> player_state
  test_ag22 --> world_state
  test_ag22 --> formations
  test_ag22 --> instr

  engine["simulation/engine.py"] --> ag_base
  engine --> ag_mem
  engine --> ag_obs
  engine --> act_exec
  engine --> act_val
  engine --> ball_state
  engine --> sim_config
  engine --> event_schemas
  engine --> ball_phys
  engine --> collisions
  engine --> movement
  engine --> possession
  engine --> pitch_mod
  engine --> player_state
  engine --> rules_bounds
  engine --> rules_foul
  engine --> rules_fk
  engine --> rules_goals
  engine --> rules_off
  engine --> rules_periods
  engine --> rules_sub
  engine --> world_state
  engine --> instr
  test_sim["tests/unit/test_simultaneous_collection.py"] --> engine
  test_sim --> ag_base
  test_sim --> pl_agent
  test_sim --> sim_config
  test_sim --> pitch_mod
  test_sim --> world_state
  test_sim --> formations
  test_sim --> instr

  test_tac["tests/unit/test_tactical_controllers.py"] --> pl_agent
  test_tac --> ball_state
  test_tac --> sim_config
  test_tac --> coordinates
  test_tac --> engine
  test_tac --> pitch_mod
  test_tac --> player_state
  test_tac --> world_state
  test_tac --> adaptation
  test_tac --> controller
  test_tac --> formations
  test_tac --> instr
  test_tac --> roles

  replay_schemas["simulation/replay/schemas.py"] --> action_schemas
  replay_schemas --> sim_config
  replay_schemas --> coordinates
  replay_schemas --> event_schemas
  replay_schemas --> world_state
  replay_schemas --> formations
  replay_schemas --> instr
  replay_trans["simulation/replay/period_transition.py"] --> act_exec
  replay_trans --> coordinates
  replay_trans --> pitch_mod
  replay_trans --> player_state
  replay_trans --> rules_periods
  replay_trans --> world_state
  replay_trans --> formations
  replay_rec["simulation/replay/recorder.py"] --> action_schemas
  replay_rec --> engine
  replay_rec --> event_schemas
  replay_rec --> replay_schemas
  replay_rec --> world_state
  replay_rec --> instr
  replay_play["simulation/replay/player.py"] --> ag_base
  replay_play --> ag_mem
  replay_play --> ag_obs
  replay_play --> action_schemas
  replay_play --> engine
  replay_play --> event_schemas
  replay_play --> pitch_mod
  replay_play --> replay_trans
  replay_play --> replay_rec
  replay_play --> replay_schemas
  replay_play --> world_state
  replay_play --> instr
  replay_init["simulation/replay/__init__.py"] --> replay_trans
  replay_init --> replay_play
  replay_init --> replay_rec
  replay_init --> replay_schemas
  run_match["simulation/run_match.py"] --> pl_agent
  run_match --> ball_state
  run_match --> sim_config
  run_match --> coordinates
  run_match --> engine
  run_match --> event_schemas
  run_match --> pitch_mod
  run_match --> player_state
  run_match --> replay_trans
  run_match --> replay_play
  run_match --> replay_rec
  run_match --> replay_schemas
  run_match --> world_state
  run_match --> controller
  run_match --> formations
  run_match --> instr
  test_headless["tests/unit/test_headless_matches_and_replay.py"] --> event_schemas
  test_headless --> replay_play
  test_headless --> replay_rec
  test_headless --> run_match
  test_headless --> world_state

  vis_play["visualization/replay/playback.py"] --> coordinates
  vis_play --> event_schemas
  vis_play --> pitch_mod
  vis_play --> player_state
  vis_play --> replay_play
  vis_play --> replay_schemas
  vis_play --> world_state
  vis_rep_init["visualization/replay/__init__.py"] --> vis_play
  vis_proj["visualization/pygame_viewer/projection.py"] --> coordinates
  vis_proj --> pitch_mod
  vis_hud["visualization/pygame_viewer/hud.py"] --> ball_state
  vis_hud --> event_schemas
  vis_hud --> world_state
  vis_rend["visualization/pygame_viewer/renderer.py"] --> ball_state
  vis_rend --> coordinates
  vis_rend --> event_schemas
  vis_rend --> pitch_mod
  vis_rend --> player_state
  vis_rend --> world_state
  vis_rend --> vis_hud
  vis_rend --> vis_proj
  vis_app["visualization/pygame_viewer/app.py"] --> sim_config
  vis_app --> event_schemas
  vis_app --> pitch_mod
  vis_app --> replay_trans
  vis_app --> replay_rec
  vis_app --> replay_schemas
  vis_app --> run_match
  vis_app --> world_state
  vis_app --> formations
  vis_app --> vis_proj
  vis_app --> vis_rend
  vis_app --> vis_play
  vis_pg_init["visualization/pygame_viewer/__init__.py"] --> vis_app
  vis_pg_init --> vis_hud
  vis_pg_init --> vis_proj
  vis_pg_init --> vis_rend
  vis_pg_main["visualization/pygame_viewer/__main__.py"] --> vis_app
  test_vis["tests/unit/test_visualization_2d.py"] --> ball_state
  test_vis --> coordinates
  test_vis --> event_schemas
  test_vis --> pitch_mod
  test_vis --> replay_rec
  test_vis --> run_match
  test_vis --> world_state
  test_vis --> formations
  test_vis --> vis_app
  test_vis --> vis_hud
  test_vis --> vis_proj
  test_vis --> vis_rend
  test_vis --> vis_play

  pm_sch["player_model/ingestion/schemas.py"] --> coordinates
  pm_sch --> player_state
  pm_prov["player_model/ingestion/provider.py"] --> pm_sch
  pm_val["player_model/validation/coverage.py"] --> pm_sch
  pm_val --> player_state
  pm_val_init["player_model/validation/__init__.py"] --> pm_val
  pm_sb["player_model/ingestion/statsbomb.py"] --> pm_sch
  pm_sb --> coordinates
  pm_sb --> player_state
  pm_store["player_model/ingestion/storage.py"] --> pm_sch
  pm_store --> pm_val
  pm_ing_init["player_model/ingestion/__init__.py"] --> pm_prov
  pm_ing_init --> pm_sch
  pm_ing_init --> pm_sb
  pm_ing_init --> pm_store
  pm_ing_main["player_model/ingestion/__main__.py"] --> pm_sb
  pm_ing_main --> pm_store
  pm_ing_main --> pm_val
  test_ingest["tests/unit/test_player_data_ingestion.py"] --> pm_sch
  test_ingest --> pm_sb
  test_ingest --> pm_store
  test_ingest --> pm_val
  test_ingest --> player_state

  pm_per90["player_model/features/per90.py"] --> pm_sch
  pm_per90 --> coordinates
  pm_feat_init["player_model/features/__init__.py"] --> pm_per90
  pm_pct["player_model/normalization/percentiles.py"] --> coordinates
  pm_pct --> player_state
  pm_norm_init["player_model/normalization/__init__.py"] --> pm_pct
  pm_prof_sch["player_model/profiles/schemas.py"] --> pm_per90
  pm_prof_sch --> pm_sch
  pm_prof_sch --> pm_pct
  pm_prof_sch --> coordinates
  pm_prof_sch --> player_state
  pm_prof_gen["player_model/profiles/generator.py"] --> pm_per90
  pm_prof_gen --> pm_sch
  pm_prof_gen --> pm_pct
  pm_prof_gen --> pm_prof_sch
  pm_prof_gen --> pm_val
  pm_prof_st["player_model/profiles/storage.py"] --> pm_prof_sch
  pm_prof_init["player_model/profiles/__init__.py"] --> pm_prof_gen
  pm_prof_init --> pm_prof_sch
  pm_prof_init --> pm_prof_st
  pm_prof_main["player_model/profiles/__main__.py"] --> pm_store
  pm_prof_main --> pm_prof_gen
  pm_prof_main --> pm_prof_sch
  pm_prof_main --> pm_prof_st
  test_prof["tests/unit/test_season_profiles.py"] --> pm_per90
  test_prof --> pm_sch
  test_prof --> pm_pct
  test_prof --> pm_prof_main
  test_prof --> pm_prof_gen
  test_prof --> pm_prof_sch
  test_prof --> pm_prof_st
  test_prof --> player_state
  pm_cond --> pm_pct
  pm_cond --> pm_beh_sch
  pm_cond --> pm_prof_sch
  pm_cond --> coordinates
  pm_cond --> player_state
  pm_emb_init["player_model/embeddings/__init__.py"] --> pm_cond
  pm_beh_sch --> pm_sch
  pm_beh_sch --> coordinates
  pm_beh_sch --> player_state
  pm_beh_ext["player_model/behaviour/extractor.py"] --> pm_beh_sch
  pm_beh_ext --> pm_sch
  pm_beh_ext --> pm_pct
  pm_beh_ext --> pm_val
  pm_beh_ext --> coordinates
  pm_beh_ext --> player_state
  pm_beh_spl["player_model/behaviour/splits.py"] --> pm_beh_ext
  pm_beh_spl --> pm_beh_sch
  pm_beh_spl --> pm_sch
  pm_beh_st["player_model/behaviour/storage.py"] --> pm_beh_sch
  pm_beh_main["player_model/behaviour/__main__.py"] --> pm_beh_ext
  pm_beh_main --> pm_beh_st
  pm_beh_main --> pm_store
  pm_beh_init["player_model/behaviour/__init__.py"] --> pm_beh_ext
  pm_beh_init --> pm_beh_sch
  pm_beh_init --> pm_beh_spl
  pm_beh_init --> pm_beh_st
  roles --> pm_cond
  roles --> pm_prof_sch
  controller --> pm_prof_sch
  test_util["tests/unit/test_utility_ai.py"] --> ag_mem
  test_util --> ag_obs
  test_util --> pl_agent
  test_util --> util_pol
  test_util --> pm_cond
  test_util --> pm_sch
  test_util --> pm_prof_gen
  test_util --> pm_prof_sch
  test_util --> pm_prof_st
  test_util --> action_schemas
  test_util --> ball_state
  test_util --> sim_config
  test_util --> coordinates
  test_util --> engine
  test_util --> pitch_mod
  test_util --> player_state
  test_util --> world_state
  test_util --> controller
  test_util --> formations
  test_util --> instr
  test_util --> roles
  test_beh["tests/unit/test_behavioural_event_data.py"] --> ag_mem
  test_beh --> ag_obs
  test_beh --> pl_agent
  test_beh --> util_pol
  test_beh --> pm_beh_init
  test_beh --> pm_beh_main
  test_beh --> pm_cond
  test_beh --> pm_sch
  test_beh --> pm_store
  test_beh --> pm_prof_gen
  test_beh --> pm_prof_sch
  test_beh --> pm_prof_st
  test_beh --> action_schemas
  test_beh --> ball_state
  test_beh --> sim_config
  test_beh --> coordinates
  test_beh --> pitch_mod
  test_beh --> player_state
  test_beh --> world_state
  test_beh --> formations
  test_beh --> instr
  policies_init --> im_pol["agents/policies/imitation.py"]
  im_pol --> ag_mem
  im_pol --> ag_obs
  im_pol --> util_pol
  im_pol --> pm_beh_sch
  im_pol --> pm_prof_sch
  im_pol --> action_schemas
  im_pol --> sim_config
  im_pol --> pitch_mod
  im_pol --> player_state
  im_pol --> world_state
  im_pol --> instr
  im_pol --> tr_im_feat["training/imitation/features.py"]
  im_pol --> tr_im_mod["training/imitation/model.py"]
  im_pol --> tr_im_st["training/imitation/storage.py"]
  pl_agent --> im_pol
  pl_agent --> tr_im_mod
  tr_im_sch["training/imitation/schemas.py"] --> pm_sch
  tr_im_sch --> coordinates
  tr_im_feat --> ag_obs
  tr_im_feat --> pm_beh_sch
  tr_im_feat --> pm_cond
  tr_im_feat --> pm_pct
  tr_im_feat --> coordinates
  tr_im_feat --> pitch_mod
  tr_im_feat --> player_state
  tr_im_feat --> world_state
  tr_im_mod --> coordinates
  tr_im_mod --> tr_im_feat
  tr_im_trn["training/imitation/trainer.py"] --> pm_beh_sch
  tr_im_trn --> pm_beh_spl
  tr_im_trn --> pm_cond
  tr_im_trn --> pm_prof_sch
  tr_im_trn --> tr_im_feat
  tr_im_trn --> tr_im_mod
  tr_im_trn --> tr_im_sch
  tr_im_st --> tr_im_feat
  tr_im_st --> tr_im_mod
  tr_im_st --> tr_im_sch
  tr_im_st --> tr_im_trn
  tr_im_main["training/imitation/__main__.py"] --> pm_beh_spl
  tr_im_main --> pm_beh_st
  tr_im_main --> pm_prof_st
  tr_im_main --> tr_im_sch
  tr_im_main --> tr_im_st
  tr_im_main --> tr_im_trn
  tr_im_init["training/imitation/__init__.py"] --> tr_im_feat
  tr_im_init --> tr_im_mod
  tr_im_init --> tr_im_sch
  tr_im_init --> tr_im_st
  tr_im_init --> tr_im_trn
  test_im["tests/unit/test_imitation_learning.py"] --> ag_mem
  test_im --> ag_obs
  test_im --> pl_agent
  test_im --> im_pol
  test_im --> pm_beh_init
  test_im --> pm_cond
  test_im --> pm_sch
  test_im --> pm_prof_gen
  test_im --> pm_prof_sch
  test_im --> action_schemas
  test_im --> ball_state
  test_im --> sim_config
  test_im --> coordinates
  test_im --> engine
  test_im --> pitch_mod
  test_im --> player_state
  test_im --> world_state
  test_im --> formations
  test_im --> instr
  test_im --> tr_im_init
  test_im --> tr_im_main
  tr_ev_sch["training/evaluation/schemas.py"] --> coordinates
  tr_ev_sch --> player_state
  tr_ev_sch --> formations
  tr_ev_met["training/evaluation/metrics.py"] --> tr_ev_sch
  tr_ev_met --> tr_im_trn
  tr_ev_run["training/evaluation/runner.py"] --> pl_agent
  tr_ev_run --> pm_beh_ext
  tr_ev_run --> pm_beh_sch
  tr_ev_run --> pm_pct
  tr_ev_run --> pm_prof_sch
  tr_ev_run --> action_schemas
  tr_ev_run --> ball_state
  tr_ev_run --> sim_config
  tr_ev_run --> coordinates
  tr_ev_run --> engine
  tr_ev_run --> event_schemas
  tr_ev_run --> pitch_mod
  tr_ev_run --> player_state
  tr_ev_run --> replay_trans
  tr_ev_run --> replay_play
  tr_ev_run --> replay_rec
  tr_ev_run --> replay_schemas
  tr_ev_run --> run_match
  tr_ev_run --> world_state
  tr_ev_run --> controller
  tr_ev_run --> formations
  tr_ev_run --> tr_ev_sch
  tr_ev_run --> tr_im_mod
  tr_ev_eval["training/evaluation/evaluator.py"] --> pm_beh_sch
  tr_ev_eval --> pm_pct
  tr_ev_eval --> pm_prof_sch
  tr_ev_eval --> sim_config
  tr_ev_eval --> coordinates
  tr_ev_eval --> tr_ev_met
  tr_ev_eval --> tr_ev_run
  tr_ev_eval --> tr_ev_sch
  tr_ev_eval --> tr_im_mod
  tr_ev_main["training/evaluation/__main__.py"] --> pm_beh_spl
  tr_ev_main --> pm_beh_st
  tr_ev_main --> pm_prof_st
  tr_ev_main --> tr_ev_eval
  tr_ev_main --> tr_ev_sch
  tr_ev_main --> tr_im_st
  tr_ev_init["training/evaluation/__init__.py"] --> tr_ev_eval
  tr_ev_init --> tr_ev_met
  tr_ev_init --> tr_ev_run
  tr_ev_init --> tr_ev_sch
  test_ev["tests/unit/test_behavioural_fidelity_evaluation.py"] --> pm_beh_init
  test_ev --> pm_beh_sch
  test_ev --> pm_sch
  test_ev --> pm_prof_gen
  test_ev --> pm_prof_sch
  test_ev --> pitch_mod
  test_ev --> player_state
  test_ev --> formations
  test_ev --> tr_ev_init
  test_ev --> tr_ev_main
  test_ev --> tr_im_init
  rl_pol["agents/policies/rl_policy.py"] --> ag_mem
  rl_pol --> ag_obs
  rl_pol --> util_pol
  rl_pol --> pm_beh_sch
  rl_pol --> pm_prof_sch
  rl_pol --> action_schemas
  rl_pol --> sim_config
  rl_pol --> coordinates
  rl_pol --> pitch_mod
  rl_pol --> player_state
  rl_pol --> world_state
  rl_pol --> instr
  pl_agent --> rl_pol
  policies_init --> rl_pol
  tr_rw_sch["training/rewards/schemas.py"] --> coordinates
  tr_rw_calc["training/rewards/calculator.py"] --> action_schemas
  tr_rw_calc --> ball_state
  tr_rw_calc --> coordinates
  tr_rw_calc --> event_schemas
  tr_rw_calc --> pitch_mod
  tr_rw_calc --> player_state
  tr_rw_calc --> world_state
  tr_rw_calc --> instr
  tr_rw_calc --> tr_rw_sch
  tr_rw_init["training/rewards/__init__.py"] --> tr_rw_calc
  tr_rw_init --> tr_rw_sch
  tr_ro_sch["training/rollout/schemas.py"] --> coordinates
  tr_ro_sch --> formations
  tr_ro_sch --> tr_rw_sch
  tr_ro_enc["training/rollout/encoding.py"] --> ag_obs
  tr_ro_enc --> pm_cond
  tr_ro_enc --> ball_state
  tr_ro_enc --> coordinates
  tr_ro_enc --> pitch_mod
  tr_ro_enc --> player_state
  tr_ro_enc --> world_state
  tr_ro_enc --> instr
  tr_ro_enc --> tr_im_feat
  tr_ro_env["training/rollout/env.py"] --> ag_obs
  tr_ro_env --> pl_agent
  tr_ro_env --> im_pol
  tr_ro_env --> rl_pol
  tr_ro_env --> util_pol
  tr_ro_env --> pm_beh_sch
  tr_ro_env --> pm_cond
  tr_ro_env --> pm_prof_sch
  tr_ro_env --> action_schemas
  tr_ro_env --> sim_config
  tr_ro_env --> engine
  tr_ro_env --> event_schemas
  tr_ro_env --> pitch_mod
  tr_ro_env --> player_state
  tr_ro_env --> replay_trans
  tr_ro_env --> world_state
  tr_ro_env --> controller
  tr_ro_env --> formations
  tr_ro_env --> instr
  tr_ro_env --> tr_im_feat
  tr_ro_env --> tr_im_mod
  tr_ro_env --> tr_rw_calc
  tr_ro_env --> tr_rw_sch
  tr_ro_env --> tr_ro_enc
  tr_ro_env --> tr_ro_sch
  tr_ro_bench["training/rollout/benchmark.py"] --> tr_ro_enc
  tr_ro_bench --> tr_ro_env
  tr_ro_bench --> tr_ro_sch
  tr_ro_main["training/rollout/__main__.py"] --> tr_ro_bench
  tr_ro_main --> tr_ro_sch
  tr_ro_init["training/rollout/__init__.py"] --> tr_ro_bench
  tr_ro_init --> tr_ro_enc
  tr_ro_init --> tr_ro_env
  tr_ro_init --> tr_ro_sch
  test_marl["tests/unit/test_multi_agent_api.py"] --> ag_mem
  test_marl --> ag_obs
  test_marl --> pl_agent
  test_marl --> rl_pol
  test_marl --> util_pol
  test_marl --> action_schemas
  test_marl --> ball_state
  test_marl --> sim_config
  test_marl --> coordinates
  test_marl --> event_schemas
  test_marl --> pitch_mod
  test_marl --> world_state
  test_marl --> formations
  test_marl --> instr
  test_marl --> tr_im_mod
  test_marl --> tr_rw_init
  test_marl --> tr_ro_init
  test_marl --> tr_ro_main
  tr_mp_sch["training/mappo/schemas.py"] --> coordinates
  tr_mp_sch --> tr_mp_cfg["training/configs/mappo_default.yaml"]
  tr_mp_sch --> tr_ro_sch
  tr_mp_net["training/mappo/networks.py"] --> rl_pol
  tr_mp_net --> tr_im_feat
  tr_mp_net --> tr_mp_sch
  tr_mp_net --> tr_ro_enc
  tr_mp_buf["training/mappo/buffer.py"] --> tr_mp_sch
  tr_mp_st["training/mappo/storage.py"] --> tr_mp_net
  tr_mp_st --> tr_mp_sch
  tr_mp_trn["training/mappo/trainer.py"] --> rl_pol
  tr_mp_trn --> util_pol
  tr_mp_trn --> pm_beh_sch
  tr_mp_trn --> pm_prof_sch
  tr_mp_trn --> tr_im_mod
  tr_mp_trn --> tr_mp_buf
  tr_mp_trn --> tr_mp_net
  tr_mp_trn --> tr_mp_sch
  tr_mp_trn --> tr_mp_st
  tr_mp_trn --> tr_ro_enc
  tr_mp_trn --> tr_ro_env
  tr_mp_pol["training/mappo/policy.py"] --> ag_mem
  tr_mp_pol --> ag_obs
  tr_mp_pol --> pl_agent
  tr_mp_pol --> rl_pol
  tr_mp_pol --> util_pol
  tr_mp_pol --> pm_beh_sch
  tr_mp_pol --> pm_cond
  tr_mp_pol --> pm_prof_sch
  tr_mp_pol --> sim_config
  tr_mp_pol --> pitch_mod
  tr_mp_pol --> player_state
  tr_mp_pol --> instr
  tr_mp_pol --> tr_mp_net
  tr_mp_pol --> tr_ro_enc
  tr_mp_main["training/mappo/__main__.py"] --> pm_prof_st
  tr_mp_main --> tr_im_st
  tr_mp_main --> tr_mp_sch
  tr_mp_main --> tr_mp_trn
  tr_mp_init["training/mappo/__init__.py"] --> tr_mp_buf
  tr_mp_init --> tr_mp_net
  tr_mp_init --> tr_mp_pol
  tr_mp_init --> tr_mp_sch
  tr_mp_init --> tr_mp_st
  tr_mp_init --> tr_mp_trn
  tr_ev_run --> tr_mp_net
  tr_ev_run --> tr_mp_pol
  tr_ev_eval --> tr_mp_net
  tr_ev_main --> tr_mp_st
  test_mp["tests/unit/test_mappo.py"] --> pm_beh_init
  test_mp --> pm_beh_sch
  test_mp --> engine
  test_mp --> pitch_mod
  test_mp --> replay_trans
  test_mp --> world_state
  test_mp --> formations
  test_mp --> tr_ev_init
  test_mp --> tr_mp_init
  test_mp --> tr_mp_main
  test_mp --> tr_ro_enc
  test_mp --> tr_ro_sch
  test_mp --> test_ev
  tr_exp_sch["training/experiments/schemas.py"] --> coordinates
  tr_exp_sch --> exp_cfg["experiments/configs/research_suite.yaml"]
  tr_exp_sch --> tr_ev_sch
  tr_exp_rep["training/experiments/report.py"] --> tr_exp_sch
  tr_exp_run["training/experiments/runner.py"] --> pm_beh_sch
  tr_exp_run --> pm_beh_spl
  tr_exp_run --> pm_beh_st
  tr_exp_run --> pm_prof_sch
  tr_exp_run --> pm_prof_st
  tr_exp_run --> tr_ev_init
  tr_exp_run --> tr_exp_sch
  tr_exp_run --> tr_exp_trk
  tr_exp_run --> tr_im_init
  tr_exp_run --> tr_im_mod
  tr_exp_run --> tr_mp_init
  tr_exp_run --> tr_mp_net
  tr_exp_run --> tr_rw_sch
  tr_exp_run --> tr_ro_sch
  tr_exp_main["training/experiments/__main__.py"] --> tr_exp_rep
  tr_exp_main --> tr_exp_run
  tr_exp_main --> tr_exp_sch
  tr_exp_init["training/experiments/__init__.py"] --> tr_exp_rep
  tr_exp_init --> tr_exp_run
  tr_exp_init --> tr_exp_sch
  tr_exp_init --> tr_exp_trk
  test_exp["tests/unit/test_research_experiments.py"] --> pm_beh_init
  test_exp --> pm_beh_sch
  test_exp --> pm_prof_gen
  test_exp --> pm_prof_sch
  test_exp --> test_ev
  test_exp --> tr_ev_init
  test_exp --> tr_exp_init
  test_exp --> tr_exp_main
  test_exp --> tr_im_init
  test_adv_rules["tests/unit/test_advanced_rules_and_substitutions.py"] --> action_schemas
  test_adv_rules --> ball_state
  test_adv_rules --> sim_config
  test_adv_rules --> coordinates
  test_adv_rules --> engine
  test_adv_rules --> event_schemas
  test_adv_rules --> pitch_mod
  test_adv_rules --> player_state
  test_adv_rules --> pl_agent
  test_adv_rules --> replay_init
  test_adv_rules --> rule_pol
  test_adv_rules --> rules_init
  test_adv_rules --> world_state
  test_adv_rules --> formations

  bk_sch["backend/api/schemas/api_models.py"] --> pm_ing_sch
  bk_sch --> coordinates
  bk_sch --> event_schemas
  bk_sch --> player_state
  bk_sch --> world_state
  bk_sch --> formations
  bk_sch --> instr
  bk_cat["backend/services/catalog_service.py"] --> bk_sch
  bk_cat --> pm_ing_reg["player_model/ingestion/registry.py"]
  bk_cat --> pm_ing_regs["player_model/ingestion/registrations.py"]
  bk_cat --> pm_prof_sch
  bk_cat --> pm_prof_st
  bk_cat --> pitch_mod
  bk_cat --> player_state
  bk_cat --> formations
  bk_exp["backend/services/experiment_service.py"] --> bk_sch
  bk_mgr["backend/services/match_manager.py"] --> bk_sch
  bk_mgr --> bk_cat
  bk_mgr --> pm_prof_sch
  bk_mgr --> sim_config
  bk_mgr --> coordinates
  bk_mgr --> engine
  bk_mgr --> event_schemas
  bk_mgr --> pitch_mod
  bk_mgr --> player_state
  bk_mgr --> replay_trans
  bk_mgr --> replay_rec
  bk_mgr --> replay_schemas
  bk_mgr --> world_state
  bk_mgr --> controller
  bk_mgr --> formations
  bk_mgr --> instr
  bk_r_cat["backend/api/routes/catalog.py"] --> bk_sch
  bk_r_cat --> bk_cat
  bk_r_mat["backend/api/routes/matches.py"] --> bk_sch
  bk_r_mat --> bk_mgr
  bk_r_mat --> event_schemas
  bk_r_mat --> replay_schemas
  bk_r_exp["backend/api/routes/experiments.py"] --> bk_sch
  bk_r_exp --> bk_exp
  bk_ws["backend/api/websocket/matches_ws.py"] --> bk_mgr
  bk_main["backend/main.py"] --> bk_r_cat
  bk_main --> bk_r_exp
  bk_main --> bk_r_mat
  bk_main --> bk_ws
  bk_main --> bk_cat
  bk_main --> bk_exp
  bk_main --> bk_mgr
  dt_cli["visualization/desktop/client.py"] --> bk_sch
  dt_cli --> bk_main
  dt_cli --> event_schemas
  dt_cli --> replay_schemas
  dt_cli --> formations
  dt_cli --> instr
  dt_pitch["visualization/desktop/pitch_widget.py"] --> bk_sch
  dt_pitch --> ball_state
  dt_pitch --> coordinates
  dt_pitch --> pitch_mod
  dt_pitch --> player_state
  dt_pitch --> world_state
  dt_pitch --> vis_proj
  dt_scr_home["visualization/desktop/screens/home_screen.py"] --> bk_sch
  dt_scr_home --> dt_cli
  dt_scr_team["visualization/desktop/screens/team_selection_screen.py"] --> bk_sch
  dt_scr_team --> dt_cli
  dt_scr_lineup["visualization/desktop/screens/lineup_builder_screen.py"] --> bk_sch
  dt_scr_lineup --> formations
  dt_scr_lineup --> instr
  dt_scr_lineup --> dt_cli
  dt_scr_lineup --> dt_scr_team
  dt_scr_tac["visualization/desktop/screens/tactical_setup_screen.py"] --> bk_sch
  dt_scr_tac --> formations
  dt_scr_tac --> instr
  dt_scr_tac --> dt_cli
  dt_scr_tac --> dt_pitch
  dt_scr_tac --> dt_scr_team
  dt_scr_view["visualization/desktop/screens/match_viewer_screen.py"] --> bk_sch
  dt_scr_view --> event_schemas
  dt_scr_view --> instr
  dt_scr_view --> dt_cli
  dt_scr_view --> dt_pitch
  dt_scr_view --> vis_hud
  dt_scr_view --> vis_play
  dt_scr_rep["visualization/desktop/screens/match_report_screen.py"] --> bk_sch
  dt_scr_rep --> event_schemas
  dt_scr_rep --> dt_cli
  dt_scr_rep --> dt_pitch
  dt_scr_rep --> vis_hud
  dt_scr_rep --> vis_play
  dt_scr_init["visualization/desktop/screens/__init__.py"] --> dt_scr_home
  dt_scr_init --> dt_scr_team
  dt_scr_init --> dt_scr_lineup
  dt_scr_init --> dt_scr_tac
  dt_scr_init --> dt_scr_view
  dt_scr_init --> dt_scr_rep
  dt_win["visualization/desktop/main_window.py"] --> bk_sch
  dt_win --> dt_cli
  dt_win --> dt_scr_init
  dt_main["visualization/desktop/__main__.py"] --> dt_win
  dt_init["visualization/desktop/__init__.py"] --> dt_cli
  test_bk["tests/unit/test_backend_api.py"] --> bk_sch
  test_bk --> bk_main
  test_bk --> replay_play
  test_bk --> replay_schemas
  test_bk --> dt_cli
  test_ui["tests/unit/test_pyside6_desktop_ui.py"] --> bk_sch
  test_ui --> formations
  test_ui --> instr
  test_ui --> dt_cli
  test_ui --> dt_win
  test_ui --> dt_scr_init
  an_xg_sch["analytics/xg/schemas.py"] --> coordinates
  an_xg_mod["analytics/xg/model.py"] --> an_xg_sch
  an_xg_mod --> coordinates
  an_xg_mod --> pitch_mod
  an_hm["analytics/heatmaps/generator.py"] --> coordinates
  an_hm --> pitch_mod
  an_hm --> player_state
  an_hm --> world_state
  an_net["analytics/passing_networks/network.py"] --> coordinates
  an_net --> event_schemas
  an_rat["analytics/player_ratings/ratings.py"] --> coordinates
  an_rat --> event_schemas
  an_rat --> player_state
  an_rep["analytics/reports/match_analytics.py"] --> an_hm
  an_rep --> an_net
  an_rep --> an_rat
  an_rep --> an_xg_mod
  an_rep --> an_xg_sch
  an_rep --> event_schemas
  an_rep --> pitch_mod
  an_rep --> world_state
  bk_r_an["backend/api/routes/analytics.py"] --> an_rep
  bk_r_an --> bk_mgr
  bk_main --> bk_r_an
  dt_an_cv["visualization/desktop/analytics_canvas.py"] --> an_hm
  dt_an_cv --> an_net
  dt_an_cv --> an_rep
  dt_an_cv --> vis_proj
  dt_scr_res["visualization/desktop/screens/research_dashboard_screen.py"] --> dt_an_cv
  dt_scr_res --> dt_cli
  scr_ver["scripts/verify_reproducibility.py"] --> sim_config
  scr_ver --> replay_play
  scr_ver --> run_match
  scr_ver --> tr_exp_sch
  test_an["tests/unit/test_analytics_and_dashboard.py"] --> an_rep
  test_an --> bk_main
  test_an --> dt_win
  test_pkg["tests/unit/test_packaging_and_reproducibility.py"] --> scr_ver
  pm_ing_cov["player_model/ingestion/provider_coverage.py"] --> httpx_dep["httpx"]
  pm_ing_reg --> pm_sch
  pm_ing_init --> pm_ing_reg
  scr_bench["scripts/benchmark_catalog.py"] --> bk_cat
  test_s27["tests/unit/test_season_aware_catalog.py"] --> pm_ing_reg
  test_s27 --> bk_cat
  pm_ing_regs --> pm_ing_reg
  pm_ing_init --> pm_ing_regs
  test_s28["tests/unit/test_squad_registrations.py"] --> pm_ing_regs
  pm_prof_ev["player_model/profiles/evidence.py"] --> pm_prof_sch
  pm_prof_gen --> pm_prof_ev
  bk_cat --> pm_prof_ev
  scr_xg["scripts/fit_xg_model.py"] --> an_xg_mod
  test_s29["tests/unit/test_step29_profiles_and_xg.py"] --> pm_prof_ev
  test_s29 --> an_xg_mod
  test_s29 --> bk_main
  pm_ing_sync["player_model/ingestion/sync.py"] --> pm_prof_gen
  pm_ing_sync --> pm_store
  pm_ing_init --> pm_ing_sync
  bk_cat --> pm_ing_sync
  test_s30["tests/unit/test_snapshot_sync.py"] --> pm_ing_sync
  test_s30 --> bk_main
  test_p2["tests/unit/test_phase2_manual_xi.py"] --> bk_cat
  test_p2 --> bk_main
  test_p2 --> replay_play
  test_s28 --> bk_main
  pm_ing_init --> pm_ing_cov
  test_cov["tests/unit/test_provider_coverage.py"] --> pm_ing_cov
  gk_pol --> pm_cond
  gk_pol --> pm_prof_sch
  gk_pol --> instr
  scr_s67 --> sim_config
  scr_s67 --> run_match
  scr_s67 --> replay_play
  scr_s68 --> sim_config
  scr_s68 --> ball_phys
  scr_s68 --> possession
  scr_s68 --> replay_play
  scr_s69 --> gk_pol
  scr_s69 --> roles
  scr_s69 --> run_match
  test_s67_69 --> sim_config
  test_s67_69 --> ball_phys
  test_s67_69 --> rule_pol
  test_s67_69 --> gk_pol
  test_s67_69 --> roles
  test_s67_69 --> engine
  test_s67_69 --> replay_play
  scr_s71 --> bk_mgr
  scr_s71 --> an_rep
  scr_s71 --> replay_play
  scr_s72 --> tr_ro_env
  scr_s72 --> tr_ro_sch
  scr_s73 --> an_xg_mod
```

## File inventory

| File | Purpose | Feature(s) | Depends on | Used by |
|---|---|---|---|---|
| `pyproject.toml` | Package metadata, optional `data`, `dev`, `ml`, `rl`, `api`, `desktop`, & `visualization` extras, package discovery, & pytest config | Milestone 0, Steps 12–23 | None | Test runner and environment |
| `.gitignore` | Git ignore rules for caches, env, and raw/bulk data | Milestone 0 skeleton | None | Git repository |
| `.env.example` | Local environment variable template | Milestone 0 skeleton | None | Developers |
| `README.md` | Project overview, coordinate summary, backend/UI launch & test commands | Milestone 0 & Steps 1–23 docs | `guide.md.md` | Contributors |
| `docs/architecture.md` | Coordinate convention, pitch geometry, physics, rules, GK, agents, engine, tactical controllers, replay, backend/UI, and dependency schemas | Milestone 0 & Steps 1–23 docs | `simulation/*`, `tactics/*`, `agents/*`, `backend/*`, `visualization/*` | Contributors |
| `data/README.md` | Data directory layout and licensing reminder | Milestone 0 skeleton | None | Contributors |
| `configs/simulation_default.yaml` | Default pitch, markings, timing, physics, GK, kick speeds, and action tick settings | Simulation config | `simulation/config.py` schema | `simulation/config.py`, tests |
| `simulation/__init__.py` | Simulation package marker | Milestone 0 skeleton | None | Python imports |
| `simulation/coordinates.py` | Pitch bounds, angle helpers, attacking-frame transforms | Step 1 coordinates | `pydantic` | State, pitch, physics, actions, rules, events, config, tactics, agents, tests |
| `simulation/actions/__init__.py` | Public action schema exports + lazy PEP 562 loader for role/validation/execution | Steps 1, 5 & 11 actions | `schemas.py`, `role_space.py`, `validation.py`, `execution.py` | Rules, replay, tests |
| `simulation/actions/schemas.py` | 10 typed `Action` models and `ActionLifecycleState` | Step 1 action contracts | `simulation/coordinates.py` | `player_state.py`, `ball_state.py`, `config.py`, `actions/*`, `agents/*` |
| `simulation/actions/role_space.py` | Role-aware action permission definitions (`GK` vs outfield) | Steps 1 & 5 action space | `schemas.py`, `player_state.py` | `validation.py`, `agents/action_space.py` |
| `simulation/actions/validation.py` | `validate_actions`, `validate_player_action`, `ValidationResult` | Steps 5 & 7 validation | `role_space.py`, `schemas.py`, `ball_state.py`, `config.py`, `coordinates.py`, `events/schemas.py`, `pitch.py`, `player_state.py`, `world_state.py` | `execution.py`, `actions/__init__.py`, tests |
| `simulation/actions/execution.py` | Lifecycle tick progression, eligibility rechecks, pass/shot/clear/GK execution & restart resumption | Steps 5 & 7 execution | `schemas.py`, `validation.py`, `ball_state.py`, `config.py`, `coordinates.py`, `events/schemas.py`, `physics/goalkeeper.py`, `movement.py`, `pitch.py`, `player_state.py`, `world_state.py` | `actions/__init__.py`, `rules/*`, tests |
| `simulation/rules/__init__.py` | Public rule module exports | Steps 6 & 22 rules | `goals.py`, `boundaries.py`, `periods.py`, `offside.py`, `fouls.py`, `substitutions.py` | `engine.py`, `replay/*`, tests |
| `simulation/rules/goals.py` | Whole-ball goal line crossing detection and goal kick-off stoppage | Step 6 goals | `actions/execution.py`, `ball_state.py`, `config.py`, `coordinates.py`, `events/schemas.py`, `pitch.py`, `player_state.py`, `world_state.py` | `rules/__init__.py`, `engine.py`, tests |
| `simulation/rules/boundaries.py` | Pitch boundary exit classification (`THROW_IN`, `GOAL_KICK`, `CORNER_KICK`) & restart activation | Step 6 boundaries | `actions/execution.py`, `ball_state.py`, `config.py`, `coordinates.py`, `events/schemas.py`, `pitch.py`, `player_state.py`, `world_state.py` | `rules/__init__.py`, `engine.py`, tests |
| `simulation/rules/periods.py` | Match clock progression, stoppage time, half-time, second-half start, and terminal full-time | Step 6 match clock | `actions/execution.py`, `ball_state.py`, `config.py`, `events/schemas.py`, `pitch.py`, `world_state.py` | `rules/__init__.py`, `engine.py`, `replay/period_transition.py`, tests |
| `simulation/rules/offside.py` | Law 11 offside line (`compute_offside_line_x`), pass candidate capture (`evaluate_pass_offside_candidates`), active involvement check (`check_offside`) & indirect free-kick restart | Step 22 offside | `actions/execution.py`, `ball_state.py`, `coordinates.py`, `events/schemas.py`, `physics/possession.py`, `pitch.py`, `player_state.py`, `world_state.py` | `rules/__init__.py`, `engine.py`, tests |
| `simulation/rules/fouls.py` | Deterministic tackle/collision foul detection (`check_fouls_and_cards`), `CardType` yellow / 2nd-yellow-red / red sanctions, free kicks & `PENALTY` restarts | Step 22 fouls, cards & penalties | `actions/*`, `ball_state.py`, `config.py`, `coordinates.py`, `events/schemas.py`, `pitch.py`, `player_state.py`, `world_state.py` | `rules/__init__.py`, `engine.py`, tests |
| `simulation/rules/substitutions.py` | Quota-enforced substitution validation/swaps (`can_substitute`, `apply_substitution`) and stoppage/halftime fatigue/injury swaps (`check_automatic_substitutions`) | Step 22 substitutions | `actions/schemas.py`, `ball_state.py`, `config.py`, `events/schemas.py`, `player_state.py`, `world_state.py` | `rules/__init__.py`, `engine.py`, tests |
| `simulation/player_state.py` | `PlayerState`, `MovementConstraints`, `GoalkeeperState`, `yellow_cards` & `red_card` | Steps 1, 2 & 22 state schemas | `coordinates.py`, `actions/schemas.py` | `world_state.py`, `config.py`, `physics/*`, `actions/*`, `rules/*`, `formations.py`, `agents/*`, tests |
| `simulation/ball_state.py` | `BallState`, `BallPossessionState`, `Spin3D`, `ActionOrigin` | Step 1 state schemas | `coordinates.py`, `actions/schemas.py` | `world_state.py`, `physics/*`, `actions/*`, `rules/*`, `agents/*`, tests |
| `simulation/config.py` | Versioned `SimulationConfig` (`PitchConfig`, `PhysicsConfig`, `RulesConfig`, `TimingConfig`, `ActionTimingConfig`) | Milestone 0, Steps 2–7 & 22 | `coordinates.py`, `actions/schemas.py`, `player_state.py` | `pitch.py`, `physics/*`, `actions/*`, `rules/*`, `agents/*`, tests |
| `simulation/pitch.py` | `Pitch`, `PitchBox`, `GoalMouth`, containment, clamping, half/box queries | Step 2 pitch geometry | `coordinates.py`, `config.py` | `world_state.py`, `physics/*`, `actions/*`, `rules/*`, `formations.py`, `agents/*`, tests |
| `simulation/world_state.py` | `WorldState`, clock/restart/`PendingOffsideState` schemas, squad sub tracking, player clamping, kick-off factory | Steps 1, 2, 6 & 22 world state | `coordinates.py`, `player_state.py`, `ball_state.py`, `pitch.py` | `events/schemas.py`, `actions/*`, `rules/*`, `engine.py`, `agents/*`, tests |
| `simulation/engine.py` | `SimulationEngine` (with optional `bench_agents` & `_ensure_substitute_agent`), `TickResult`, `TacticalControllerProtocol`, `is_player_decision_due`, `active_instructions`, `apply_external_world_update` | Steps 9, 11 & 22 engine loop | `agents/*`, `actions/*`, `physics/*`, `rules/*`, `tactics/instructions.py` | `replay/recorder.py`, `replay/player.py`, `run_match.py`, tests |
| `simulation/replay/__init__.py` | Public replay API exports | Step 11 replay package | `schemas.py`, `period_transition.py`, `recorder.py`, `player.py` | `run_match.py`, tests |
| `simulation/replay/schemas.py` | `ReproducibilityMetadata`, `StateHashRecord`, `RecordedTickInputs`, `MatchReplay`, `ReplayVerificationResult` | Step 11 replay contracts | `actions/schemas.py`, `config.py`, `coordinates.py`, `events/schemas.py`, `world_state.py`, `tactics/*` | `recorder.py`, `player.py`, `run_match.py`, tests |
| `simulation/replay/period_transition.py` | `pick_kickoff_taker`, `place_kickoff_taker_at_center`, `prepare_second_half_world` | Step 11 kickoff & second-half setup | `actions/execution.py`, `coordinates.py`, `pitch.py`, `player_state.py`, `rules/periods.py`, `world_state.py`, `tactics/formations.py` | `player.py`, `run_match.py` |
| `simulation/replay/recorder.py` | `hash_world_state`, `ReplayRecorder`, `.json`/`.json.gz` `save_replay` & `load_replay` | Step 11 recording & hashing | `actions/schemas.py`, `engine.py`, `events/schemas.py`, `replay/schemas.py`, `world_state.py`, `tactics/instructions.py` | `player.py`, `run_match.py`, tests |
| `simulation/replay/player.py` | `ReplayActionAgent`, `create_replay_engine` (`bench_agents` parity), & `replay_recorded_match` divergence verifier | Steps 11 & 22 replay verification | `agents/*`, `actions/schemas.py`, `engine.py`, `events/schemas.py`, `pitch.py`, `replay/*`, `world_state.py`, `tactics/instructions.py` | `run_match.py`, tests |
| `simulation/run_match.py` | `setup_match_engine`, `run_headless_match`, `has_illegal_possession`, `count_boundary_violations`, `HeadlessMatchSummary`, `HeadlessMatchResult`, CLI `main` | Steps 11, 12 & 18 headless runner & validity | `agents/player_agent.py`, `simulation/*`, `tactics/*` | CLI (`python -m simulation.run_match`), `training/evaluation/runner.py`, `visualization/pygame_viewer/app.py`, tests |
| `simulation/events/__init__.py` | Public event schema exports | Step 1 event contracts | `simulation/events/schemas.py` | `actions/*`, `rules/*`, `agents/*`, tests |
| `simulation/events/schemas.py` | `MatchEvent`, `MatchEventType` (incl. `FREE_KICK`, `PENALTY_KICK`, `SUBSTITUTION`), `EventOutcome` | Steps 1 & 22 event contracts | `coordinates.py`, `world_state.py` | `actions/*`, `rules/*`, `agents/*`, tests |
| `simulation/physics/__init__.py` | Public physics module exports | Steps 3, 4 & 7 physics | `movement.py`, `ball.py`, `collisions.py`, `possession.py`, `goalkeeper.py` | Future engine and tests |
| `simulation/physics/movement.py` | Turn-rate, acceleration, braking, speed-cap, clamping, and stamina | Step 3 movement physics | `coordinates.py`, `config.py`, `pitch.py`, `player_state.py` | `physics/__init__.py`, `actions/execution.py`, tests |
| `simulation/physics/ball.py` | Ball sync, ground friction, air drag, gravity, and ground bounce | Step 3 ball physics | `coordinates.py`, `config.py`, `ball_state.py`, `player_state.py` | `physics/__init__.py`, `possession.py`, `goalkeeper.py`, tests |
| `simulation/physics/collisions.py` | Swept circle/ball contacts and order-independent player collision resolution | Step 3 collision physics | `coordinates.py`, `pitch.py`, `player_state.py` | `physics/__init__.py`, `possession.py`, `goalkeeper.py`, tests |
| `simulation/physics/possession.py` | Ordered swept contact resolution, tie-breaks, contests, and deflections | Step 4 possession | `coordinates.py`, `config.py`, `ball_state.py`, `player_state.py`, `ball.py`, `collisions.py` | `physics/__init__.py`, tests |
| `simulation/physics/goalkeeper.py` | Swept GK save reach, catch vs parry, dive recovery, and distribution launch | Step 7 goalkeeper physics | `actions/schemas.py`, `ball_state.py`, `config.py`, `coordinates.py`, `ball.py`, `collisions.py`, `player_state.py` | `physics/__init__.py`, `actions/execution.py`, tests |
| `agents/__init__.py` | Agents package marker | Milestone 0 skeleton | None | Python imports |
| `agents/action_space.py` | Re-export of role-aware action permissions (`GK` vs outfield) | Step 1 action space | `simulation/actions/role_space.py` | Tests and future agent policies |
| `agents/memory.py` | `AgentMemory`, `EntitySighting`, `ActionOutcomeSummary` (bounded memory & expiry) | Step 8 memory | `actions/schemas.py`, `ball_state.py`, `coordinates.py`, `player_state.py` | `observations.py`, `base.py`, `player_agent.py`, `policies/rule_based.py`, tests |
| `agents/observations.py` | `AgentObservation`, `ObservationConfig`, sight-cone filter, and interception risk | Step 8 perception | `memory.py`, `ball_state.py`, `coordinates.py`, `events/schemas.py`, `pitch.py`, `player_state.py`, `world_state.py` | `base.py`, `player_agent.py`, `policies/*`, tests |
| `agents/base.py` | `BasePlayerAgent` ABC and `ActionPolicy` protocol | Step 8 interface | `memory.py`, `observations.py`, `actions/schemas.py`, `player_state.py`, `world_state.py`, `tactics/instructions.py` | `player_agent.py` |
| `agents/policies/__init__.py` | Policy package exports with lazy PEP 562 `ImitationPolicy` (`torch`) loading | Steps 7, 8, 15, 17, 19 & 23 policies | `goalkeeper.py`, `rule_based.py`, `utility.py`, `rl_policy.py` (lazy `imitation.py`) | `player_agent.py`, tests |
| `agents/policies/goalkeeper.py` | `SimpleGoalkeeperPolicy` (positioning, sweeper-keeper, catch/parry, distribution) | Step 7 & 8 GK policy | `observations.py`, `actions/schemas.py`, `ball_state.py`, `config.py`, `coordinates.py`, `pitch.py`, `player_state.py`, `world_state.py`, `tactics/instructions.py` | `policies/__init__.py`, `rule_based.py`, `utility.py`, tests |
| `agents/policies/rule_based.py` | `RuleBasedPolicy` and shared anchor/movement helpers (`compute_dynamic_anchor`, `move_toward`, `resolve_player_anchor`) | Steps 8, 10 & 15 baseline policy | `memory.py`, `observations.py`, `goalkeeper.py`, `actions/schemas.py`, `ball_state.py`, `config.py`, `coordinates.py`, `pitch.py`, `player_state.py`, `world_state.py`, `formations.py`, `instructions.py`, `roles.py` | `policies/__init__.py`, `utility.py`, `player_agent.py`, tests |
| `agents/policies/utility.py` | `UtilityPolicy`, `UtilityWeightsConfig`, `ScoredActionCandidate`, role priors, and factor scoring | Steps 15–16 utility AI | `memory.py`, `observations.py`, `goalkeeper.py`, `rule_based.py`, `player_model/behaviour/schemas.py`, `player_model/embeddings/conditioning.py`, `player_model/profiles/schemas.py`, `simulation/*`, `tactics/*` | `policies/__init__.py`, `imitation.py`, `player_agent.py`, tests |
| `agents/policies/imitation.py` | `ImitationPolicy` (`from_checkpoint`, standalone & utility prior blend modes, deterministic & seeded stochastic selection) | Step 17 imitation policy | `memory.py`, `observations.py`, `utility.py`, `player_model/*`, `simulation/*`, `tactics/instructions.py`, `training/imitation/*` | `policies/__init__.py`, `player_agent.py`, tests |
| `agents/policies/rl_policy.py` | `RLActionChoice` (12 actions), legality masking (`compute_rl_action_mask`), `decode_rl_action`, and `RLPolicy` | Step 19 multi-agent policy API | `memory.py`, `observations.py`, `goalkeeper.py`, `rule_based.py`, `utility.py`, `player_model/*`, `simulation/*`, `tactics/instructions.py` | `policies/__init__.py`, `player_agent.py`, `training/rollout/env.py`, tests |
| `agents/player_agent.py` | `PlayerAgent`, order-independent `_build_agents`, `create_baseline_agents`, `create_utility_agents`, `create_imitation_agents` (lazy `torch`), and `create_rl_agents` factories | Steps 8, 15–17, 19 & 23 agents | `base.py`, `memory.py`, `observations.py`, `rule_based.py`, `utility.py`, `rl_policy.py`, `player_model/*`, `simulation/*`, `tactics/instructions.py` (lazy `imitation.py`) | `run_match.py`, `backend/services/match_manager.py`, `training/rollout/env.py`, `engine.py`, tests |
| `tactics/__init__.py` | Public tactics package exports | Step 10 tactics API | `adaptation.py`, `controller.py`, `formations.py`, `instructions.py`, `roles.py` | Tests and future runner |
| `tactics/formations.py` | `4-3-3` and `4-4-2` templates and 22-player kick-off placement | Step 2 player initialization | `coordinates.py`, `pitch.py`, `player_state.py` | `roles.py`, `rule_based.py`, tests |
| `tactics/roles.py` | `RoleAssignmentKind`, `PlayerRoleInstruction`, arrival-time presser selection (profile-aware `_presser_cost`), spaced anchors | Steps 10 & 15 role assignments | `player_model/embeddings/conditioning.py`, `player_model/profiles/schemas.py`, `coordinates.py`, `pitch.py`, `player_state.py`, `world_state.py`, `formations.py` | `instructions.py`, `controller.py`, `rule_based.py`, `utility.py`, `tactics/__init__.py`, tests |
| `tactics/instructions.py` | `TeamInstruction`, `TacticalMode`, `BuildUpStyle`, `TransitionStyle`, `role_assignments` | Steps 8 & 10 tactical input | `coordinates.py`, `formations.py`, `roles.py` | `adaptation.py`, `controller.py`, `agents/*`, `simulation/engine.py`, tests |
| `tactics/adaptation.py` | `AdaptationConfig`, `TacticalAdaptationState`, urgency scoring, hysteresis mode switching, instruction derivation | Step 10 tactical hysteresis | `player_state.py`, `world_state.py`, `instructions.py` | `controller.py`, `tactics/__init__.py`, tests |
| `tactics/controller.py` | `BasicTacticalController`, `create_team_controllers`, `is_tactical_review_due` (20-tick review, cache & profile forwarding) | Steps 10 & 15 team controllers | `player_model/profiles/schemas.py`, `config.py`, `pitch.py`, `world_state.py`, `adaptation.py`, `instructions.py`, `roles.py` | `tactics/__init__.py`, `simulation/engine.py` integration, tests |
| `tests/__init__.py` | Tests package marker | Milestone 0 skeleton | None | Pytest |
| `tests/unit/__init__.py` | Unit tests package marker | Milestone 0 skeleton | None | Pytest |
| `tests/unit/test_coordinates.py` | Coordinate and transform unit tests | Step 1 verification | `simulation/coordinates.py` | Pytest |
| `tests/unit/test_state_schemas.py` | Player, ball, clock, and world invariant tests | Step 1 verification | `simulation/*` | Pytest |
| `tests/unit/test_action_and_event_schemas.py` | Action union, lifecycle, role space, and event tests | Step 1 verification | `simulation/*`, `agents/action_space.py` | Pytest |
| `tests/unit/test_simulation_config.py` | Config validation and YAML/JSON load tests | Steps 1–7 verification | `simulation/config.py`, `configs/simulation_default.yaml` | Pytest |
| `tests/unit/test_pitch.py` | Pitch dimensions, markings, goals, and clamping tests | Step 2 verification | `simulation/pitch.py`, `coordinates.py` | Pytest |
| `tests/unit/test_formations_and_player_setup.py` | Formation, 22-player symmetry, clamping, and kick-off state tests | Step 2 verification | `formations.py`, `world_state.py`, `pitch.py` | Pytest |
| `tests/unit/test_movement_physics.py` | Turn rate, acceleration, braking, boundaries, and fatigue tests | Step 3 verification | `simulation/physics/movement.py`, `pitch.py`, `config.py` | Pytest |
| `tests/unit/test_ball_physics.py` | Ball sync, ground friction, gravity, air drag, and bounce tests | Step 3 verification | `simulation/physics/ball.py`, `config.py` | Pytest |
| `tests/unit/test_collision_physics.py` | Player separation, order-independence, and swept contact tests | Step 3 verification | `simulation/physics/collisions.py`, `pitch.py` | Pytest |
| `tests/unit/test_possession.py` | Possession transitions, tie-breaks, deflections, contests, and cooldown tests | Step 4 verification | `simulation/physics/possession.py`, `world_state.py`, `config.py` | Pytest |
| `tests/unit/test_pass_and_shot_actions.py` | Validation rejections, lifecycle ticks, passes, shots, restarts, and movement commands | Step 5 verification | `simulation/actions/*`, `world_state.py`, `config.py`, `pitch.py` | Pytest |
| `tests/unit/test_rules_goals_boundaries_clock.py` | Whole-ball goal crossing, grazes, boundary restarts, and match clock period transitions | Step 6 verification | `simulation/rules/*`, `simulation/actions/*`, `world_state.py`, `config.py`, `pitch.py` | Pytest |
| `tests/unit/test_goalkeeper.py` | Goalkeeper catch, parry, dive recovery, distribution, positioning, and sweeper tests | Step 7 verification | `policies/goalkeeper.py`, `simulation/actions/*`, `world_state.py`, `config.py`, `pitch.py` | Pytest |
| `tests/unit/test_observations_and_memory.py` | Sight-cone filtering, unseen-opponent invariance, sighting expiry, and bounded memory tests | Step 8 verification | `agents/observations.py`, `agents/memory.py`, `world_state.py`, `pitch.py` | Pytest |
| `tests/unit/test_baseline_agents.py` | 22-agent creation, kick-off validation, and rule-based action selection tests | Step 8 verification | `agents/player_agent.py`, `tactics/*`, `simulation/*` | Pytest |
| `tests/unit/test_simultaneous_collection.py` | Shared snapshot consistency, 4-tick cadence, and order-independence tests | Step 9 verification | `simulation/engine.py`, `agents/player_agent.py`, `tactics/*` | Pytest |
| `tests/unit/test_tactical_controllers.py` | Presser arrival-time, anchor spacing, hysteresis/hold-time, 20-tick caching, and 2-controller engine replay tests | Step 10 verification | `agents/player_agent.py`, `simulation/*`, `tactics/*` | Pytest |
| `tests/unit/test_headless_matches_and_replay.py` | Two-half headless execution, seed reproducibility, gzipped replay verification, divergence tick reporting, multi-seed, & CLI tests | Step 11 verification | `simulation/run_match.py`, `simulation/replay/*`, `simulation/events/schemas.py`, `simulation/world_state.py` | Pytest |
| `visualization/__init__.py` | Visualization root package marker | Step 12 2D viewer | None | Python imports |
| `visualization/replay/__init__.py` | Public visualization replay playback exports | Step 12 replay viewer | `playback.py` | `pygame_viewer/app.py`, tests |
| `visualization/replay/playback.py` | `PlaybackController`, `PlaybackFrame`, `PLAYBACK_SPEED_FACTORS`, `build_replay_trace`, display interpolation | Steps 12–13 playback & interpolation | `simulation/coordinates.py`, `simulation/events/schemas.py`, `simulation/pitch.py`, `simulation/player_state.py`, `simulation/replay/*`, `simulation/world_state.py` | `pygame_viewer/app.py`, tests |
| `visualization/pygame_viewer/__init__.py` | Public Pygame viewer API exports with lazy PEP 562 `pygame` module loading | Steps 12 & 23 viewer API | `hud.py`, `projection.py` (lazy `app.py`, `renderer.py`) | Desktop HUD/projection reuse, tests, CLI |
| `visualization/pygame_viewer/__main__.py` | `python -m visualization.pygame_viewer` CLI launcher | Step 12 viewer CLI | `app.py` | Interactive/headless viewer runs |
| `visualization/pygame_viewer/projection.py` | `ViewportConfig` and aspect-preserving `PitchTransform` | Step 12 coordinate projection | `simulation/coordinates.py`, `simulation/pitch.py` | `renderer.py`, `app.py`, tests |
| `visualization/pygame_viewer/hud.py` | `HudSnapshot`, score/clock/possession/event line formatters | Step 12 HUD formatting | `simulation/ball_state.py`, `simulation/events/schemas.py`, `simulation/world_state.py` | `renderer.py`, tests |
| `visualization/pygame_viewer/renderer.py` | `PygameMatchRenderer` drawing pitch, goals, 22 players, ball, HUD, and event panel | Step 12 Pygame rendering | `simulation/*`, `hud.py`, `projection.py`, `pygame` | `app.py`, tests |
| `visualization/pygame_viewer/app.py` | `run_live_viewer`, `run_replay_viewer`, keybinds, and CLI `main` | Step 12 live & replay loops | `simulation/*`, `tactics/formations.py`, `visualization/*`, `pygame` | `__init__.py`, `__main__.py`, tests |
| `tests/unit/test_visualization_2d.py` | Pitch projection, playback controller, 60 FPS interpolation, jump resets, frame timing, & Pygame CLI tests | Steps 12–13 verification | `simulation/*`, `tactics/*`, `visualization/*`, `pygame` | Pytest |
| `docs/data_sources.md` | Legal data source evaluations, StatsBomb Open Data license/attribution, & §6.2 checklist | Step 13 governance & §24.4 | `guide.md.md` | Contributors |
| `player_model/__init__.py` | Player modelling package marker | Step 13 player data | None | Python imports |
| `player_model/ingestion/__init__.py` | Public ingestion schema, provider, StatsBomb, & storage exports | Step 13 ingestion API | `provider.py`, `schemas.py`, `statsbomb.py`, `storage.py` | CLI & tests |
| `player_model/ingestion/__main__.py` | `python -m player_model.ingestion` CLI for fetch, validate, and processed storage | Step 13 ingestion CLI | `statsbomb.py`, `storage.py`, `coverage.py` | Developers & pipelines |
| `player_model/ingestion/schemas.py` | `DataProvenance`, `PlayerIdentityRecord`, `RawSeasonStatsRecord`, `IngestedEventRecord`, `IngestedMatchRecord`, `IngestedDatasetBundle` | Step 13 ingestion schemas | `simulation/coordinates.py`, `simulation/player_state.py` | `provider.py`, `statsbomb.py`, `storage.py`, `coverage.py`, `features/per90.py`, `profiles/*`, tests |
| `player_model/ingestion/provider.py` | Provider-agnostic `PlayerDataProvider` protocol | Step 13 decoupling | `schemas.py` | `statsbomb.py` & future providers |
| `player_model/ingestion/statsbomb.py` | `StatsBombOpenDataProvider`, `fetch_statsbomb_open_data` immutable downloader, coord & stat adapters | Step 13 real data adapter | `schemas.py`, `simulation/coordinates.py`, `simulation/player_state.py` | `ingestion/__init__.py`, `ingestion/__main__.py`, tests |
| `player_model/ingestion/storage.py` | `save_ingested_dataset` (`.json.gz`) and `load_ingested_dataset` separated from `data/raw` | Step 13 storage separation | `schemas.py`, `player_model/validation/coverage.py` | `ingestion/__main__.py`, `profiles/__main__.py`, tests |
| `player_model/validation/__init__.py` | Public validation module exports | Step 13 validation API | `coverage.py` | CLI & tests |
| `player_model/validation/coverage.py` | `DatasetValidationReport` and `validate_ingested_dataset` (2 XIs + GK & fixture rejection) | Step 13 dataset validation | `schemas.py`, `simulation/player_state.py` | `storage.py`, `ingestion/__main__.py`, `profiles/generator.py`, tests |
| `tests/unit/test_player_data_ingestion.py` | StatsBomb coord/role transforms, two-XI/GK coverage enforcement, fixture label rejection, immutability & storage tests | Step 13 verification | `player_model/*`, `simulation/player_state.py` | Pytest |
| `player_model/features/__init__.py` | Public feature engineering exports | Step 14 features API | `per90.py` | `profiles/*`, tests |
| `player_model/features/per90.py` | `PlayerFeatureRow`, `compute_player_feature_row`, contextual pass rates, & `split_bundle_by_matches` | Step 14 per-90 & leakage split | `player_model/ingestion/schemas.py`, `simulation/coordinates.py` | `profiles/*`, tests |
| `player_model/normalization/__init__.py` | Public normalization & shrinkage exports | Step 14 normalization API | `percentiles.py` | `profiles/*`, tests |
| `player_model/normalization/percentiles.py` | `DerivedFeatureMetadata`, `ROLE_TO_GROUP`, cohort percentile ranking & §7.6 shrinkage formula | Step 14 normalization | `simulation/coordinates.py`, `simulation/player_state.py` | `profiles/*`, tests |
| `player_model/profiles/__init__.py` | Public player profile API exports | Step 14 profiles API | `schemas.py`, `generator.py`, `storage.py` | Tests and future policies |
| `player_model/profiles/__main__.py` | `python -m player_model.profiles` generate & `--inspect` CLI | Step 14 profile inspection | `ingestion/storage.py`, `profiles/*` | Developers & users |
| `player_model/profiles/schemas.py` | `ProfileGenerationConfig`, `ProfileDataQuality`, `PlayerProfile`, `PlayerProfileCohort` | Step 14 profile schema | `features/per90.py`, `ingestion/schemas.py`, `normalization/percentiles.py`, `simulation/*` | `generator.py`, `storage.py`, tests |
| `player_model/profiles/generator.py` | Declarative `_ATTRIBUTE_SPECS`, cohort percentile & shrinkage evaluation, `generate_player_profiles` | Step 14 profile generation | `features/*`, `ingestion/*`, `normalization/*`, `profiles/schemas.py`, `validation/*` | `profiles/__init__.py`, `profiles/__main__.py`, tests |
| `player_model/profiles/storage.py` | `.json.gz` + `cohort_index.json` persistence (`save_player_profiles`, `load_player_profiles`, `select_player_profile`) | Step 14 profile storage | `profiles/schemas.py` | `profiles/__main__.py`, tests |
| `player_model/embeddings/__init__.py` | Public player conditioning vector exports | Step 15 conditioning | `conditioning.py` | Tests & policies |
| `player_model/embeddings/conditioning.py` | `PlayerConditioningVector`, `_resolve_conditioning_mode`, and `extract_conditioning_vector` supporting stats-only vs stats+behaviour ablations | Steps 15–16 conditioning | `player_model/behaviour/schemas.py`, `player_model/normalization/percentiles.py`, `player_model/profiles/schemas.py`, `simulation/coordinates.py`, `simulation/player_state.py` | `agents/policies/utility.py`, `tactics/roles.py`, `player_model/embeddings/__init__.py`, tests |
| `player_model/behaviour/__init__.py` | Public behavioural event data, extraction, splits, & storage API exports | Step 16 behavioural data | `schemas.py`, `extractor.py`, `splits.py`, `storage.py` | Policies, imitation pipeline, & tests |
| `player_model/behaviour/schemas.py` | `BehaviouralActionLabel`, `CoarseDecisionClass`, `PitchZone`, `PassDirectionBin`, `PassLengthBin`, `RiskTier`, `BehaviouralConfig`, `ContextualBehaviourExample`, `PlayerBehaviouralProfile`, `BehaviouralDataset` | Step 16 schemas | `player_model/ingestion/schemas.py`, `simulation/coordinates.py`, `simulation/player_state.py` | `extractor.py`, `splits.py`, `storage.py`, `conditioning.py`, `utility.py`, `player_agent.py`, tests |
| `player_model/behaviour/extractor.py` | Chronological contextual event extractor (`build_contextual_behaviour_examples`), `classify_pitch_zone`, & shrunk cohort behavioural fingerprints (`build_behavioural_dataset`) | Step 16 extraction | `behaviour/schemas.py`, `ingestion/schemas.py`, `normalization/percentiles.py`, `validation/coverage.py`, `simulation/coordinates.py`, `simulation/player_state.py` | `splits.py`, `__main__.py`, `__init__.py`, tests |
| `player_model/behaviour/splits.py` | `BehaviouralSplitResult`, `split_behaviour_by_matches`, `split_behaviour_temporal`, `split_behaviour_by_players`, `assert_disjoint_splits` | Step 16 leakage-free splits | `behaviour/extractor.py`, `behaviour/schemas.py`, `ingestion/schemas.py` | `__init__.py`, tests, future imitation pipeline |
| `player_model/behaviour/storage.py` | `save_behavioural_dataset` (`.json.gz` + summary + optional Parquet), `load_behavioural_dataset`, `export_examples_parquet`, `select_player_behaviour` | Step 16 persistence | `behaviour/schemas.py`, optional `pyarrow` | `__main__.py`, `__init__.py`, tests |
| `player_model/behaviour/__main__.py` | `python -m player_model.behaviour` extract, Parquet export, & `--inspect` CLI | Step 16 CLI | `behaviour/{extractor,storage}.py`, `ingestion/storage.py` | Developers, evaluation scripts, & tests |
| `training/__init__.py` | ML training root package marker | Step 17 imitation & RL | None | Python imports |
| `training/imitation/__init__.py` | Public imitation training, encoding, checkpoint, & evaluation API exports | Step 17 imitation API | `features.py`, `model.py`, `schemas.py`, `storage.py`, `trainer.py` | Agents, CLI, & tests |
| `training/imitation/schemas.py` | `ImitationTrainingConfig`, `ImitationEvalMetrics`, & `ImitationArtifactMetadata` | Step 17 schemas | `player_model/ingestion/schemas.py`, `simulation/coordinates.py` | `trainer.py`, `storage.py`, `__main__.py`, tests |
| `training/imitation/features.py` | Canonical zero-skew 37-dim `encode_example_features` & `encode_observation_features` | Step 17 feature parity | `agents/observations.py`, `player_model/{behaviour,embeddings,normalization}/*`, `simulation/*` | `model.py`, `trainer.py`, `imitation.py`, tests |
| `training/imitation/model.py` | Shared parameter-conditioned `ActionImitationNet` & `predict_from_features` | Step 17 PyTorch MLP | `features.py`, `simulation/coordinates.py`, `torch` | `trainer.py`, `storage.py`, `imitation.py`, `player_agent.py`, tests |
| `training/imitation/trainer.py` | `build_imitation_tensors`, `evaluate_imitation_model` (NLL/ECE/Brier/JSD), & seeded `train_imitation_model` | Step 17 training loop | `player_model/*`, `features.py`, `model.py`, `schemas.py`, `torch` | `storage.py`, `__main__.py`, `__init__.py`, tests |
| `training/imitation/storage.py` | `save_imitation_checkpoint` (`imitation_model.pt`, metadata JSON, `model_card.md`) & `load_imitation_checkpoint` | Step 17 checkpoints & card | `features.py`, `model.py`, `schemas.py`, `trainer.py`, `torch` | `imitation.py`, `__main__.py`, `__init__.py`, tests |
| `training/imitation/__main__.py` | `python -m training.imitation` default match-holdout training & calibration CLI | Step 17 CLI | `player_model/*`, `schemas.py`, `storage.py`, `trainer.py` | Developers, evaluation scripts, & tests |
| `training/evaluation/__init__.py` | Public behavioural fidelity & realism evaluation exports | Step 18 evaluation API | `evaluator.py`, `metrics.py`, `runner.py`, `schemas.py` | CLI & tests |
| `training/evaluation/schemas.py` | `PolicyVariant`, `RealismThresholdConfig`, `FidelityEvaluationConfig` (incl. `use_tactical_controllers`), `ConfidenceInterval`, validity/fidelity report schemas | Steps 18 & 21 schemas | `simulation/coordinates.py`, `simulation/player_state.py`, `tactics/formations.py` | `metrics.py`, `runner.py`, `evaluator.py`, `training/experiments/*`, tests |
| `training/evaluation/metrics.py` | `distribution_jsd`, `smoothed_kl_divergence`, `earth_movers_distance_1d`, `pearson_correlation`, `compute_confidence_interval` | Step 18 metrics | `schemas.py`, `training/imitation/trainer.py`, `scipy`, `numpy` | `evaluator.py`, `__init__.py`, tests |
| `training/evaluation/runner.py` | `assign_reference_lineups`, `run_variant_matches`, `finalize_player_metrics` (multi-seed trace & replay verification, optional controllers & `PolicyVariant.MAPPO`) | Steps 18, 20 & 21 sim runner | `agents/player_agent.py`, `player_model/*`, `simulation/*`, `tactics/*`, `training/imitation/model.py`, `training/mappo/*`, `schemas.py` | `evaluator.py`, `__init__.py`, tests |
| `training/evaluation/evaluator.py` | `compute_fidelity_metrics`, `evaluate_policy_variant`, `compare_policy_variants` (§20 multi-metric & E3 comparison + §25 claims) | Steps 18 & 20 evaluator | `metrics.py`, `runner.py`, `schemas.py`, `player_model/*`, `simulation/*`, `training/imitation/model.py`, `training/mappo/networks.py` | `__main__.py`, `__init__.py`, tests |
| `training/evaluation/__main__.py` | `python -m training.evaluation` comparative evaluation CLI (`--mappo-checkpoint` supported) | Steps 18 & 20 CLI | `player_model/*`, `evaluator.py`, `schemas.py`, `training/imitation/storage.py`, `training/mappo/storage.py` | Developers, CI workflows, & tests |
| `training/rewards/__init__.py` | Public modular §12 reward system exports | Step 19 reward API | `calculator.py`, `schemas.py` | `training/rollout/*`, tests |
| `training/rewards/schemas.py` | `RewardWeightsConfig`, `RewardComponentBreakdown`, and `StepRewardResult` contracts | Step 19 reward schemas | `simulation/coordinates.py` | `calculator.py`, `training/rollout/*`, tests |
| `training/rewards/calculator.py` | `RewardCalculator` (once-per-`event_id` deduplication, `elapsed_seconds` scaling, quality/off-role safeguards) & `compute_behaviour_kl_penalty` | Step 19 reward safeguards | `simulation/*`, `tactics/instructions.py`, `schemas.py`, `numpy` | `training/rollout/env.py`, tests |
| `training/rollout/__init__.py` | Public multi-agent environment, encoders, & hardware benchmark exports | Step 19 rollout API | `benchmark.py`, `encoding.py`, `env.py`, `schemas.py` | CLI & tests |
| `training/rollout/schemas.py` | `ControlledTeamsMode`, `OpponentPolicyMode`, `DiscreteSpaceSpec`/`BoxSpaceSpec`, `MultiAgentEnvConfig`, `RolloutBenchmarkReport` | Step 19 env & space specs | `simulation/coordinates.py`, `tactics/formations.py`, `training/rewards/schemas.py`, optional `gymnasium` | `env.py`, `benchmark.py`, `__main__.py`, tests |
| `training/rollout/encoding.py` | 59-dim `encode_multi_agent_observation` `(o_i, z_i, c_i)` & 173-dim CTDE `encode_global_state` | Step 19 encoders | `agents/observations.py`, `player_model/*`, `simulation/*`, `tactics/*`, `training/imitation/features.py` | `env.py`, `benchmark.py`, tests |
| `training/rollout/env.py` | `FootballMultiAgentEnv` (PettingZoo Parallel API compatible wrapper, action masks, CTDE `state()`, half-time resets, optional `to_pettingzoo_parallel_env`) | Step 19 multi-agent env | `agents/*`, `player_model/*`, `simulation/*`, `tactics/*`, `training/imitation/*`, `training/rewards/*`, `encoding.py`, `schemas.py`, optional `pettingzoo` | `benchmark.py`, `__init__.py`, tests |
| `training/rollout/benchmark.py` | `benchmark_rollout` measuring steps/s, ticks/s, traced RAM, RSS/GPU memory, and buffer size budgets | Step 19 hardware check | `encoding.py`, `env.py`, `schemas.py`, optional `torch.cuda` | `__main__.py`, `__init__.py`, tests |
| `training/rollout/__main__.py` | `python -m training.rollout` multi-agent benchmark CLI | Step 19 CLI | `benchmark.py`, `schemas.py` | Developers, Milestone 6 sizing, & tests |
| `training/configs/mappo_default.yaml` | Default Step 20 CTDE MAPPO YAML hyperparameters & env config | Step 20 YAML config | `training/mappo/schemas.py` | `load_mappo_config`, `training/mappo/__main__.py` |
| `training/mappo/__init__.py` | Public CTDE MAPPO training, checkpoints, actor policy, & benchmark exports | Step 20 MAPPO API | `buffer.py`, `networks.py`, `policy.py`, `schemas.py`, `storage.py`, `trainer.py` | Evaluation, CLI, & tests |
| `training/mappo/schemas.py` | `ActorConditioningMode`, `MAPPOConfig` (`load_mappo_config`), `MAPPOUpdateMetrics`, `MAPPOBenchmarkReport`, `MAPPOArtifactMetadata` | Step 20 schemas | `simulation/coordinates.py`, `training/rollout/schemas.py`, `pyyaml` | `networks.py`, `storage.py`, `trainer.py`, `__main__.py`, tests |
| `training/mappo/networks.py` | `apply_conditioning_mode`, decentralized `MAPPOActorNet` (masked Categorical), and CTDE `MAPPOCriticNet` (`CRITIC_INPUT_DIM=232`) | Step 20 actor-critic | `agents/policies/rl_policy.py`, `training/imitation/features.py`, `training/rollout/encoding.py`, `schemas.py`, `torch` | `storage.py`, `trainer.py`, `policy.py`, `training/evaluation/*`, tests |
| `training/mappo/buffer.py` | `MAPPOBuffer` fixed-horizon storage & terminal-safe GAE(`lambda`) advantage computation | Step 20 rollout buffer | `numpy`, `torch` | `trainer.py`, `__init__.py`, tests |
| `training/mappo/storage.py` | `TrainedMAPPOBundle`, `save_mappo_checkpoint`, `load_mappo_checkpoint`, & decentralized `load_mappo_actor` (plus `model_card.md`) | Step 20 checkpoints | `networks.py`, `schemas.py`, `torch` | `trainer.py`, `training/evaluation/__main__.py`, tests |
| `training/mappo/trainer.py` | `train_mappo` (deterministic CTDE PPO-clip loop, budget guards, checkpoints) & `benchmark_mappo_rollout_and_update` | Step 20 trainer | `agents/*`, `player_model/*`, `training/imitation/*`, `training/rollout/*`, `buffer.py`, `networks.py`, `schemas.py`, `storage.py`, `torch` | `__main__.py`, `__init__.py`, tests |
| `training/mappo/policy.py` | `make_mappo_selector` & `create_mappo_agents` decentralized actor execution factory | Step 20 execution policy | `agents/*`, `player_model/*`, `simulation/*`, `tactics/instructions.py`, `networks.py`, `training/rollout/encoding.py` | `training/evaluation/runner.py`, tests |
| `training/mappo/__main__.py` | `python -m training.mappo` training & `--benchmark-only` CLI | Step 20 CLI | `player_model/profiles/storage.py`, `training/imitation/storage.py`, `schemas.py`, `trainer.py` | Developers, Milestone 6 runs, & tests |
| `experiments/configs/research_suite.yaml` | Frozen pre-test Step 21 E1–E8 YAML config (`seeds`, ticks, budgets, thresholds) | Step 21 YAML config | `training/experiments/schemas.py` | `load_experiment_suite_config`, `training/experiments/__main__.py` |
| `docs/experiment_protocol.md` | §24.4 experiment protocol covering multi-seed CIs, leakage-free splits, and E1–E8 design | Step 21 protocol doc | `guide.md.md` | Contributors, reviewers |
| `training/experiments/__init__.py` | Public Step 21 E1–E8 experiment runner, tracker, & report exports | Step 21 experiments API | `report.py`, `runner.py`, `schemas.py`, `tracker.py` | CLI & tests |
| `training/experiments/schemas.py` | `ExperimentId`, `ExperimentSuiteConfig` (`load_experiment_suite_config`), `SingleExperimentOutcome`, `ResearchSuiteReport` | Step 21 schemas | `simulation/coordinates.py`, `training/evaluation/schemas.py`, `pyyaml` | `report.py`, `runner.py`, `__main__.py`, tests |
| `training/experiments/tracker.py` | `log_experiment_run` JSON run recorder persisting params/metrics per experiment run | Step 21 tracking | Standard library JSON/pathlib | `runner.py`, `__init__.py` |
| `training/experiments/report.py` | `format_research_report_markdown` & `save_research_report_markdown` | Step 21 reports | `schemas.py` | `__main__.py`, `__init__.py`, tests |
| `training/experiments/runner.py` | `run_experiment_suite` executing controlled E1–E8 comparisons across shared/disjoint splits | Step 21 runner | `player_model/*`, `training/{evaluation,imitation,mappo,rewards,rollout}/*`, `schemas.py`, `tracker.py` | `__main__.py`, `__init__.py`, tests |
| `training/experiments/__main__.py` | `python -m training.experiments` CLI executing E1–E8 and saving JSON + Markdown findings | Step 21 CLI | `report.py`, `runner.py`, `schemas.py` | Researchers & automated suites |
| `tests/unit/test_season_profiles.py` | Shrinkage confidence, positional cohort isolation, omitted dependent ratings, train/test split leakage, & CLI tests | Step 14 verification | `player_model/*`, `simulation/player_state.py` | Pytest |
| `tests/unit/test_utility_ai.py` | Conditioning attribution, behavioral differentiation in identical states, GK/CB/ST role priors, tackles/press/intercept/tactics, profile-aware presser/anchors, & determinism/real-profile engine tests | Step 15 verification | `agents/*`, `player_model/*`, `simulation/*`, `tactics/*` | Pytest |
| `tests/unit/test_behavioural_event_data.py` | Contextual example extraction, zone/pass/score tracking, zero-support nulls, match/temporal/player splits, stats-only vs behaviour ablation, Parquet/CLI, & real Bundesliga event tests | Step 16 verification | `agents/*`, `player_model/*`, `simulation/*`, `tactics/*`, `pyarrow` | Pytest |
| `tests/unit/test_imitation_learning.py` | Zero-skew event/half feature parity, deterministic PyTorch training & distribution alignment, checkpoints/model cards, standalone vs prior-blend `ImitationPolicy` & live engine determinism, & Bundesliga CLI calibration | Step 17 verification | `agents/*`, `player_model/*`, `simulation/*`, `tactics/*`, `training/*`, `torch` | Pytest |
| `tests/unit/test_behavioural_fidelity_evaluation.py` | JSD/KL/EMD/Pearson/CI math & config guards, 22-slot lineup binding, multi-seed validity + replay + threshold checks, & Bundesliga comparative CLI integration | Step 18 verification | `player_model/*`, `simulation/*`, `tactics/*`, `training/evaluation/*`, `training/imitation/*` | Pytest |
| `tests/unit/test_multi_agent_api.py` | `RLPolicy` 12-action masks/fallbacks, §12.5 event deduplication & decision-frequency invariance, CTDE `FootballMultiAgentEnv` determinism/half-time/truncation, and `benchmark_rollout` CLI tests | Step 19 verification | `agents/*`, `player_model/*`, `simulation/*`, `tactics/*`, `training/imitation/model.py`, `training/rewards/*`, `training/rollout/*` | Pytest |
| `tests/unit/test_mappo.py` | `ActorConditioningMode` masking & GAE boundaries, deterministic CTDE MAPPO training/checkpoints/budgets, decentralized actor execution, YAML config + benchmark CLI, and `PolicyVariant.MAPPO` E3 evaluation tests | Step 20 verification | `player_model/*`, `simulation/*`, `tactics/*`, `training/evaluation/*`, `training/mappo/*`, `training/rollout/*`, `torch` | Pytest |
| `tests/unit/test_research_experiments.py` | `research_suite.yaml` validation, controller toggle guard, full synthetic E1–E8 execution + Markdown report checks, and real Bundesliga CLI subset integration | Step 21 verification | `player_model/*`, `training/{evaluation,experiments,imitation}/*` | Pytest |
| `tests/unit/test_advanced_rules_and_substitutions.py` | `RulesConfig`/YAML validation, Law 11 offside geometry & active involvement/restart exclusions, Law 12/14 tackle fouls, yellow/second-yellow/red cards & penalties, and manual/automatic substitutions with lossless replay | Step 22 verification | `agents/*`, `simulation/{config,engine,replay,rules,world_state,player_state,events}/*`, `tactics/formations.py` | Pytest |
| `backend/__init__.py` | FastAPI backend root package marker | Step 23 API backend | None | Python imports |
| `backend/api/__init__.py` | API package marker | Step 23 API backend | None | Python imports |
| `backend/api/schemas/__init__.py` | API schemas package marker | Step 23 API backend | None | Python imports |
| `backend/api/schemas/api_models.py` | Typed catalog, preview/match/stats, WebSocket stream, & experiment schemas | Step 23 API contracts | `player_model/ingestion/schemas.py`, `simulation/*`, `tactics/*` | `backend/*`, `visualization/desktop/*`, tests |
| `backend/api/routes/__init__.py` | Routes package marker | Step 23 REST API | None | Python imports |
| `backend/api/routes/catalog.py` | `/competitions`, `/seasons`, `/teams`, `/teams/{id}/players`, `/players/{id}/*` routes | Step 23 REST API | `schemas/api_models.py`, `services/catalog_service.py`, `fastapi` | `backend/main.py`, tests |
| `backend/api/routes/matches.py` | `/matches/preview`, `/matches`, `/pause`, `/resume`, `/stop`, `/step`, `/speed`, `/tactics`, `/events`, `/statistics`, `/replay`, `/snapshot` routes | Step 23 REST API | `schemas/api_models.py`, `services/match_manager.py`, `simulation/*`, `fastapi` | `backend/main.py`, tests |
| `backend/api/routes/experiments.py` | `/experiments`, `/experiments/{id}`, `/experiments/{id}/results` routes | Step 23 REST API | `schemas/api_models.py`, `services/experiment_service.py`, `fastapi` | `backend/main.py`, tests |
| `backend/api/websocket/__init__.py` | WebSocket package marker | Step 23 WS streaming | None | Python imports |
| `backend/api/websocket/matches_ws.py` | `WS /ws/matches/{match_id}` monotonic sequence streaming & snapshot recovery | Step 23 WS streaming | `services/match_manager.py`, `fastapi` | `backend/main.py`, tests |
| `backend/services/__init__.py` | Backend services package marker | Step 23 services | None | Python imports |
| `backend/services/catalog_service.py` | Disk `PlayerProfileCohort` & baseline club index, filtering, and profile detail lookup | Step 23 club/player service | `api/schemas/api_models.py`, `player_model/profiles/*`, `simulation/*`, `tactics/formations.py` | `routes/catalog.py`, `match_manager.py`, `backend/main.py` |
| `backend/services/experiment_service.py` | Saved E1–E8 suite loader & optional runner bridge | Step 23 experiment service | `api/schemas/api_models.py`, lazy `training/experiments/*` | `routes/experiments.py`, `backend/main.py` |
| `backend/services/match_manager.py` | Thread-safe `MatchSession` & `MatchSessionManager` (preview validation, XI/bench setup, step/run loop, replay, monotonic stream history) | Step 23 match orchestrator | `api/schemas/api_models.py`, `catalog_service.py`, `player_model/profiles/schemas.py`, `simulation/*`, `tactics/*`, lazy `agents/*` | `routes/matches.py`, `websocket/matches_ws.py`, `backend/main.py` |
| `backend/main.py` | `create_app`, lazy PEP 562 default `app`, & `python -m backend.main` uvicorn CLI | Step 23 FastAPI app | `api/routes/*`, `api/websocket/matches_ws.py`, `services/*`, `fastapi` | `visualization/desktop/client.py`, CLI, tests |
| `visualization/desktop/__init__.py` | Lazy PySide6 desktop package exports | Step 23 desktop API | `client.py`, lazy `main_window.py`, `pitch_widget.py` | Desktop users, tests |
| `visualization/desktop/__main__.py` | `python -m visualization.desktop` CLI launcher | Step 23 desktop CLI | `main_window.py` | Desktop users |
| `visualization/desktop/client.py` | `BackendBridge` (in-process `TestClient` or HTTP), `SavedLineupPreset`, & `SequenceStreamTracker` | Step 23 desktop API client | `backend/main.py`, `backend/api/schemas/api_models.py`, `simulation/*`, `tactics/*`, `httpx`, `fastapi` | `main_window.py`, `screens/*`, tests |
| `visualization/desktop/pitch_widget.py` | Stateless `QPainter` `PitchCanvasWidget` rendering pitch, goals, 22 players, ball, cards, & click-select | Step 23 2D Qt widget | `backend/api/schemas/api_models.py`, `simulation/*`, `visualization/pygame_viewer/projection.py`, `PySide6` | `screens/{tactical_setup,match_viewer,match_report}_screen.py` |
| `visualization/desktop/screens/__init__.py` | Desktop screen exports (`HomeScreen`..`MatchReportScreen`, `TeamSelectionConfig`) | Step 23 desktop screens | `screens/*.py` | `main_window.py`, tests |
| `visualization/desktop/screens/home_screen.py` | Screen 1 landing dashboard, recent simulations, & saved lineup presets | Step 23 Screen 1 | `backend/api/schemas/api_models.py`, `client.py`, `PySide6` | `main_window.py`, tests |
| `visualization/desktop/screens/team_selection_screen.py` | Screen 2 competition, season, club selector, policy choice, & seed/clock config | Step 23 Screen 2 | `backend/api/schemas/api_models.py`, `client.py`, `PySide6` | `main_window.py`, tests |
| `visualization/desktop/screens/lineup_builder_screen.py` | Screen 3 player search/filter, Starting XI assignment, duplicate/GK validation, presets & profile preview | Step 23 Screen 3 | `backend/api/schemas/api_models.py`, `tactics/*`, `client.py`, `team_selection_screen.py`, `PySide6` | `main_window.py`, tests |
| `visualization/desktop/screens/tactical_setup_screen.py` | Screen 4 Home/Away tactical panels, sliders, live formation preview, & Kick Off launch | Step 23 Screen 4 | `backend/api/schemas/api_models.py`, `tactics/*`, `client.py`, `pitch_widget.py`, `team_selection_screen.py`, `PySide6` | `main_window.py`, tests |
| `visualization/desktop/screens/match_viewer_screen.py` | Screen 5 scoreboard, controls, `0.25x`–`4.0x` speed, events, stats, live tactics, & player detail | Step 23 Screen 5 | `backend/api/schemas/api_models.py`, `simulation/events/schemas.py`, `tactics/instructions.py`, `client.py`, `pitch_widget.py`, `visualization/*`, `PySide6` | `main_window.py`, tests |
| `visualization/desktop/screens/match_report_screen.py` | Screen 6 final team/player report, key events, & interactive match replay player | Step 23 Screen 6 | `backend/api/schemas/api_models.py`, `simulation/events/schemas.py`, `client.py`, `pitch_widget.py`, `visualization/*`, `PySide6` | `main_window.py`, tests |
| `visualization/desktop/main_window.py` | `FootballDesktopWindow` navigation shell across Screens 1–6 & `run_desktop_app` CLI | Step 23 desktop window | `backend/api/schemas/api_models.py`, `client.py`, `screens/*`, `PySide6` | `__main__.py`, tests |
| `tests/unit/test_backend_api.py` | REST catalog, preview validation, match lifecycle/stats/replay, experiment routes, & WebSocket monotonic stream tests | Step 23 backend verification | `backend/*`, `simulation/replay/*`, `visualization/desktop/client.py` | Pytest |
| `tests/unit/test_pyside6_desktop_ui.py` | Offscreen Qt tests across Screens 1–6, lineup errors, pitch grabbing, replay scrubbing, gap recovery, & CLI smoke | Step 23 UI verification | `backend/api/schemas/api_models.py`, `tactics/*`, `visualization/desktop/*`, `PySide6` | Pytest |
| `analytics/__init__.py` | Public match analytics exports | Step 24 analytics API | `reports/match_analytics.py` | Backend, desktop UI, tests |
| `analytics/xg/schemas.py` | `ShotFeatures`, `ShotXGResult`, `XGModelMetadata` contracts | Step 24 xG schemas | `simulation/coordinates.py` | `xg/model.py`, `reports/match_analytics.py`, tests |
| `analytics/xg/model.py` | `LogisticXGModel` (L2 BFGS calibration on StatsBomb shots + prior fallback), `compute_shot_angle_rad`, `extract_shot_features` | Step 24 calibrated xG | `xg/schemas.py`, `simulation/*`, lazy `player_model/ingestion/storage.py`, `numpy`, `scipy` | `reports/match_analytics.py`, `match_manager.py`, tests |
| `analytics/heatmaps/generator.py` | Normalized `HeatmapGrid`, `compute_player_heatmap`, `compute_team_heatmap` | Step 24 heatmaps | `simulation/*` | `reports/match_analytics.py`, `analytics_canvas.py`, tests |
| `analytics/passing_networks/network.py` | `PassNetworkNode`, `PassNetworkEdge`, `TeamPassingNetwork`, `build_passing_network` | Step 24 pass networks | `simulation/{coordinates,events/schemas}.py` | `reports/match_analytics.py`, `analytics_canvas.py`, tests |
| `analytics/player_ratings/ratings.py` | Explainable role-aware `PlayerRatingBreakdown` & `compute_player_ratings` | Step 24 player ratings | `simulation/*` | `reports/match_analytics.py`, tests |
| `analytics/reports/match_analytics.py` | `ShotMapPoint`, `TeamAnalyticsSummary`, `MatchAnalyticsReport`, `build_match_analytics_report` | Step 24 report aggregator | `analytics/{xg,heatmaps,passing_networks,player_ratings}/*`, `simulation/*` | `backend/services/match_manager.py`, `routes/analytics.py`, desktop UI, tests |
| `backend/api/routes/analytics.py` | `GET /matches/{match_id}/analytics` REST endpoint | Step 24 analytics API | `analytics/reports/match_analytics.py`, `services/match_manager.py`, `fastapi` | `backend/main.py`, tests |
| `visualization/desktop/analytics_canvas.py` | `AnalyticsCanvasWidget` (heatmap/network/shot map) & `MetricBarChartWidget` | Step 24 Qt visuals | `analytics/*`, `simulation/*`, `visualization/pygame_viewer/projection.py`, `PySide6` | `match_report_screen.py`, `research_dashboard_screen.py`, tests |
| `visualization/desktop/screens/research_dashboard_screen.py` | Screen 7 `ResearchDashboardScreen` (E1–E8 comparison table, JSD chart, provenance & claim level) | Step 24 Screen 7 | `analytics_canvas.py`, `client.py`, `PySide6` | `main_window.py`, tests |
| `scripts/verify_reproducibility.py` | CLI verifier checking YAML parity, §24.4 docs, replay hash determinism, model cards, and JSON manifest output | Step 25 verification CLI | `simulation/*`, `training/experiments/schemas.py` | Developers, CI, `tests/unit/test_packaging_and_reproducibility.py` |
| `docs/{player_profile_schema,action_space,reward_function,simulation_rules,api_reference,reproducibility}.md` | Complete §24.4 documentation suite covering schemas, actions, rewards, rules, API, and reproduction steps | Step 25 docs | `guide.md.md`, codebase | Contributors & researchers |
| `tests/unit/test_analytics_and_dashboard.py` | xG calibration/sensitivity, heatmaps, pass networks, ratings, full report, analytics/experiments REST & Screen 6/7 Qt tests | Step 24 verification | `analytics/*`, `backend/*`, `visualization/desktop/*`, `PySide6` | Pytest |
| `tests/unit/test_packaging_and_reproducibility.py` | `pyproject.toml` package/scripts checks, §24.4 doc presence, and `run_reproducibility_check` tests | Step 25 verification | `scripts/verify_reproducibility.py`, `pyproject.toml` | Pytest |
| `player_model/ingestion/provider_coverage.py` | Step 26 provider coverage probe (`probe_api_football`, `probe_sportmonks`), 5-league budget estimator, readiness gate, CSV/JSON gap validator, `.env` loader & CLI | v2.0 Step 26 provider audit | `pydantic`, `httpx` | `ingestion/__init__.py`, `tests/unit/test_provider_coverage.py`, developers |
| `tests/unit/test_provider_coverage.py` | Tests 5-league request math, readiness gate, blocked/mocked HTTP probes, CSV/JSON gap validation, `.env` loader & CLI | v2.0 Step 26 verification | `player_model/ingestion/provider_coverage.py`, `httpx` | Pytest |
| `player_model/ingestion/registry.py` | Stable internal IDs, `ProviderIdMapping`, `ClubMembershipRecord`, `PlayerIdentityRegistry`, `register_from_bundle`, `.json`/`.json.gz` persistence | v2.0 Step 27 identity registry | `player_model/ingestion/schemas.py`, `pydantic` | `ingestion/__init__.py`, `backend/services/catalog_service.py`, tests |
| `scripts/benchmark_catalog.py` | 5-league (4,800-profile) `CatalogService` reload, `p50`/`p95`/`p99` lookup latency, and 16-thread concurrency benchmark (Backlog item 7) | v2.0 Step 27 benchmark | `backend/services/catalog_service.py`, `player_model/*` | Developers |
| `tests/unit/test_season_aware_catalog.py` | Tests internal IDs, cross-provider aliases, dated transfer memberships, StatsBomb bundle preservation, 2-season/transfer REST resolution, and concurrent reads | v2.0 Step 27 verification | `player_model/ingestion/registry.py`, `backend/*`, `FastAPI` | Pytest |
| `player_model/ingestion/registrations.py` | `ClubRegistrationRecord`, `PlayerRegistrationRecord`, `TransferRecord`, `PlayerAvailabilityRecord`, `SquadEligibilityReport`, `SquadRegistrationStore` (atomic save/load) | v2.0 Step 28 squad registrations | `player_model/ingestion/registry.py`, `pydantic` | `ingestion/__init__.py`, `catalog_service.py`, `match_manager.py`, tests |
| `tests/unit/test_squad_registrations.py` | Tests promoted/relegated clubs, loans, transfers before/after date, injuries/suspensions, duplicate/limit rejections, persistence, and REST preview/eligibility endpoints | v2.0 Step 28 verification | `player_model/ingestion/registrations.py`, `backend/*`, `FastAPI` | Pytest |
| `player_model/profiles/evidence.py` | `blend_evidence_rating`, `build_profile_with_evidence` attaching source/confidence/weights/estimate flags for 6 rating categories | v2.0 Step 29 evidence blending | `player_model/profiles/schemas.py`, `normalization/percentiles.py` | `generator.py`, `profiles/__init__.py`, `catalog_service.py`, tests |
| `scripts/fit_xg_model.py` | Offline CLI fitting `LogisticXGModel` from StatsBomb bundle and writing versioned JSON artifact + Markdown model card | Backlog item 5 offline xG | `analytics/xg/model.py` | Developers, CI |
| `models/xg/{logistic_xg_v1.json,model_card.md}` | Versioned offline logistic xG artifact (SHA-256 signed) & model card with training seasons, cutoff, features, and reliability bins | Backlog item 5 offline xG | `scripts/fit_xg_model.py` | `analytics/xg/model.py`, `match_manager.py`, tests |
| `tests/unit/test_step29_profiles_and_xg.py` | Verifies regular starter/new signing/debutant/GK evidence blending, API estimate flags, model card, and fresh-subprocess xG reproducibility | v2.0 Step 29 & Backlog item 5 verification | `player_model/profiles/*`, `analytics/xg/*`, `backend/*` | Pytest |
| `player_model/ingestion/sync.py` | Dated snapshot caching, `deduplicate_bundle`, `compute_bundle_diff`, incremental profile regeneration, `.prev.json.gz` recovery copies, failure safety, and offline mode | v2.0 Step 30 snapshot sync | `ingestion/{schemas,storage}.py`, `profiles/*`, `validation/coverage.py` | `ingestion/__init__.py`, `catalog_service.py`, `routes/catalog.py`, tests |
| `tests/unit/test_snapshot_sync.py` | Verifies idempotent repeated imports, partial fixture/squad diff, failure preservation, offline fallback, REST sync status, and old replay immutability | v2.0 Step 30 verification | `player_model/ingestion/sync.py`, `backend/*`, `simulation/replay/*` | Pytest |
| `tests/unit/test_phase2_manual_xi.py` | Verifies Steps 31–35 + Backlog items 2 & 4: accent-insensitive global search, distinct namesakes, lazy profile cache, mixed-club validation, manual sub replay parity, bench profiles, custom side names, and Step 35 baseline replay | v2.0 Phase 2 verification | `backend/*`, `player_model/*`, `simulation/*` | Pytest |
| `scripts/diagnose_ball_movement.py` | Step 36 diagnostic harness logging 6 canonical ball scenarios + baseline replay jump & interpolation checks | v2.0 Step 36 diagnostics | `simulation/*`, `visualization/replay/playback.py` | Developers, tests |
| `simulation/rules/free_kicks.py` | Law 13 `enforce_free_kick_setback` (9.15 m + goal-line exception) and `compute_free_kick_wall_positions` | v2.0 Step 41 & Backlog item 4 | `simulation/{coordinates,pitch,player_state,world_state}.py` | `simulation/rules/__init__.py`, tests |
| `scripts/validate_phase3_gameplay.py` | Step 42 multi-seed gameplay validation + Backlog item 1 peak memory check | v2.0 Step 42 validation | `analytics/reports/match_analytics.py`, `simulation/*` | Developers |
| `tests/unit/test_phase3_ball_and_gameplay.py` | Verifies Steps 36–42 + Backlog items 1, 3, 4 | v2.0 Phase 3 verification | `simulation/*`, `analytics/*`, `backend/*`, `visualization/desktop/*` | Pytest |
| `scripts/evaluate_phase4_ai.py` | Audits saved `logistic_xg_v1`, E1–E8 Level 4/5 gaps, and native RL adapter without optional extras | v2.0 Step 43 & Backlog items 5, 6, 8 | `analytics/xg/model.py`, `training/rollout/*` | Developers, tests |
| `scripts/benchmark_phase4_performance.py` | Single/parallel throughput, worker determinism, peak memory, and fresh Windows startup benchmark | v2.0 Step 44 & Backlog item 10 | `simulation/*`, `visualization/desktop/main_window.py` | Developers |
| `docs/release_validation.md` | Release report recording versions, upstream warnings, AI/xG/RL results, benchmarks, and limitations | v2.0 Step 46 & Backlog item 9 | Phase 4 outputs | Contributors & users |
| `tests/unit/test_phase4_release.py` | Verifies Step 43 audit, Screen 5 Bench panel single manual substitution + replay parity, and Step 35 replay compatibility | v2.0 Phase 4 verification | `scripts/evaluate_phase4_ai.py`, `visualization/desktop/*`, `simulation/replay/*` | Pytest |
| `tests/unit/test_step47_live_physics_v2.py` | Verifies versioned `1.0.0`/`2.0.0` configs, live controlled dribble, led/arrival-speed pass, shot substepping, first-touch error, free-kick setback, and old/new replay parity | Step 47 verification | `simulation/*`, `backend/*`, `FastAPI` | Pytest |
| `tests/unit/test_step48_49_playback_and_sub_replay.py` | Verifies monotonic playback interpolation at all 5 speeds, multi-step catch-up, pause/manual-step/speed-change/period-transition guards, authoritative invariance, Screen 6 seek/restart, tick 3 substitution replay repro, repeated finalization idempotency, tick 0/21 & multi-sub parity | Steps 48 & 49 verification | `visualization/desktop/*`, `visualization/replay/playback.py`, `backend/services/match_manager.py`, `simulation/replay/*` | Pytest |
| `tests/unit/test_step50_bench_selections.py` | Verifies Screen 5 bench selections persist by player ID across live updates and reordering, refresh after substitutions, and apply the intended swap with replay parity | Step 50 verification | `visualization/desktop/*`, `simulation/replay/player.py` | Pytest |
| `tests/unit/test_step51_timing_and_streaming.py` | Verifies bounded queue overflow snapshot recovery, two simultaneous WS viewers, speed/pause/resume/stop coordination, `after_seq` reconnection, no duplicate client advancement, and replay determinism | Step 51 verification | `backend/*`, `visualization/desktop/client.py`, `simulation/replay/player.py` | Pytest |
| `player_model/ingestion/library_adapters.py` | Optional library probes/adapters (`soccerdata`, `statsbombpy`, `kloppy`), §52.2 feature coverage matrix, event-derived feature extraction, and bundle coverage reporting | Step 52 library data | `player_model/ingestion/schemas.py`, `player_model/profiles/schemas.py`, `pydantic` | `ingestion/__init__.py`, tests |
| `docs/library_data_coverage.md` | Verified library availability, `statsbomb_9_281` field coverage, feature matrix, and explicit gaps | Step 52 documentation | `library_adapters.py` | Contributors |
| `tests/unit/test_step52_library_pipeline.py` | Verifies library probing, missing-package errors, direction/pressure/per-90 event features, real `statsbomb_9_281` coverage, and 3-club mixed XI replay workflow | Step 52 verification | `player_model/*`, `backend/*`, `simulation/replay/player.py` | Pytest |
| `tests/unit/test_step53_recovery_and_analytics.py` | Verifies rollback at all 5 snapshot write boundaries, hard-crash journal recovery, non-blocking `get_analytics()`, and >512-tick early/late analytics coverage | Step 53 verification | `player_model/ingestion/sync.py`, `backend/services/match_manager.py`, `analytics/*` | Pytest |
| `scripts/run_step54_baseline.py` | Runs Step 54 integrated baseline (v2 throughput on executed ticks, replay parity, frame times, startup timings, xG/E1-E8 summary) | Step 54 baseline | `scripts/benchmark_phase4_performance.py`, `scripts/evaluate_phase4_ai.py`, `visualization/desktop/*` | Developers |
| `docs/step54_integrated_baseline.md` | Records verified Step 54 integrated baseline metrics, versions, and open research gaps | Step 54 documentation | `scripts/run_step54_baseline.py` | Contributors |
| `docs/step55_performance_report.md` | Records `cProfile` bottleneck findings, before/after Step 55 speedup metrics, and remaining gap to 200 t/s | Step 55 documentation | `agents/observations.py`, `scripts/benchmark_phase4_performance.py` | Contributors |
| `docs/step56_regression_report.md` | Records full 178-test pytest run, explicit skips replacing silent returns, and upstream Starlette/anyio warnings | Step 56 documentation | `tests/unit/*` | Contributors |
| `scripts/run_step57_full_matches.py` | Runs 4 complete 90-minute-clock v2 matches (both formations, real mixed XIs, manual subs) with full replay & invariant checks | Step 57 validation | `backend/*`, `simulation/*` | Developers |
| `docs/step57_full_matches_report.md` | Documents all 4 full-match results and the `player_skills` replay bug discovered and fixed | Step 57 documentation | `scripts/run_step57_full_matches.py` | Contributors |
| `scripts/run_step58_realism_validation.py` | Evaluates controlled v2 physics, team shape metrics, and `statsbomb_9_281` reference distributions | Step 58 validation | `simulation/*`, `player_model/ingestion/storage.py` | Developers |
| `docs/step58_realism_report.md` | Records Step 58 reference vs simulation metrics and open tuning discrepancies | Step 58 documentation | `scripts/run_step58_realism_validation.py` | Contributors |
| `scripts/run_step59_player_behaviour_eval.py` | Runs role-matched utility and v2 execution comparisons across ablated and real StatsBomb player profiles | Step 59 evaluation | `agents/policies/utility.py`, `player_model/*`, `simulation/*` | Developers |
| `docs/step59_player_behaviour_report.md` | Records Step 59 passing/dribbling/first-touch sensitivity, confidence uncertainty, and `"shooting"` vs `"finishing"` gap | Step 59 documentation | `scripts/run_step59_player_behaviour_eval.py` | Contributors |
| `scripts/run_step60_il_and_mappo.py` | Trains player-conditioned IL + controlled MAPPO (`scratch` vs `IL prior`) and compares against rule-based & utility baselines | Step 60 ML training | `training/{imitation,mappo}/*`, `agents/*`, `simulation/*` | Developers |
| `docs/step60_il_mappo_report.md` | Records IL/MAPPO metrics, curves, checkpoints, provenance, and honest `behaviour_kl_coef=0.0` / env-version findings | Step 60 documentation | `scripts/run_step60_il_and_mappo.py` | Contributors |
| `scripts/run_step61_heldout_validation.py` | Runs leakage-free match holdout validation for xG calibration, role-group IL metrics, and Level 1–5 assessment | Step 61 validation | `analytics/xg/model.py`, `player_model/*`, `training/imitation/*` | Developers |
| `docs/step61_heldout_validation_report.md` | Documents out-of-sample xG under-prediction, `FWD` worst NLL group, unverified cross-competition holdouts, and Level 3/5 limit | Step 61 documentation | `scripts/run_step61_heldout_validation.py` | Contributors |
| `tests/unit/test_step62_full_desktop_and_replay_regression.py` | Verifies full PySide6 real-data workflow, slow/fast playback, preserved bench selection, saved v2 replay roundtrip, source outage fallback, and v1 replay compatibility | Step 62 release regression | `visualization/desktop/*`, `player_model/ingestion/sync.py`, `simulation/replay/*` | Pytest |
| `README.md` | Project overview, verified status through Step 63, links to reports & model cards, and CLI commands | Step 63 release documentation | `docs/*`, `models/*` | Users & contributors |
| `scripts/validate_step64_libraries.py` | Exercises `statsbombpy`, `kloppy` Metrica tracking, ESPN `2026-27`, Understat, FBref, and SoFIFA access | Step 64 validation | `player_model/ingestion/library_adapters.py`, `statsbombpy`, `kloppy` | Developers |
| `tests/unit/test_step64_libraries_and_cache.py` | Verifies `statsbombpy`/`kloppy` installation and cached offline operation after source outage | Step 64 verification | `player_model/ingestion/{library_adapters,sync}.py` | Pytest |
| `player_model/ingestion/espn_top5.py` | Collects `2026/27` top-5 European league players via public ESPN JSON with explicit missingness & StatsBomb identity links | Step 65 multi-league data | `player_model/*`, `simulation/player_state.py`, `requests` | `scripts/collect_step65_top5_players.py` |
| `scripts/collect_step65_top5_players.py` | Runs top-5 collection (`322` players, `10` clubs) and verifies two offline mixed-club multi-league XIs with replay parity | Step 65 runner | `espn_top5.py`, `backend/*`, `simulation/replay/player.py` | Developers |
| `docs/step66_attribute_audit.md` | Canonical attribute mapping table, `shooting`/`finishing` & `defensive` fixes, and measured sensitivity summary | Step 66 documentation | `player_model/*`, `agents/policies/utility.py` | Contributors |
| `tests/unit/test_step66_attribute_mappings.py` | Regression tests for `shooting`→`finishing` alias, `profile.defensive`, GK evidence, defaults separation, and all-category utility/physics sensitivity | Step 66 verification | `player_model/*`, `agents/policies/utility.py`, `simulation/*` | Pytest |
| `scripts/run_step67_gameplay_calibration.py` | Multi-seed, multi-formation `v2.0` vs `v2.1` gameplay comparison against StatsBomb rates + `SHORT`/`DIRECT` tactical check & replay verification | Step 67 evaluation | `simulation/*`, `player_model/ingestion/storage.py`, `tactics/*` | Developers |
| `docs/step67_gameplay_report.md` | Records Step 67 root causes (`INTERCEPT` recovery bug, `IN_FLIGHT` settling, kickoff turn, progressive carries) and multi-seed results | Step 67 documentation | `scripts/run_step67_gameplay_calibration.py` | Contributors |
| `scripts/run_step68_ball_calibration.py` | Compares `1.0.0`, `2.0.0`, and `2.1.0` kick trajectories, bounce energy retention, dribble/first-touch, deflection, and replay checks | Step 68 calibration | `simulation/*`, `tactics/*` | Developers |
| `docs/step68_ball_calibration_report.md` | Documents before/after `v2.0.0` vs `v2.1.0` ball physics parameters, measurements, and replay regressions | Step 68 documentation | `scripts/run_step68_ball_calibration.py` | Contributors |
| `scripts/run_step69_gk_defense_eval.py` | Controlled GK (open play, 1v1, cross, distribution, shots), defensive block/recovery scenarios, and multi-seed tactical match evaluation | Step 69 evaluation | `agents/*`, `tactics/*`, `simulation/*`, `player_model/*` | Developers |
| `docs/step69_gk_defense_report.md` | Documents Step 69 GK/defense results, fixed deep-block floor bug, and `kloppy` Metrica tracking limits | Step 69 documentation | `scripts/run_step69_gk_defense_eval.py` | Contributors |
| `tests/unit/test_step67_68_69.py` | Verifies `2.1.0` config immutability, calibrated drag/bounce/settling, continuous intercept, kickoff vision turn, carry logic, auto-cancel cache, GK sweeping/1v1/distribution, defensive lines, and replay parity | Steps 67–69 verification | `simulation/*`, `agents/*`, `tactics/*`, `player_model/*` | Pytest |
| `docs/step70_performance_report.md` | Records Step 70 `cProfile` analysis, `TickSightingCache` / dot-product optimizations, `420.9–465.9 t/s` throughput, and interpolation frame time | Step 70 documentation | `agents/observations.py`, `simulation/engine.py` | Contributors |
| `scripts/run_step71_uncompressed_matches.py` | Runs 3 parallel uncompressed 90-min @ 20 Hz (`~108k+` ticks) `v2.1.0` matches incl. real `2026/27` mixed XIs, 2 manual subs, HT/FT analytics, and replay verification | Step 71 validation | `backend/*`, `analytics/*`, `simulation/*` | Developers |
| `docs/step71_uncompressed_matches_report.md` | Records uncompressed 90-min match durations, memory, events, clock alignment, fatigue, invalid states, and replay verification | Step 71 documentation | `scripts/run_step71_uncompressed_matches.py` | Contributors |
| `scripts/run_step72_retrain_v2_1.py` | Trains `step72_il_v2_1` and 3-way MAPPO (`scratch`, `KL=0.0`, `KL=0.15`) on `v2.1.0`, evaluates 5 policies across 3 seeds | Step 72 ML retraining | `training/{imitation,mappo,rollout}/*`, `agents/*` | Developers |
| `docs/step72_retrain_v2_1_report.md` | Records IL/MAPPO curves, KL ablation proof, multi-seed eval table, and early-budget avoidance collapse finding | Step 72 documentation | `scripts/run_step72_retrain_v2_1.py` | Contributors |
| `scripts/run_step73_unseen_validation.py` | Fetches/evaluates 6 unseen StatsBomb matches (Bundesliga 23/24, Premier League 15/16, La Liga 20/21) for xG and IL generalization | Step 73 validation | `player_model/*`, `analytics/xg/*`, `training/imitation/*` | Developers |
| `docs/step73_unseen_validation_report.md` | Records cross-league/season xG & IL accuracy by role group and reassesses Level 3/5 claim limit | Step 73 documentation | `scripts/run_step73_unseen_validation.py` | Contributors |
| `docs/beta_release_notes.md` | Beta candidate installation, validation summary, known bugs, performance, data licenses, measured-vs-estimated note, and GitHub publish instructions | Step 74 release | `docs/*`, `pyproject.toml`, `scripts/verify_reproducibility.py` | Users & contributors |
| `error_to_fix.md` | Backlog of optional architecture improvements, deferred infra/research items, upstream warnings, and v2.0 Steps 26–46 plan | Governance / tracking | `guide.md.md`, codebase | Contributors |
| `ADDITIONS.md` | Log of files, helpers, configs not in `guide.md.md` | Governance | All project files | Contributors |
| `MEMORY_GRAPH.md` | Feature graph, file relation graph, and file table | Governance | All project files | Contributors |
