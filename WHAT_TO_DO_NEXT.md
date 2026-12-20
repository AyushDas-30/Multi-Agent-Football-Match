# What to do next

This plan follows the review after Phase 4. Steps 47–54 are proposed work. Keep the manual starting-XI workflow and use player statistics to inform agent behaviour. Do not require predefined teams or automatic league simulation.

## Step 47 — Integrate the improved ball and match physics

- Connect the controlled-touch, pass targeting, pass speed, first-touch error, ball substepping and free-kick setback functions to the live engine where appropriate.
- Introduce a versioned physics configuration so existing replays retain their original behaviour. Record the version with new matches.
- Verify each change in controlled dribble, pass, shot, collision and free-kick scenarios, then verify old and new replays.

## Step 48 — Fix visual playback

- Render interpolated positions consistently on every frame. Avoid showing a new state and then moving backwards toward the preceding state.
- Check player and ball motion at all playback speeds, including pause, seek, restarts and period transitions.
- Confirm playback changes do not alter authoritative simulation results.

## Step 49 — Repair substitution recording and replay

- Record manual substitutions at a consistent simulation boundary. Make replay finalization safe when called repeatedly, including immediately after a substitution.
- Reproduce the previously observed tick 3 replay mismatch. Verify replay immediately after a substitution, after further ticks, after a stop and after multiple substitutions.

## Step 50 — Preserve bench selections

- Preserve the selected outgoing and incoming players by ID when the match screen refreshes. Refresh options when squad membership changes.
- During live playback, select a substitute and player to replace, wait for updates, then confirm that the intended players remain selected and the correct substitution occurs.

## Step 51 — Stabilise match timing and streaming

- Establish one authoritative simulation clock for each live match and avoid duplicate advancement from clients. Coordinate playback controls and server streaming.
- Bound subscriber queues and provide snapshot recovery for slow or disconnected viewers.
- Verify two simultaneous viewers, pause and resume, reconnection, speed changes and snapshot sequence ordering.

## Step 52 - Player data collection and agent profile generation using Python libraries

Use the library-based approach for player discovery, statistical data collection, event analysis and tracking data. Keep global player search and manual starting XIs. Avoid maintaining predefined club squads or requiring a subscription to a commercial football API.

### 52.1 Data-source inventory

The following tables capture the requested sources and target measures. Treat availability as a coverage checklist to verify against the actual data returned for each season and competition. The API-only entries are retained for comparison and documentation, with no integration planned.

| Library or API | What you can get |
| --- | --- |
| [`soccerdata` — Understat](https://soccerdata.readthedocs.io/en/latest/datasources/Understat.html) | Player match and season minutes, goals, assists, shots, key passes, xG, non-penalty xG, xA, xGChain and xGBuildup. Individual shots include location, body part, situation and result. Useful for shot selection and chance creation. Tackles and complete passing data require another source. |
| [`soccerdata` — FBref, WhoScored, SoFIFA and others](https://soccerdata.readthedocs.io/en/stable/reference/) | **FBref:** standard, shooting, goalkeeper and playing-time tables, lineups and basic events. [Advanced provider data was removed](https://www.sports-reference.com/blog/2026/01/fbref-stathead-data-update/). **WhoScored:** match event streams, including SPADL output. **SoFIFA:** EA game ratings for pace, stamina, dribbling, passing, finishing, positioning, tackling and goalkeeping. These are game ratings, not measured performance. ESPN, Sofascore, Club Elo and MatchHistory provide lineups, fixtures, standings, results or team ratings, depending on the reader. |
| [`statsbombpy` / StatsBomb](https://github.com/hudl/statsbombpy) | Raw passes, shots with xG, carries, take-ons, pressures, interceptions, tackles, blocks, recoveries, goalkeeper actions, lineups and substitutions. [Open Data](https://github.com/hudl/open-data) covers selected competitions and includes 360 snapshots for selected matches. Broader feeds and precomputed player-stat endpoints require access. Use Open Data for this plan and retain the existing ingestion code. |
| [`socceraction`](https://socceraction.readthedocs.io/en/stable/) | Loads accessible StatsBomb, Wyscout and Opta event data and standardizes actions. Calculates xT, VAEP and Atomic-VAEP. It is an analysis layer that needs an underlying event dataset. |
| [Wyscout API](https://support.wyscout.com/players-wyid-advancedstats) — reference only | Detailed passing splits such as forward, backward, long, through and final-third passes, plus dribbles, interceptions, defensive and aerial duels and successful defensive actions. Useful for understanding provider-defined aggregates. |
| [Sportmonks API](https://docs.sportmonks.com/v3/definitions/types/statistics/player-statistics) / [API-Football](https://www.api-football.com/documentation_v3) — reference only | Broad player discovery and match or season aggregates such as minutes, shots, goals, assists, passes, key passes, dribble attempts and successes, tackles, interceptions, duels, fouls, cards and saves. Sportmonks documents separate aerial statistics. Forward-pass completion and clean ground-duel splits depend on coverage. [Sportmonks xG is a separate add-on](https://docs.sportmonks.com/v3/endpoints-and-entities/endpoints/expected-xg). |
| [`kloppy`](https://kloppy.pysport.org/user-guide/loading-data/) / [`DataBallPy`](https://databallpy.readthedocs.io/en/main/getting_started/loading_in_a_game_page.html) | Load player and ball coordinates from tracking sources such as Metrica, SkillCorner and Sportec/DFL, depending on the loader. Use for measured movement and off-ball metrics. Public samples have limited player and match coverage. |
| [football-data.org](https://www.football-data.org/documentation/quickstart) — reference only | Fixtures, results, standings, teams, scorers and person or match records. Useful for competition context, with limited detail for agent attributes. |

### 52.2 Player statistics and agent features

| Area | Useful features beyond basic totals |
| --- | --- |
| **Passing** | Attempts and completions per 90, completion percentage split by forward/backward/lateral, short/long and under pressure, progressive passes, switches, crosses, through balls, passes into the final third or box, shot assists, xA and xT. Define direction and progression explicitly. |
| **Dribbling and carrying** | Take-ons attempted and won per 90, win percentage, carries per 90, progressive carry distance, box entries by carry, dispossessions and miscontrols. Count carries and take-ons separately. |
| **Shooting and finishing** | Non-penalty shots and xG per 90, xG per shot, on-target percentage, conversion percentage, goals minus xG, shot distance and angle, headers versus footed shots, open play versus set pieces. Treat xG per shot as chance quality, with finishing estimated separately. |
| **Defending** | Tackles, interceptions, recoveries, blocks and clearances per 90, ground defensive duel attempts and win percentage, aerial attempts and win percentage, pressures, counterpressures and regains, fouls per challenge and defensive action locations. Compare by role and account for time the player's team spends without possession. |
| **Goalkeeping** | Save percentage, saves by shot location, claims, punches, sweeping actions and short/long distribution completion. Evaluate shot-stopping above expectation with post-shot xG where available. Ordinary xG cannot substitute for post-shot xG. |
| **Movement and off-ball play** | With tracking, measure speed percentiles, acceleration, distance covered, sprint distance, repeated sprints, recovery runs, off-ball runs, spacing and defensive line height. StatsBomb 360 snapshots show nearby players at events but lack continuous speed measurements. |
| **Decision-making and discipline** | Pass/dribble/shot choice by zone and pressure, preferred foot and pass direction, action value by type, turnovers under pressure, cards, fouls drawn and set-piece tendencies. Model decisions in context as well as overall averages. |

### 52.3 Implementation sequence

1. Prototype `soccerdata` readers for the 2026/27 season and historical seasons. Start with the top five European leagues and verify the actual player and field coverage. Check source access conditions, permitted collection, caching, attribution and training use.
2. Build a searchable local index of available player identities and source IDs, independent of club squad selection. Reuse the existing identity registry to distinguish players with the same name and join records across sources. Retain club, season and competition as metadata.
3. Normalise selected player statistics into the existing profile pipeline. Reuse the historical StatsBomb ingestion and evaluate `statsbombpy` where it simplifies open-data access. Use `socceraction` to derive event features and action values. Evaluate `kloppy` and `DataBallPy` for available tracking samples.
4. Maintain a feature coverage matrix showing each statistic, its source, field or derivation formula, units, denominator and season. Calculate per-90 rates only with valid playing minutes. Preserve missing values and distinguish unavailable measurements, estimates and game ratings. Do not assume every listed statistic is available for every player.
5. Convert statistics into role-aware agent attributes and decision tendencies. Use the existing evidence-weighted profile generation and track confidence, sample size and provenance. Calibrate against historical events and tracking where available, keeping direct measurements separate from inferred attributes.
6. Connect the local player index and permitted on-demand library retrieval to global search in the manual XI builder. Cache selected profiles and record their versions so subsequent data updates cannot change saved matches. Provide cached search and clear coverage messages when a source is unavailable.
7. Demonstrate a complete user-created XI workflow with players from multiple clubs and leagues, including a goalkeeper, a limited-minutes player and a player with missing attributes. Verify that profile differences affect the intended simulation actions, and that cached selections and replays remain reproducible.

### 52.4 Scope and completion

- Implement only approved library and accessible dataset integrations. Commercial API connectivity and predefined team databases are excluded.
- Prioritise measured statistics and event-derived features. Treat SoFIFA ratings as optional estimates, not ground truth.
- Document which metrics support current-season profiles, which require historical event or tracking data, and which remain unavailable. Complete this step when the player search and profile generation workflow works with the verified data sources, and report remaining coverage gaps explicitly.

## Step 53 — Improve data recovery and analytics

- Make dataset and profile snapshot activation consistent across files, with recovery after an interrupted update. Test failure at each write boundary and preserve the previous usable snapshot.
- Prevent full replay reconstruction from blocking an active match. Measure memory and runtime using complete matches. Verify that full-match analytics include early and late events.

## Step 54 - Establish the integrated baseline

- Fix throughput calculations to use ticks actually executed. Record the engine, player-data and model versions used in the benchmark.
- Run representative matches after integrating the preceding changes. Check simulation correctness, replay integrity and the manual XI workflow.
- Record gameplay anomalies, memory usage, frame times and throughput as the baseline for Step 55. Record existing AI evaluation evidence and unresolved research gaps for Phase 6.

## Step 55 - Profile and optimise simulation performance

- Profile observation generation, action selection, physics, state validation, model inference, replay recording and analytics. Identify the largest measured sources of runtime and memory use.
- Optimise the identified bottlenecks incrementally. Consider vectorised calculations, reduced duplicate validation, reusable spatial calculations and more efficient data structures where profiling supports them.
- Benchmark full matches, parallel independent matches, desktop frame times, fresh-process startup and peak memory. The previous short benchmark achieved approximately 29 ticks per second against the initial target of 200 ticks per second at 20 Hz.
- Compare before and after results using the same hardware, lineups, configurations and seeds. Preserve simulation and replay correctness across worker counts. Document any target that remains unmet.

## Step 56 - Strengthen automated regression tests

- Replace conditional passes and dependencies on incidental local data with controlled test fixtures or explicit skips that explain unavailable external data.
- Add regression coverage for the reproduced substitution replay mismatch, bench selection reset and backward visual interpolation. Verify the new physics functions are exercised by the live engine.
- Cover manual mixed-club XIs, player identity resolution, library ingestion and missing statistics, snapshot recovery, WebSocket ordering, slow clients, analytics, playback speeds and replay compatibility.
- Require explicit evidence of compatibility with existing replay fixtures. Check Starlette and anyio deprecation warnings, use compatible dependency or test-client updates where appropriate, and document unresolved warnings.
- Run the complete automated suite and record passed, failed and skipped checks. Investigate failures before proceeding to Phase 6.

## Phase 6 - Full-match realism and research validation (Steps 57-63)

These steps extend the stabilisation work in Steps 47-56.

### Step 57 - Run complete 90-minute matches

- Run full-length matches with manually assembled XIs, different formations, multiple seeds and optional substitutes.
- Cover both halves, added time where supported, half-time transitions, restarts and full time.
- Record actual ticks executed, wall-clock duration, peak memory, goals, shots, fouls, substitutions and invalid states.
- Verify deterministic replay with the versioned physics engine. Retain completed match reports and identify failures before continuing.

### Step 58 - Validate football and ball movement realism

- Measure pass distance, arrival speed, completion, shot trajectories, possession durations, dribbling touches, interceptions, rebounds and ball stopping distance.
- Compare distributions against suitable historical event data and available tracking samples from Step 52. Use controlled physical scenarios for quantities unavailable in event data.
- Check positional spacing, width, support runs, pressing, defending and goalkeeper behaviour with different formations.
- Record reference distributions, simulation results and discrepancies. Tune identified causes and rerun the same scenarios and seeds.

### Step 59 - Evaluate individual player behavioural differences

- Compare selected players in the same position and tactical context using the profiles generated in Step 52.
- Test whether measured differences in passing, take-ons, finishing, defending, goalkeeping and movement influence action selection and execution in the intended direction.
- Use controlled attribute changes and role-matched comparisons to distinguish player skill from team tactics, opponent strength and random variation.
- Report uncertainty for estimated or missing attributes. Verify that differences persist across multiple seeds without unrealistic extremes.

### Step 60 - Expand imitation learning and MAPPO training

- Use verified historical event datasets and derived behavioural features from Step 52. Preserve data provenance and enforce permitted training use.
- Train player-conditioned imitation policies, then evaluate their suitability as initial policies or priors for MAPPO.
- Compare the resulting agents against existing rule-based and utility AI baselines using equivalent environments, seeds and training budgets.
- Log checkpoints, configuration, reward components, behavioural metrics and training curves. Ensure improvements in match rewards do not come at the expense of realistic player behaviour.

### Step 61 - Validate against unseen matches and competitions

- Hold out matches, dates, players or competitions from training as applicable. Prevent leakage through player profiles, normalisation statistics and model calibration.
- Compare simulated player actions, team performance and match outcome distributions with available real reference data.
- Evaluate xG calibration and player behaviour by position, season and competition. Report sample sizes, uncertainty, poor-performing groups and coverage gaps.
- Establish the highest research validation level supported by the evidence. Retain evidence for unmet Level 4 and 5 criteria rather than claiming completion prematurely.

### Step 62 - Conduct full desktop and replay regression testing

- Verify the complete PySide6 workflow, including global player search, manual XIs, formation and tactics, live playback, substitutions, reports and saved replays.
- Check slow motion, fast playback, pausing, reconnecting, source outages and cached profiles.
- Use deterministic fixtures for automated tests and separately record real-data smoke checks where accessible.
- Confirm old replay compatibility and reproducibility of new full matches. Fix regressions before release.

### Step 63 - Complete release documentation and research evaluation

- Document setup, supported libraries and datasets, player feature coverage, simulation and model versions, caching, limitations and known issues.
- Include full-match benchmarks, realism comparisons, held-out AI evaluations, reproducibility instructions and model cards.
- Update the README, memory graph, additions register and backlog to reflect verified implementation status.
- Prepare the release only after the applicable regression checks pass. Record unresolved findings, external data limitations and research claims supported by the results.

## Phase 7 - Data integration and gameplay calibration (Steps 64-74)

Phase 7 follows the reported implementation of Steps 47-63. The existing manual starting-XI workflow remains the scope of the application. Use the Python libraries and accessible datasets listed in Step 52. Paid football API integrations, predefined club squads and automatic league management remain outside this plan.

### Current findings

The following findings come from the recorded implementation and validation reports. Reproduce them where necessary before changing the code.

| Area | Recorded result or limitation | Follow-up |
| --- | --- | --- |
| Current-season data | `soccerdata`, `statsbombpy`, `socceraction`, `kloppy` and `DataBallPy` were not installed or exercised in the Step 52 environment | Steps 64-65 |
| Player attributes | Changing `shooting` did not change the `finishing` conditioning value | Step 66 |
| Gameplay | All four Step 57 matches ended 0-0, with 4-8 passes and 0-2 shots over approximately 90 simulated seconds each | Step 67 |
| Ball movement | Controlled lofted passes and shots had stopping distances of approximately 132-205 m and five bounces | Step 68 |
| Goalkeeping | Goalkeepers sometimes stayed 0.4 m from the goal line while uninvolved | Step 69 |
| Performance | Single-match simulation reached 70.4 ticks/s in the short profiling benchmark, below the 200 ticks/s target | Step 70 |
| Match duration | Step 57 used 1,802 ticks and a compressed match clock, rather than approximately 108,000 ticks at 20 Hz for an uncompressed regulation match | Step 71 |
| AI training | MAPPO imitation regularisation used `behaviour_kl_coef=0.0` and the training environment defaulted to physics v1 | Step 72 |
| Research evidence | Highest reported validation level is Level 3 of 5, based on two matches from one competition and season without continuous tracking | Step 73 |
| Release | Step 56 reported 178 passing tests and Step 62 reported 23 passing checks. These results need to be refreshed after Phase 7 changes | Step 74 |

### [ ] Step 64 - Install and validate football data libraries

**Priority: Critical**

- Check Python compatibility and install the applicable optional dependencies for the Step 52 library pipeline in a reproducible environment. Record working versions and installation instructions.
- Exercise `soccerdata` readers for the available sources and a current-season sample. Verify the actual player identities, season filters, returned statistic fields and cache behaviour.
- Exercise `statsbombpy` against accessible StatsBomb Open Data and `socceraction` against the existing event dataset. Test `kloppy` and `DataBallPy` with permitted public tracking samples if available.
- Record source access conditions, collection and training permissions, missing fields, unavailable libraries and failed requests in `docs/library_data_coverage.md`. Do not fabricate data for failed downloads.
- Completion: produce real sample retrieval evidence for the usable libraries, record the coverage and access limitations of each source, and demonstrate cached operation after a source becomes unavailable.

### [ ] Step 65 - Collect player statistics across multiple leagues

**Priority: Critical**

- Use the verified library readers to build the searchable player identity index and collect 2026/27 statistics for selected players in the available leagues. Start with the top five European leagues and expand according to actual coverage.
- Apply the feature inventory in Step 52 for passing, dribbling, shooting, defending, goalkeeping, movement and decisions. Preserve source, season, measurements, denominators and confidence. Use historical events and tracking only where the source and player identity support the association.
- Reuse the existing identity registry, on-demand profile loading and dated cache. Handle transferred players, namesakes, different spellings and missing statistics.
- Completion: demonstrate two manually assembled mixed-club XIs using real library-sourced profiles, including a goalkeeper, a limited-minutes player and a player with incomplete metrics. Confirm cached profiles remain usable offline and saved replays retain their original inputs.

### [ ] Step 66 - Validate and correct player attribute mappings

**Priority: Critical**

- Trace the statistics-to-profile-to-conditioning-to-action pipeline. Reproduce and correct the `shooting` versus `finishing` mismatch identified in Step 59.
- Audit the names, scales, units, missing-value behaviour and role-specific defaults of all agent attributes. Check that direct measurements and estimated ratings remain distinguishable.
- Verify that changes in supported passing, finishing, dribbling, defensive, physical and goalkeeper attributes affect the intended decisions or physical execution. Use controlled scenarios with fixed seeds and comparable roles.
- Completion: demonstrate consistent attribute mappings for every supported category, add regression checks for the finishing mismatch and record measured behavioural sensitivity.

### [x] Step 67 - Improve passing frequency, possession and attacking intelligence

**Priority: Critical**

- Reproduce matches with low event counts and trace possession ownership, action choices, decision intervals, pressure, receiving options and failed action execution.
- Identify why attacks stall or produce few passing and shooting opportunities. Tune agent decision-making, supporting runs, space creation, progression and transitions based on the traces.
- Compare event rates per simulated minute against suitable real reference matches. Check pass completion, attack progression, possession duration, shot opportunities and tactical differences. Avoid forcing arbitrary goals or events to inflate statistics.
- Completion: demonstrate improvement over the recorded baseline across multiple seeds and formations, with legal possession states and repeatable results.

### [x] Step 68 - Calibrate ball friction, drag, bounce and shooting

**Priority: High**

- Repeat the Step 58 ground-pass, lofted-pass and shot scenarios. Verify distance, speed, flight height, time in motion and energy retained at each impact.
- Calibrate friction, drag, restitution and bounce damping using suitable reference measurements. Investigate excessive lofted-ball travel and confirm that the revised physics produces believable trajectories and stopping distances.
- Recheck ground passes, through balls, crosses, shots, first touches, deflections and controlled dribbling. Preserve deterministic replay through versioned configuration and record physics changes.
- Completion: produce before-and-after trajectory measurements, document calibration evidence and confirm that existing controlled scenarios and replay regressions pass.

### [x] Step 69 - Improve goalkeeper and defensive behaviour

**Priority: High**

- Review goalkeeper positioning in open play, build-up, one-on-one situations, crosses and shots. Improve positioning, sweeping and distribution using tactical context and player attributes.
- Improve defender marking, tracking runs, maintaining compactness, covering teammates and recovering after turnovers.
- Verify that defensive line depth, pressing and goalkeeper positioning react to tactical instructions and match situations. Use tracking reference data where available and document its limits.
- Completion: demonstrate appropriate positioning and decisions in controlled scenarios and compare defensive spacing, recoveries, shot prevention and goalkeeper actions across multiple seeded matches.

### [x] Step 70 - Optimise simulation performance further

**Priority: High**

- Profile the integrated engine using representative full-length workloads. Recheck the observation and state-validation bottlenecks identified in Step 55.
- Evaluate lightweight internal observation structures, reusable spatial computations and vectorised operations where measurements support them. Retain validation at appropriate interfaces and record architectural proposals before applying changes that require approval.
- Compare actual executed ticks per second, desktop frame time, batch throughput and memory on the same hardware and workloads. Pursue the 200 ticks/s single-process target at 20 Hz without weakening correctness.
- Completion: publish reproducible before-and-after benchmarks and verify physics, agent decisions and replay parity. Explicitly record any performance target that remains unmet.

### [x] Step 71 - Run uncompressed 90-minute matches

**Priority: High**

- Run matches with 45 simulated minutes per half and a 20 Hz engine, approximately 108,000 regulation ticks plus applicable added time or transition ticks. Keep the match clock aligned with the elapsed simulation time.
- Use different formations, tactical instructions and manually selected real player profiles, with and without substitutions. Include multiple seeds.
- Record actual duration, memory, event distributions, scorelines, fatigue, invalid states and replay verification. Check that replay and full-match analytics remain usable throughout the match.
- Completion: verify complete uncompressed matches across the planned scenarios, including half-time, full time and deterministic replay. Compare gameplay evidence against the historical reference distributions.

### [x] Step 72 - Retrain imitation and MAPPO agents using calibrated physics

**Priority: High**

- Confirm the training environment uses the calibrated gameplay and physics version approved for new matches. Preserve matching observation and action contracts across training and evaluation.
- Train imitation models on verified historical events and player features. Compare rule-based, utility, imitation, standalone MAPPO and imitation-conditioned MAPPO policies with equivalent data, budgets and seeds.
- Set and measure a meaningful imitation-prior regularisation coefficient for the applicable experiment. Verify that the prior affects training when enabled and conduct a controlled comparison with regularisation disabled.
- Run sufficiently long, multiple-seed evaluations with meaningful football events. Monitor reward components, realistic behaviour, player-specific decisions and team coordination to detect reward exploitation.
- Completion: retain training curves, configuration, checkpoint provenance and comparative evaluation evidence. Report whether the trained policies actually improve on the baselines.

### [x] Step 73 - Validate results across unseen leagues and seasons

**Priority: High**

- Expand the held-out evaluation to independent matches, seasons and competitions where accessible data supports it. Keep player profiles, normalisation and calibration evidence within the appropriate data cutoff.
- Evaluate action selection, individual player style, team coordination, event distributions, xG calibration and realistic movement. Report uncertainty, sample sizes and performance by role and competition.
- Reassess research validation Levels 4 and 5 against their documented criteria. Include ablations and repeatability evidence for claims about coordinated MARL and player-style replication.
- Completion: publish the evaluation results and the highest supported research level. Document unmet criteria and unavailable data instead of overstating validation.

### [x] Step 74 - Package and publish a playable beta release

**Priority: Medium**

- Run the complete automated suite and an end-to-end PySide6 smoke test. Cover installation, global search, manual XIs, tactics, full matches, playback, substitutions, reports, offline cache and replay compatibility.
- Prepare a reproducible installation and runnable desktop package with supported platform and dependency instructions. Document known bugs, performance limitations, data-source permissions and the distinction between measured and estimated player attributes.
- Update README, release notes, model cards, memory graph, additions register and relevant backlog entries. Confirm that restricted data, credentials and generated bulk artifacts are excluded from publication.
- Prepare a versioned beta candidate and verify installation from a clean environment. Publish or push it to GitHub when the user authorises the release.
- Completion: a documented, installable beta candidate with recorded validation results, supported research claims and release artefacts.

### Phase 7 execution order

Complete Steps 64-66 first to establish usable player data and correct attributes. Follow with gameplay calibration in Steps 67-69, performance optimisation and complete matches in Steps 70-71, then model training, unseen-data validation and beta preparation in Steps 72-74.

## Order and open decisions

The earlier steps describe the stabilisation and research work in Phases 5-6. The current next step, following their reported implementation, is Step 64. Use the Phase 7 findings and acceptance criteria to track remaining work.

The review established that several new physics helpers were called only in tests and reproduced a substitution replay mismatch and a bench selection reset. The playback interpolation issue was identified from the code path. Provider coverage, licensing, full-match performance and AI generalisation still require verification.

Paid external API integration is excluded from this plan. No implementation is authorised by this document alone.
