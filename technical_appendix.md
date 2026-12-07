# Technical appendix | Turn & Recover

**Purpose.** This appendix documents the method implemented in `nfl_2027_turn_and_recover.ipynb`. It contains no measured results; use the executed official-data notebook for all empirical claims.

## Data and quality controls
- Inputs: `players.csv`, `combine_results.csv`, `combine_tracking.csv`, `games.csv`, `player_play.csv`. Match Combine and player records on NFL ID and draft year; match plays to season by game ID.
- Select Combine position OL and PLAYER short-shuttle tracking. Each attempt is grouped by NFL ID, draft year, event ID and attempt. Reject trajectories with fewer than 35 unique usable timestamps, gaps outside 0.05–0.16 seconds, or dominant-axis variance below 85%.
- Project coordinates onto the principal movement axis, smooth with a centered three-frame median, orient toward the first leg and identify the two extrema. Accept leg distances of 3–8, 7–13 and 3–10 yards, turn spacing of 0.3–4 seconds, and each two-yard exit time of 0.15–2 seconds. These are implemented quality filters, not official drill scoring rules.
- Interpolate the first crossing two yards from each reversal. Average the exit times per attempt and take the median across valid attempts per player.
- Outcome: percentage of eligible rookie regular-season offensive-line player-plays with pressure allowed. Exclude missing/nonbinary pressure flags and non-line alignments. Require at least 40 labeled plays and complete positive official shuttle-time and weight measurements.

## Model and evaluation
Baseline predictors: official short-shuttle time, Combine weight and roster position group (tackle versus interior/other). Enhanced predictors add recovery time. Fit numeric scaling and one-hot encoding on training records only; use Ridge regression with alpha = 5 and clip predictions to 0–100%. Train on draft classes 2023 and 2024 and hold out 2025. Minimum cohort sizes: 10 training players and 5 test players. Compare mean absolute error in percentage points. Improvement = baseline MAE minus enhanced MAE. Compute a percentile interval from 3,000 paired player-level bootstrap resamples (seed 2027 for primary analysis). Additional leave-one-class-out checks are retrospective; repeat the primary evaluation with an 80-play threshold.

## Interpretation and reproducibility
Pressure rate reflects opportunity, assignment, quarterback behavior, opponents and scheme; roster position may be retrospective. Missing tracking and limited rookie snaps can cause selection bias. The bootstrap conditions on fitted models; it is not a causal or fully independent replication analysis. Review the cohort counts, actual MAE and interval before drawing conclusions. Do not tune exclusions to obtain a favorable result. Attach the public executed notebook, cite official competition data and disclose AI assistance. Cite: NFL Big Data Bowl 2027, https://www.kaggle.com/competitions/nfl-big-data-bowl-2027.
