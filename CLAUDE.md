# CLAUDE.md

Research code for an undergraduate project (S-CURT, Korea University Sejong, 2026-09-23 ~ 2026-12-18):
off-ball defending scores from tracking data, built on exPress (xP, pressing) and OBSO
(Spearman 2018). Reply to the owner in Korean.

## Layout
- `src/opress/`, `scripts/01_*.py` ... `12_*.py`: the current project (see README for the step table).
- `trajectory/`: the first phase (ST-GNN trajectory prediction on Metrica). Self-contained, own README
  and pyproject; run its commands from inside `trajectory/`.

## Commands
- `pip install -e '.[dfl]'`, then the numbered scripts in order (data sources in README).
- `pytest` runs synthetic-data tests (no download needed); run before every commit.

## Conventions
- Write PR descriptions with a Korean section first, English below.
- Two separate scores (press quality, defensive positioning) and two separate 10-point ratings.
  Never combine them with weights.
- Validation uses internal criteria (cross-match reliability, xP AUC, OBSO shot AUC) and the
  team-level xG check. PFF analyst grades are not a validation criterion (whole-match grades).
- Frame the work as building on exPress, not as a critique of it.
- Coordinates: metres, origin at centre spot; each team's frames are oriented so the defending
  team defends the goal at x = -52.5 (OBSO) or attacks +x (presses), see `dfl.attack_dir`.
- Do not commit data (PFF, StatsBomb, DFL licences) or `*.pkl` results.
- Keep personal documents (application, schedule, emails, meeting notes) out of this public repo.
