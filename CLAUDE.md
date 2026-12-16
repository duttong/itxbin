# CLAUDE.md — itxbin project context

## Environment

- Production conda env: `prod6`
- Run scripts as: `python3 <script>.py` or via the installed entry points
- Database: HATS next-generation MySQL database, accessed via
  `/ccg/src/db/db_utils/db_conn.py` → `db_conn.HATS_ng()`
- The helper wrapper `hats_db.py` provides `HATSdb` for quick one-off queries
- **Do not use `NUMERIC` for float columns** — the DB driver maps it to
  `decimal(10,0)` (scale=0), silently truncating decimal values. Use
  `DOUBLE PRECISION` or `FLOAT8` instead.

## Date range options (logos_dates.py)

The M4, FE3, IE3 and BLD1 loaders (`<inst>_gcwerks2db.py`), batches (`<inst>_batch.py`), ingests
(`<inst>_ingest.py`) and `ie3_eng2db.py` share `-s/--start`, `-e/--end`, `--all` and `--year`,
parsed by `logos_dates.py`. DATE is YYMM, YYYY-MM-DD or 'YYYY-MM-DD HH:MM' (UTC). `--end` is
inclusive at the precision given (`2605` = through May 31 23:59:59). The default everywhere is from
the start of last month to now. An ingest resolves the range once and passes it to its loader and
batch as explicit timestamps, so they cover the same rows. Older options still work (M4's positional
YYMM, FE3's `-a`/`-y`, `--start-date`/`--end-date`, eng2db's `--days`). The CATS scripts are not
converted (being retired; `cats_gcwerks2db.py --end` stays exclusive for logosint jobs).

## Topic notes (read the file when the task touches it)

- `claude_notes/lds_web.md` — omi LOGOS web pages (lds): Load page, `ng_ingest_jobs` / `logos_jobs.py`, analyte
  boxes, month spans, PRS sample sets/tagging/recalc/recalibrate/finalize, Trends figure, figures in the URL,
  Timeseries web view (BLD1, flask type, PRS).
- `claude_notes/ie3.md` — IE3 ITX port mislabels (2026-10-11) and the AC-cycle response correction
  (`ie3_resp_correction.py`, `ng_insitu_resp_corrections`; set `DEFAULT_END` when IE3 moves back).
- `claude_notes/programs_history.md` — M2 in logos_compare, combined data sets (`ng_logos_combined_data`), oldGC
  (`fecd_oldgc`), RITS import.
- `claude_notes/cats.md` — CATS ingest pipeline (export → gcwerks2db → aftp2db → batch, `mf_method_num` on insert)
  and IE3 vs CATS port schemes. **Never assume CATS's cal1/cal2 convention for IE3: check `ng_port_info`.**

## Key instrument/parameter numbers

| Instrument | inst_num | inst_id |
|---|---|---|
| M4 (mass spec) | 192 | `m4` |
| M2 (predecessor mass spec) | 47 | `m2` |
| FE3 (flask ECD) | 193 | `fe3` |
| BLD1 | 220 | `bld1` |
| PR1 (Perseus 1) | 58 | `pr1` |
| PR2 (Perseus 2) | 238 | `pr2` |
| Perseus combined tanks view | 58/238 | `prs` |
| IE3 | 236 | `ie3` |
| CATS-BRW | 239 | `cats` (site=brw) |
| CATS-SUM | 240 | `cats` (site=sum) |
| CATS-NWR | 241 | `cats` (site=nwr) |
| CATS-MLO | 242 | `cats` (site=mlo) |
| CATS-SMO | 243 | `cats` (site=smo) |
| CATS-SPO | 244 | `cats` (site=spo) |
| RITS-BRW/NWR/MLO/SMO/SPO | 246/247/248/249/250 | none (published data only) |
| oldGC (flask ECD 1977-1995, aka FE1) | 251 | none (`hats.fecd_oldgc`) |
| OTTO (flask ECD 1994-2019, aka FE2) | 237 | none |

| Compound | parameter_num |
|---|---|
| CFC-113 | 32 |
| CFC-113a | 178 |

## Key database tables

- `hats.ng_data_processing_view` — main analysis view (areas, normalized
  responses, mole fractions, run metadata)
- `hats.ng_insitu_data_view` — IE3 analysis/mole-fraction view with
  `rejected`, `rej_flags`, `background`, and `mf_num`
  (`ng_insitu_mole_fractions.num`); used by `IE3_Instrument.load_data()`
- `hats.ng_analysis.test_num` — equipment test number for Test runs
  (`run_type_num=10`), joins to `ccgg_equip.equip_tests_view.test_num` (that
  view has one row per test event, so use `SELECT DISTINCT` for test-level
  fields); `0` for non-test rows. FE3 fills it in `fe3_gcwerks2db.py` from the
  run's `testinfo_*.json` (falling back to `meta_*.json`'s 5th element). For
  Test runs `port_info` holds the operator-entered per-injection `sample_id`
  (e.g. `100-MM` on a spare port) and bypasses `split_pairid_flaskid()`, so
  `pair_id_num`/`flask_id` stay 0. testinfo covers only the Main sequence;
  it is placed in the full SSV sequence by a unique substring match (or a
  `main_offset` key if the FE3 app ever writes one). DDL in
  `sql/ng_analysis_test_num.sql`.
- **Test flasks in regular flask runs.** FE3 and M4 also run equipment test
  flasks inside ordinary flask runs (run type 1, `test_num` 0). Only the event
  marks them: `ng_analysis.hatsflask_event_num` in
  `ccgg_equip.equip_tests_view.hatsflask_event_num` (as omi equip_test_results).
  2026-11-19: 168 FE3 + 42 M4 analyses, 22 pairs, all site BLD. They are left out
  of time series and exports by `mstar_pairs.TEST_EVENTS_SQL` (inside
  `MSTAR_PAIR_AVG_SQL`) and `not_test_pair()` (pair id filter, for
  `ng_data_processing_view` / `ng_pair_avg_view`, which carry no event); test
  results read the DB directly and are unaffected. Use `IN (subquery)`: a join
  to `equip_tests_view` takes ~3.5 s. Older BLD cylinder/zero-air fills
  (2022-09..2024-08, 48 analyses) predate the test system and are not caught.
- `hats.ng_analysis.hatsflask_event_num` — the analysis's `hatsflask_event.num`
  (added 2026-10-29, as PRS's `hats.analysis.hatsflask_event_num`).
  `ng_data_view` joins `hatsflask_event_view` on it for sample date, site and
  met data; never go through `hatsflask_inv.event_num`, which is only each
  flask's *current* event. Loaders set it with
  `HATS_DB_Functions.link_hatsflask_events()` from the `(pair_id, flask_id)`
  match (M4 in `m4_samplogs.py`, FE3 in `fe3_gcwerks2db.py`), warning on pairs
  with no event. OTTO pair means (`flask_id = 0`) carry the pair's first event.
  BLD1 rows have no pair id and stay NULL. DDL and the typo review query in
  `sql/ng_analysis_hatsflask_event_num.sql`
- `hats.ng_analysis.ccgg_event_num` — the `ccgg.flask_event.num` of a CCGG
  flask (0 = none); `ng_data_view` left-joins `ccgg.flask_event_view` on it for
  sample_id, site, sample date and lat/lon/alt, for any run type. M4 sets it
  for PFPs, and for CCGG flasks run as flasks under their own id
  (`m4_samplogs.resolve_ccgg_flask_event()`: label `grf_12_may_26_#C14#11`,
  parsed for any site; needs one `ccgg.flask_event` with that id and site on
  the sample date, else exactly one within a day). Such single-flask events
  drop out of `MSTAR_PAIR_AVG_SQL` (two-flask rule) but not
  `ng_pair_avg_view`. FE3 sets it for CCGG flasks typed into the FE3 app by their own ID
  (letters, `#`, `-`, e.g. GRF firn air `C14#11`, `SIO-22`; FE3_acquisition
  9c45f95): the app stores the bare ID in the meta flask dict (no PairID, so
  `pair_id_num`/`flask_id` stay 0) and the event in meta[4]
  `ccgg_event_nums`. `fe3_gcwerks2db.py` writes that, or looks the ID up in
  `ccgg.flask_event` (latest event within 730 days before the analysis) for
  meta files without it; an update never overwrites a non-zero value with 0
- `hats.ng_mole_fractions` — computed mole fraction output table (upserted by
  batch scripts and logos_data)
- `hats.ng_mole_fraction_tags` — tag table for M4/FE3/BLD1 mole fractions
- `hats.ng_mole_fraction_tag_override` — `(ng_mole_fraction_num, tag_num,
  removed_datetime)`, unique on the first two: automatic tags a QA/QC session
  removed by hand, which taggers must not re-apply. DDL in
  `sql/ng_mole_fraction_tag_override.sql`; seeded 2026-10-06 with 1,117 rows
  (the first standards that had lost 316)
- `hats.ng_insitu_mole_fraction_tags` — tag table for IE3 mole fractions
- `hats.calibrations` — per-run aggregated tank calibration values (avg
  mole fraction, stddev, n, run_number, scale_num) keyed on
  `(serial_number, date, time, species, inst, parameter_num)`; kept current
  by `upsert_calibrations()` (see below); read by the Tanks tab in logos_data.
  Tank plots filter out sentinel values with `mixratio <= -99` and `flag != '.'`.
  `flag` column: `'.'` = all injections in the group were unrejected; `'M'`
  reserved for partially-rejected groups (not yet written by `upsert_calibrations()`).
  Groups where **all** injections are rejected are **deleted** from this table
  by `upsert_calibrations()` rather than left stale — re-run the batch script
  after rejections to keep this table current.
  **Minimum injections:** `upsert_calibrations()` only writes groups with at
  least `self.MIN_CAL_INJECTIONS` unrejected injections (base default `1`;
  `FE3_Instrument` overrides to `3`). FE3's "Other" (run_type 4) cal category
  also carries single-injection test runs that aggregate to `num=1`, `stddev=0`
  rows — meaningless as calibrations and they break drift fitting (caldrift).
  Below-threshold groups are deleted like fully-rejected ones. The gate is a
  no-op for instruments left at `1` (M4, BLD1, Perseus). Note it only cleans
  groups re-encountered with a valid mole fraction; single-injection runs whose
  mole fraction recomputes to NaN are already dropped before the gate, so a
  historical bulk `DELETE ... WHERE inst='FE3' AND num<3` was used once to clear
  the pre-gate residue.
  `hats.calibrations_view` re-derives the same data live from `ng_data_view` /
  `prs_data_view` (always reflects current rejection state, but ~100× slower);
  note: PR2 is currently absent from `calibrations_view` due to a `level`
  filter bug in the view (tertiary standards excluded); awaiting DB fix.
- `hats.ng_cfc113a` — M4 molar response factors (R1–R4) for CFC-113/113a
  deconvolution, windowed by reference tank and date
- `hats.scale_assignments` — calibration scale coefficients (coef0, coef1)
  used by `calc_mole_fraction_scalevalues` for most M4 analytes
- `hats.ng_insitu_analysis` — IE3 GC run metadata (`num, run_time,
  analysis_time, site_num, inst_num, port`); `run_time` groups all port
  injections for one GC run, `analysis_time` is per-injection
- `hats.ng_insitu_mole_fractions` — IE3/CATS computed mole fractions joined to
  `ng_insitu_analysis` via `analysis_num`; IE3 air ports are 3 and 7;
  CATS air ports are 4 and 8; `sample_loop_temp/pressure/flow` upserted by
  `ie3_eng2db.py` (IE3 only). `sample_loop_temp` is **per channel** (IE3
  loops a/b/c run near 38-40 / 36 / 31-33 C); analyze it per channel, not
  one row per analysis
- `hats.ng_insitu_resp_corrections` — per-injection peak-height factor
  `(ng_insitu_mole_fraction_num PK, factor, model, created)`; no row = 1.
  See "IE3 AC-cycle response correction" below. DDL in
  `sql/ng_insitu_resp_corrections.sql`
- `hats.ng_integ_sets` / `ng_integ_parameters` / `ng_integ_peakid` — GCwerks
  integration parameter and peak ID files, one set per file per `(inst_num,
  channel)`, one row per line (DDL `sql/ng_integ_params.sql`). `param_set
  'gcwerks'` is a copy of GCwerks' files (`<name>.edited` wins), kept in step by
  `logosint_params_import.py [insts] -i` (sha1 per file; unchanged files skipped).
  `'logosint'` is edits saved from the omi logos_integ page, read in front of the
  gcwerks set name by name; GCwerks never reads them. Saves and reverts set
  `retired_at` instead of deleting. `hats.ng_integ_lines_view` gives the current
  sets back as file lines; logosint (`explain`, `peaks`) reads it with the
  `mysql` client, or from stdin (`--params-stdin`, how the page calls it).
  Folder -> inst_num: CATS sites 239-244 (`smo_cats` 243), `smo` = IE3 236,
  `pr1` = /nfs/hats/Perseus-1; `std` has no inst_num and is not imported.
- `hats.ng_preferred_channel` — preferred channel per `(inst_num,
  parameter_num, start_date)`; used by `return_preferred_channel()` on FE3
  and IE3 instruments (e.g. IE3 CFC12→`b`, CFC11→`c`)

## CFC-113 / CFC-113a coupling (M4)

These two compounds co-elute on M4 and must always be processed as a pair
using the Montzka two-equation deconvolution. Key points:

- `M4_Instrument.calc_mole_fraction()` automatically routes pnum 32 and 178
  through the deconvolution — all logos_data call sites are covered
- `m4_batch.py -p 32` and `-p 178` are equivalent: both recalculate and
  upsert pnum=32 and pnum=178 together
- After any logos_data edits to CFC-113 or CFC-113a, run
  `m4_batch.py -p 32 -i` to write correct deconvolved values back to DB
- Reference data and the Montzka email are in `cfc113a/`

## Class hierarchy

`Perseus_Instrument` is currently for tanks/calibrations. It uses PR1
analytes from `hats.analyte_list` and queries calibration records for both
`PR1` and `PR2`.

`M4_Instrument` is also the tank/calibration facade for the M-system. The
standalone `logos_tanks m4` entry queries `hats.calibrations` for `M1`, `m1`,
`M3`, `m3`, and `M4`, while keeping M4 as the user-facing entry point and
analyte list.

## Tagging / rejection model

- Current NG rejection state comes from tag tables, not the legacy
  three-character `flag` columns.
- `rejected` is the dataframe column used by `logos_data`, `logos_timeseries`,
  and `logos_tanks` filtering.
- Manual reject tags default to `tag_num=141`.
- Tag 299 (`T`, "Analytical methods test") marks samples measured as part of
  an analytical methods test; it rejects and has no informational partner. It
  is in the Multi-Tag panel's Measurement Issues section (`_TAG_LAYOUT` in
  `logosdata/logos_tagging.py`).
- GCwerks reject tags use `tag_num=324`; GCwerks DB loaders synchronize this
  tag for the rows in the current flagged export by deleting stale 324 tags and
  reinserting current ones.
- M4 first-reference tags use `tag_num=316`. `flag_first_reference_run()` in
  `m4_gcwerks2db.py` is idempotent: it `INSERT IGNORE`s 316 on every mole
  fraction of the first standard of each run_time, except those listed in
  `hats.ng_mole_fraction_tag_override` (below). "First" is the first standard
  of the whole run (looked up from 2 days before the loaded window), not of the
  part inside the window; before 2026-10-06 a run straddling midnight at a
  month boundary got a second 316 on its first post-midnight standard (3 runs,
  129 tags, removed and recalculated). Removing 316 in logos_data writes an
  override row, so the tagger never puts it back; re-applying the tag deletes
  the row. (`qc_status` is still moved `'P'` -> `'F'` for these rows but no
  longer gates the tagging.) Only 316 is override-remembered so far
  (`_OVERRIDE_REMEMBERED_AUTO_TAGS` in `logosdata/logos_tagging.py`); there is
  no insitu (IE3/CATS) override table yet. The tagger adds tags but does not
  delete stale ones.

## IE3/CATS in-situ timeseries (logos_timeseries.py)

- `TimeseriesWidget.query_insitu_data()` queries `ng_insitu_analysis` ⋈
  `ng_insitu_mole_fractions` ⋈ `gmd.site` for unflagged air-port data;
  runs for IE3 (inst_num=236) and all CATS inst_nums (239-244)
- Air ports: IE3 uses ports 3 & 7; CATS uses ports 4 & 8 (from `AIR_PORTS`
  class attribute on each instrument). Their cal/ref ports differ too — see
  "IE3 vs. CATS port scheme" under CATS ingest pipeline below.
- Channel is extracted from the analyte display name (e.g. `"CFC12 (b)"` →
  `channel='b'`) and applied as a SQL filter — avoids mixing channels that
  share a `parameter_num`
- Air ports are split into **Air1** and **Air2** on the plot, both as filled
  circles at different brightness levels of the site color
- `TimeseriesWidget` defaults to the site passed via `--site` (stored as
  `instrument.site`); other instruments default to BRW/MLO/SMO/SPO
- Right-click a point → navigates main window to that GC `run_time`

## logos_data.py (GUI)

- Requires a display (`$DISPLAY` must be set); connect with `ssh -Y`
- Single-parameter context: `self.run` holds data for one pnum at a time
- Save action calls `upsert_mole_fractions(self.run)` — mole fractions must
  be correctly computed before saving
- For M4 CFC-113/113a, the GUI recalc paths load the partner pnum from DB
  internally; authoritative recalc should be done with `m4_batch.py -p 32 -i`

## Sample sheets (sample_sheets/)

The sample sheet code is its own repo, `sample_sheets/` (github
duttong/check_sheets, deployed to `/hats/gc/itxbin/sample_sheets` by `deploy`),
with its own README.md and CLAUDE.md: the AI readers behind `checkin` and
`checkin_ccg`, the PDF splitter, the CCG archive script, the nightly `scanned`
recount and the archive audit (`sample_sheets_account.py`). `checkin` and
`checkin_ccg` here are links into the deployed copy.

