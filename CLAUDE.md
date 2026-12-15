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

## LOGOS Load page and ingest jobs

- omi `hats/logos_data.php?view=load` (+ `logos_load.js`) queues jobs in `hats.ng_ingest_jobs`
  (DDL `sql/ng_ingest_jobs.sql`) through the service ops `jobs` / `jobqueue` / `jobcancel` in
  `logos_data_service.py`. `logos_jobs.py` (cron on catsdata, every minute) runs them, one per
  instrument at a time, streaming the output into the row's `log`.
- A job is the instrument's own ingest script: `fetch` = the daily run; `reload` = `--steps
  [update,]load,batch -s .. -e ..` (FE3 adds `export`, IE3 `eng,methods`); `recalc` = `--steps batch`.
  `logos_jobs.INSTS` lists the instruments (M4, FE3, IE3-SMO, PRS) and is read by the service too.
- **Analyte boxes in Multi-Tag (2026-12-08):** `ld_analytes.js` (omi, shared with the Load page) draws them. Data view:
  "Copy to" (collapsed, remembered per instrument in localStorage `ld_copyto.<inst>`, default all) replaces copying to
  every analyte: op `copyall` takes `analytes` (display names; the one shown and M4's CFC-113 pair always come along,
  `tag_targets()` / `LINKED_PNUMS`), copies (`update_flags_all_analytes(..., targets)`) and recalculates only those; PRS
  "Queue N compounds" queues a recalc job of the same compounds. Timeseries: "Tags go to" (default the analyte shown,
  `lt_tagto.<inst>`): `tstag`/`tscomment` with `analytes` also tag the same analyses' rows of the others (`_ts_spread`;
  in situ names have no channel, so a compound means every channel; PRS: `apply_measured`). No list sent = old behaviour.
- **Several months at once (2026-12-08):** for month lists (in situ, PRS; op init `span_max` = 12, else 0) the Data view's
  run list is a `<select multiple>`: shift-click (or Shift+Up/Down) picks a span, loaded 350 ms after the last click, the
  months between filled in (contiguous only), at most 12 (counted back from the last). The run id is `YYYY-MM..YYYY-MM`
  (`SPAN_ID`, `run_range()`), so load, tag, comment, Save, Copy to and the PRS preview all cover the span; Ctrl+Shift+Left /
  Right slides it a month. An in situ tag-save refits every weekly fit of the span (3 months: ~15 weeks, ~7 s). PRS Recalc
  now takes at most 3 months (`PRS_RECALC_MAX_MONTHS`, it blocks the service); Queue takes the span. Cal weeks are never in
  a span. GC-run instruments (M4, FE3, BLD1) stay one run at a time.
- **Sample sets (2026-12-11, PRS only):** the Data view's "Sample set" section (above the analyte list; omi logos_data.js
  `computeSet()`, `PRS_TYPES`) replaces PRS's run type select: days (UTC), sample types (`pidx` = `SAMPLE_TYPE_NUM`), sites,
  and ids (a number = exact flask id, pair id or PFP package; pair-flask; else text in sample id/tank/port info). Only the
  set's points are drawn, selected, stepped and autoscaled (the standards' curve stays; values from everything loaded);
  the mask is by row index and rebuilt for every new load (`syncSet()`). Its dates widen the months loaded (<= span_max).
  Named sets are per browser (localStorage `ld_sets.<inst>`), not in the URL. Multi-Tag's "Select all shown" (every
  instrument). With a set on, Copy to sends only the set's injections; other session changes wait (the note counts them).
- **Some analytes only (2026-12-08):** Recalculate and Reload show analyte checkboxes (display name, `(channel)` for
  FE3/IE3; from `hats.analyte_list` by the instrument's inst_num, `job_analytes()` in the service). The job's
  `ng_ingest_jobs.analytes` (`sql/ng_ingest_jobs_analytes.sql`; NULL = all, also when every box is checked) holds
  `29,32` or `22:b,114:c`; logos_jobs passes it as the ingest's `-p`, which only the batch step (PRS: recalc, one
  `prs_recalc.py` per compound) takes, so a reload still loads everything. The batch scripts take the same list
  (`ingest_common.parse_params()`; a pnum without channel = every channel it has). M4's CFC-113/113a are linked
  (`JOB_LINKED_ANALYTES`): one checks both. PRS reload has no checkboxes (no recalc step). The service checks
  for the column, so the page shows no checkboxes until the DDL is run.
- **PRS analyte usage ranges (2026-12-09):** `hats.analyte_list.start_date` / `end_date` for inst 58 and 238 are filled
  (`sql/analyte_list_prs_dates.sql`): start = the instrument's first analysis (the same for all its analytes), end = NULL
  while measured, else the last analysis with a GCwerks peak in `hats.raw_data` (no peak = not analysed); end = start =
  never measured there; PR1 (retired 2026-04-22) every row ends. Op init's `analyte_ranges` (`analyte_ranges()`,
  `ANALYTE_RANGE_INSTS = {'prs'}`: other instruments' dates are not curated) merges PR1 + PR2; the Data view greys the
  analytes not measured in its From..To and puts them at the bottom (`analyteOff()`, `orderAnalytes()`); the Timeseries
  view does the same for its From..To years (op tsinit `analyte_ranges`, `_ts_analyte_ranges()` by parameter_num;
  `tsGasOff()`, `tsOrderGas()` in logos_ts.js). Set once, by
  hand, not derived live. Nothing else reads these columns (the RITS importer writes them).
- PRS (page id `pr1`, the lds/logos_integ id; Perseus PR1 58 + PR2 238) is in the Data view **read only**, as the
  desktop (`READ_ONLY_INSTS` in `logos_data_service.py`, `read_only` in op init): its run list is calendar months
  (`MONTH_RUN_INSTS`; months with `hats.analysis` rows), each loaded with `Perseus_Instrument.load_data()` from
  `prs_data_view` (the legacy chain, not `prs_analysis`/`prs_mole_fractions`), the run type picking the plot groups
  shown. Tags are read from `hats.flags_internal` for the Point box; smooth/save/run notes are refused.
  Chrom View works as M4's (`MS_INSTS`: GC/MS, channel 0, the quantitation ion, GCwerks' stored integration), from the
  Perseus-1 GCwerks folder PR1 and PR2 share (`CHROM_DIRS`: /nfs/hats/Perseus-1 on omi), not `Perseus_Instrument.gc_dir`.
  Web only: the desktop's Chrom View still fails for PRS (no channel; it reads `gc_dir`).
  Its Timeseries view tags samples too (see the Timeseries section).
  **Being built (2026-12, PRS still on DataQC, both write the same tables):** for people with rw on `pr1` (lds app grants;
  2026-12-05: Isaac Vimont, Molly Crotwell, plus whole-app Geoff and John; `PRS_TAGGERS` was dropped that day) the
  Data view tags PRS (`tag`/`comment`/`copyall` -> Perseus_Scripts `prs_tags.py`, DataQC's rules on `hats.flags_internal`,
  live tables), shows the Lowess curve the S tags give after an S tag or standard tag (`prs_preview()`, `prs_lowess.py`),
  and recalculates: "Recalc <compound> now" (op `prsrecalc`: `prs_recalc.recalc_period()` in the service, this compound and
  month, ~3 s, blocks other lds requests meanwhile; mole fractions are recalculated past the month's ends where the smoothing of the segment it shares with the next or last month changed) or "Queue every compound" (a `recalc` job: `prs_ingest.py --steps
  recalc [-p]` -> `prs_recalc.py -i`, not in the daily set). The Load page's **Recalibrate** (2026-12-08, above Recalculate, PRS only, with the
  analyte boxes) is DataQC's Recalibrate (`recalib_v3.m`): a `recalib` job, `prs_ingest.py --steps recalib [-p]` ->
  `prs_recalc.py --recalibrate -i` -> `callProcForPeriod('prs_update_std_mole_fractions', ...)`, which REPLACEs
  `mole_fractions.C_reported` = stored `relative_ratio.RL_reported` x the current `scale_assignments_view` value of the
  analysis's `std_serial_num` (coef0..coef2, tzero), every sample type; no smoothing, tags, pair diffs or
  hats.calibrations. RL_reported has 4 decimals, so unchanged tanks move by <= 5e-5 x the assignment. Without -i it
  reports per compound what would change. It needs `'recalib'` in `ng_ingest_jobs.action`
  (`sql/ng_ingest_jobs_recalib.sql`); the service offers it only once the ENUM has it (`_jobs_actions`).
  **Finalize / Unfinalize** (2026-12-09, PRS only, with the analyte boxes) replace DataQC's Finalize
  (`finalize_includes_RL_check_v2.m`): `finalize` / `unfinalize` jobs, `prs_ingest.py --steps finalize|unfinalize [-p]` ->
  Perseus_Scripts `prs_finalize.py [--unfinalize] -i`. Finalize deletes the preliminary reject tag 318 from the compounds'
  samples analysed in the range (every sample type, as DataQC); 319 ("may be ready for release", information) stays, so
  319 without 318 = finalized, and Unfinalize puts 318 back where 319 is. `hats.prs_calc_mole_fractions` adds 318 + 319 to
  newly inserted HATS/PFP/CCGG rows only. Without -i the script reports per compound (preliminary / finalized). Needs
  `sql/ng_ingest_jobs_finalize.sql` (ENUM); the job row (`requested_by`, `log`) replaces DataQC's Finalize.log. Every PRS recalc write holds the MySQL lock `hats.prs_recalc`
  (GET_LOCK: omi's service and catsdata's jobs; Recalc now refuses while it is held). DataQC takes no lock. Op init sends
  `tag_only`; the page's `canTag()` opens Multi-Tag on it. The service imports Perseus_Scripts/ (deployed) or pr1/.
  Its Multi-Tag panel is PRS's own compact one (op init `prs_tags` = `prs_tags.panel()`; `buildPrsTagPanel()` in
  logos_data.js): tags on the selection as chips, the S tags as one Smoothing choice (None, S0-S5), a search box, the 15 most used rows
  (5-year use, cached a day in the service), then every tag by section with R/I paired by letter and sub-tags folded;
  collection/selection tags hidden when no flask/PFP/test is selected. A comment on an untagged point writes tag 281.
  How PRS uses S tags (2025-26 data): one standard after an instrument event gets an S tag on ~every compound, each its own
  span (~38 compounds S5, ~32 S1; ~10 standards a day on PR2, so S5 ~ 5 days); a short S0 stretch (median ~18 h) marks a
  break. The page draws each segment start of the compound (op replies carry `segments`, `prs_segments()`). Smoothing can
  differ by compound (Molly, 2026-12-08), so the "All compounds: New segment / S0 break" row (op `prssegment`) was removed:
  S tags are copied like any tag (`prs_op_copyall`: an S tag replaces the target's; Smoothing None copied = every S tag off),
  only to the compounds checked and each analysis measured (`prs_tags.apply_measured`). `prs_tags.new_segment()` /
  `usual_spans()` are still in Perseus_Scripts, unused.
  An S tag on a sample (tank, flask, burn) starts a segment at the next usable standard (`prs_lowess.apply_sample_tags`;
  DataQC's fetch returns standards only and smooths across it). The samples between the standards on either side are held:
  the earlier standard's value before the tag, the later one's from it (`held_curve`; on load `prs_hold_samples`, as the
  view interpolates straight across). Mole fractions for samples before the tag need
  `~/procedures/hats.prs_calc_mole_fractions_sample_stag.sql` (2026-12-07, Isaac to install); the live block holds only those after it.
  Its Load jobs run `prs_ingest.py` (`fetch` =
  export + load from last month; `reload` = `--steps [update,]export,load -s .. -e ..`; `recalc` from the Data view, `INSTS['pr1']['actions']`), which
  wraps the Perseus_Scripts repo (github duttong/Perseus_Scripts, deployed as `itxbin/Perseus_Scripts/`) under lock
  `pr1`: `pr1_export.py` (gcexport from the start's month) and `pr1_gcwerks2db.py` (into `hats.analysis`/`raw_data`/
  `ancillary_data`/`flags_internal`, from the exact start), both with `-e END` when the end is in the past (needs
  Perseus_Scripts from 2026-12). `ng_ingest_jobs.inst` is VARCHAR(16) (checked on db-int2 2026-12-04), so new
  instrument ids need no table change; jobqueue still reads the row back to catch a job not stored as asked.
- `means` jobs (IE3 and the CATS sites, `logos_jobs.MEANS_INSTS`) run `insitu_monthly_means_batch.py
  <ie3 | cats SITE> [-p PNUM] -i`, queued by the Data view's Multi-Tag panel ("Monthly means": this
  analyte or all). They need `ng_ingest_jobs.parameter_num` (NULL = every analyte); only means jobs
  write it. `hats.ng_insitu_monthly_means` is otherwise rebuilt nightly by cron (`--all -i`): a full
  history takes ~20 s per gas per instrument, too slow to run on every tag. It is the only stored
  monthly-means table; flask monthly means are computed live.
- The ingest scripts take `--steps` (`ingest_common.py`; default = the daily set; `update` =
  gcupdate from the range's month + gccalc, in the daily set only for M4) and hold an instrument lock
  for the whole run (`logos_lock.py`, `/var/tmp/logos-ingest-<m4|fe3|ie3-smo>.lock`), so a job and
  the cron run never overlap.

- **Trends figure (2026-12-14, M4 only):** the Data view's Figures section, next to Thermo: one Additional column
  (`hats.ng_ancillary_data`) for every injection over months or years, coloured by sample type (`run_type_num`; flasks one
  type, zero air and tests off in the legend at first), with its own dates (default 2 years). Op `trend`
  (`TREND_INSTS`, `TREND_TYPES`) in `logos_data_service.py`, `drawTrend()` in logos_data.js. The y axis fits the bulk
  (quartiles +/- 4 IQR per type) unless Full scale; right-click opens the run. `pfp*` columns are read for PFPs only.
  Confirmed M4 events (`hats.ng_inst_logs` rows with `event_label`, `event_status='confirmed'`; reviewed on omi
  `hats/m4_events.php`) are drawn as labelled lines, coloured and switched by category (dryer off at first).
  After repeller the menu offers HFC-134a and nPent area/p (area / net_pressure), not normalized (2026-12-15, Scott's MSD response and Mg dryer
  diagnostics; `TREND_RESP`, op init `trend_values`, op trend `area:<pnum>` from `load_data()`; normalized `resp:` dropped, `TREND_RESP_KINDS`, ~2.4 s for two years).
- **Figures in the URL (2026-12-15):** the open figure is `fig=<name>` with its settings as `fig.<key>=<value>`
  (`syncUrl()`; each `FIGS` entry's `url()` / `fromUrl()`, read once at start). Trends: `v`, `from`, `to`, `hide`, `ev` (both
  always written, empty = none off), `full`, `x` (zoom). Thermo has neither (follows `run`). A new figure adds its own two.

## LOGOS web Timeseries view

- omi `hats/logos_data.php?view=ts` (+ `logos_ts.js`) is the desktop Timeseries tab. It shares the page with
  the Data view; the header's Data/Timeseries links switch views without a reload, so a right-click on a point
  calls `window.LD_openRun()` (logos_data.js) and opens that run in the same tab.
- Service ops `tsinit`, `ts`, `tstags`, `tstag`, `tscomment`, `tsexport` in `logos_data_service.py` call
  `logosdata/logos_timeseries_web.py`, whose `HeadlessTimeseries` borrows `TimeseriesWidget`'s own query and
  dataset methods with plain values for its Qt controls. Change a timeseries query in `logos_timeseries.py`
  and both the desktop and the web follow.
- Tagging from the time series writes tags only (as the desktop); `tstag` accepts only the instrument's own
  mole fractions (M4: also M1/M3, inst 46/54).
- BLD1 (AirCore): `bld1_timeseries()` in `logos_timeseries_web.py`. Core injections are run type 9, port 1; flights
  come from `ttea.ac_gc_vertical_profile` (launch time, all BLD), joined on the run's date, and every injection is
  drawn at the launch time (no altitudes stored). The site buttons are FE3's and choose fECD surface data for the same
  compound (`surface_for()`: FE3's preferred channel where it has two), NWR by default; only AirCore points are
  tagged from BLD1. Web only so far; runs with no launch record (2021-22 lab runs, Apr 2025, ...) are left out.
- **Flask type (2026-12-08):** every flask row of op `ts` carries `ft` (G glass / S steel from `hats.hatsflask_inv.flask_type`
  by flask id, PRS from `prs_data_view.flask_type`; M a pair of both, P a PFP, null unknown). Where the data hold both, the
  reply adds `pair_G`/`pair_S`, `tenday_G`, `monthly_S`, ... (that type's flasks; PFP pseudo-sites left out, the page takes
  them from the all-flask set). The page offers Glass / Steel / Both / Split (`#ltFtype`, localStorage `logos_ts.ftype`) only when a
  ticked site has both types (2026: ALT, BLD, CGO, PSA, SMO, SPO, SUM, WIS); Both draws glass with its own symbol
  (`GLASS_SYMBOL`), Split (`X`) draws the glass-only and steel-only means side by side to compare them: glass as stars in another
  shade (`glassShade()`: darker, lighter on dark colours), lines through each type's 10-day/monthly means (glass dashed,
  broken at gaps), faint samples, and a lower panel of glass − steel monthly means per site with mean ± s.d. and months
  (`ftDiff()`; reads the means if not loaded). 2019-26 HFC-134a: ALT +0.05 ± 0.38 (14 months), CGO -0.00 ± 0.28 (64). A stored mixed pair average (M1/M3, the 10-day/monthly SQL) is in neither type's means; OTTO is unaffected.
- PRS: `prs_timeseries()` in `logos_timeseries_web.py`, web only (the desktop has no PRS Timeseries tab). Every PRS PFP
  site is its own `<SITE>_PFP` pseudo-site (~53 CCGG sites, op tsinit `pfp_sites`, `prs_pfp_sites()`), behind the
  page's "PFP sites" button (`logos_ts.pfp.pr1`); before 2026-12-08 only MLO/MKO were split and LEF/NWR/THD/BLD PFPs
  were drawn as their flask site. Multi-Tag
  (2026-12-05, rw on pr1) tags its samples with the Data view's compact panel (`LD_prsTagPanel` in logos_data.js, no S
  tags): a sample's `mf` is its analysis_num and the tag ops send the analyte (`prs_ts_tag`, `_ts_prs*` in the service);
  the reply carries prs_data_view's flag (`rej`), as tag 318 counts as a reject tag but not in the flag. `relstd` false:
  no Relative Stddev. `prs_data_view` flask (HATS) and PFP rows,
  PR1 + PR2, MLO/MKO PFPs as their `_PFP` pseudo-sites, test pairs left out; `rejected` = `rejected_other_than_preliminary`
  as in the Data view (tag 318 hides nothing). Flask and pair means from `TimeseriesWidget.build_datasets()`; 10-day and
  monthly means average each event first (as logos_compare's PRS monthly means) and come with the samples. A point opens
  its analysis month in the Data view. `LD_TS_SKIP` on the page is empty now.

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

## M2 program (logos_compare)

M2 (inst_num=47, inst_id `m2`) is the predecessor mass-spec program, stored
in the `prs` tables alongside PR1/PR2 (`hats.prs_data_view`, `hats.analysis` ⋈
`hats.mole_fractions`). It is wired into `logos_compare` as a selectable
program. Key points:

- Data spans **1994–2015** by sample date (analyzed 2007–2015; old archived
  flasks were run later). `PROGRAM_YEAR_LIMITS["m2"] = (1994, 2015)` greys the
  checkbox out when the selected range doesn't overlap.
- Air samples use **`sample_type='Flask'`** (PFP pseudo-sites use `'PFP'`),
  unlike PR1 which uses `'HATS'`. The data path is
  `TimeseriesWidget.query_m2_monthly_mean_data()` — a near-copy of the PR1
  method with `inst_num=47` and the Flask/PFP filters.
- M2 shares most `parameter_num`s with PR1/M4, so those compare on the same
  panels automatically. **Exception (resolved by a one-time DB edit):** M2's
  CFC-11 was originally pnum **28** (`CFC11_A`) while M4/PR1 use 29 and FE3
  uses 114. `hats.mole_fractions.parameter_num` was updated **28→29 scoped to
  inst_num=47 only** (inst 46/54 still use 28) so M2 CFC-11 unifies on pnum 29.
  This relabels the quantitation (`_A`→`_B`) without re-quantifying values, so
  watch for a CFC-11 offset vs other programs in the diff panel.
- `hats.analyte_list` for inst_num=47 holds one row per data-param (CFC-11 as
  pnum 29), mostly copied from PR1's rows; this is what gates M2's selectable
  analytes in `logos_compare`.

## Class hierarchy

```
LOGOS_Instruments
  └── HATS_DB_Functions        # DB connection, shared methods
        ├── M4_Instrument      # inst_num=192, scale-value mole fractions
        ├── FE3_Instrument     # inst_num=193, polynomial response inversion
        ├── IE3_Instrument     # inst_num=236
        │     └── CATS_Instrument  # inst_num=239-244 (per site), scale-simple mole fractions
        ├── Perseus_Instrument # inst_id=prs, PR1/PR2 tank facade
        └── BLD1_Instrument    # inst_num=220
```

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

## IE3 ITX port mislabels (fixed 2026-10-11)

- Symptom: an occasional injection whose port is wrong — e.g. a port 5
  (ref) point at air height (~24% high on SF6), or the ref showing up as low
  air. The port is wrong at the source: in the ITX filename
  (`2026smo2780629.5.itx`) and the wave note, so GCwerks and the DB just
  carry it through.
- Cause (`~/IE3_acquisition/ie3.py`, `itx_info()`): the port label was a
  `cp()` readback taken only when a 1 s timer tick fell within ±0.5 s of
  chrom_time 430 s. The tick phase drifts ~0.1 s per injection, so about
  once per 10 h run no tick landed in the window and the file kept the
  previous injection's port.
- Log signature: in `/hats/gc/smo/26/incoming/<day>/ie3_*.log`, a
  `final write` with no `itx_ssv = N` line before it. The mislabelled file
  is the **next** one written; it carries the label of the injection before
  it. The real port is the odd `SSV0 to N` command before that miss.
  The exception is flask sampling (3 remapped to 7), where 7 → 7 is correct.
- Fix: IE3_acquisition commit 8d7e991 labels from the commanded port in
  `ssv_position()`; the 430 s `cp()` is only a check that logs
  `SSV readback … != commanded` on a mismatch. New logs write
  `itx_ssv = N (commanded)` / `itx_ssv check: readback = N`, so the
  missing-line signature no longer applies after that version is running.
- Cleanup: 49 mislabelled analyses (2026-03 to 2026-10-09) tagged 143
  ("Valco valve failure", reject) on all 11 mole-fraction rows each, with a
  comment naming the ITX file and the real port. 12 had already been hand
  tagged. Then `ie3_batch.py -p all -s 2603 -e end -i` and
  `insitu_monthly_means_batch.py ie3 -i`. The recalc is needed because ref
  smoothing drops rejected rows, so air mislabelled as port 5 had pulled the
  smoothed ref.

## IE3 AC-cycle response correction (2026-05-11 on)

- Symptom: from the week of 2026-05-11 (IE3 in a temporary SMO location),
  halocarbon noise rose 2-4x with a positive skew, in the ref tank too.
  Mostly at night.
- Cause: the AC unit next to the GC cycles about every 22 min, with larger
  swings at night. Injections at the warm peak of `temp_top` (room) read
  high, by a compound-dependent amount (H1211 > CFC-113 ~ CCl4 > CFC-11 >
  CFC-12; N2O none). Oven and ECDs hold to ~0.001 C, so they are not the
  cause; loops b/c swing opposite to `temp_top`, leading it by 2-3 min. The
  1 Hz engineering files are `/hats/gc/smo/<yy>/incoming/<day>/eng_*.csv.gz`.
- Correction: `ie3_resp_correction.py` fits, per analyte, a gradient-boosted
  model of the port-5 ref height deviation from `temp_top` and that
  channel's loop temperature (31-min deviations, lags 0-14 min) and writes
  `factor = exp(-pred/100)` to `hats.ng_insitu_resp_corrections`
  (`model='ie3_temp_gbm_v1'`). An analyte is written only if held-out
  (week-blocked) ref noise drops >= 5%; N2O, CHCl3 and H1211 (c) fail. It
  trains on raw heights from the view, so reruns don't compound.
  `IE3_Instrument.load_data()` / `load_cal_week_data()` multiply `height` by
  the factor before ref smoothing (`height_raw`, `resp_corr` kept); DB
  heights are never changed.
- Effect (Jun-Oct air scatter, ppt): CFC-11 (c) 0.48 -> 0.26, CFC-12 (b)
  1.28 -> 0.63, CFC-113 0.33 -> 0.18, CCl4 0.51 -> 0.27; means drop slightly
  (CFC-11 -0.06, CFC-12 b -0.21 ppt). An STP (P/T) correction was tested and
  does not help: loop pressure doesn't move the heights, and the gas-law T
  term adds noise on channel a.
- Daily: `ie3_ingest.py` step 5b runs `ie3_resp_correction.py --new-only -i`
  before `ie3_batch.py`, writing factors only for rows without one, so
  factors behind stored mole fractions never change. A full rerun (no
  `--new-only`) rewrites all factors; follow it with
  `ie3_batch.py -p all -s 2605 -e end -i` and
  `insitu_monthly_means_batch.py ie3 -i`.
- Only for the AC period: on calm Mar-Apr data the model adds 5-10% noise.
  **Set `DEFAULT_END` in `ie3_resp_correction.py` when IE3 moves back.**
- Column heaters lose control on warm days (found 2026-10-12): the Omega
  zones (`Omega1-4` in the eng files, setpoints 110 / 35 / 34 / 190 C; Omega2 =
  channel b column, Omega3 = channel c column) only heat. With `temp_top`
  above ~24 C, Omega3 drifts above its 34 C setpoint: +1.3 C mean, up to
  +7 C, when the room is over 28 C. That happened 8.7% of the time after the
  move and never before it; Omega2 2.8%. CCl4 (the last peak, ~406 s) then
  elutes up to ~15 s early (389-399 s on 2026-06-24/25). Large CCl4 RT
  shifts cluster at 15-17 local on hot days. The ref bracketing absorbs it:
  dropping those injections only takes CCl4 air scatter from 0.356 to
  0.353%, so it is not the main cause of CCl4's remaining noise. The aux EPCs
  are not involved: channel c uses aux5 (main 30 -> 27.21 psi at backflush)
  and aux6 (BF) per `aux_press_chans` in `~/IE3_acquisition/ie3_config.py`,
  and both sit exactly on setpoint during elution. Fix: a cooler room, or
  raise the Omega2/3 setpoints (~40 C, which shifts RTs and needs the
  backflush timing rechecked).
- Also 2026-10-11: 15 restart warm-up analyses (every loop >= 3 C below its
  daily median; Apr 20, May 12/20/23, Sep 17) were tagged 141 on all
  analytes.

## Combined data sets (hats.ng_logos_combined_data)

Python replacement for the Igor "HATS combined" products
(`/aftp/hats/<gas>/combined/HATS_global_*.txt`; Igor code in
github.com/duttong/HATS-Igor-code, `CATS/Global Means.ipf`).

- `logosdata/combined_data_config.yaml` is the roadmap: the programs per gas
  (oldGC, RITS, fECD = OTTO+FE3, CATS, IE3, CCGG, MSD = M1/M3/M4), where
  each is read from, and how it differs from Igor.
- `combined_data_batch.py [gases] [--compare] [--csv DIR] [-i]` builds
  CFC11, CFC12, CFC113, CCl4, SF6 and N2O, compares with the published /aftp
  files, and replaces each gas's rows in `hats.ng_logos_combined_data`
  (site rows plus Global/NH/SH/HN/LN/LS/HS; DDL in `sql/ng_logos_combined_data.sql`).
- Per site, programs are combined with inverse-variance weights and a
  Birge-ratio error (`site_combine`; `igor` restores Igor's 1/se weights and
  mismatch term), then Savitzky-Golay smoothed; band/hemispheric/global means
  reuse `global_means.py` (GML_means semi-hemispheric bands).
- Standard errors (`se_method: overlap`) come from each program piece's
  monthly-mean noise, measured every build from how the programs differ at
  shared site-months (three-cornered hat, `program_noise()`); the batch
  prints it. Gap-filled months get se x sqrt(1 + months to data).
- MLO PFP pairs (M3/M4) are their own calculation stream, `PFP`, combined at
  `mlo`, but are *reported as* MSD (`reports_as: MSD` in the config), as on the
  omi `logos_combined.php` page.
- `ng_logos_combined_data.programs` holds the abbreviations of the contributing
  programs, comma separated (`fECD,CATS,MSD`), in `bit_pos` order from
  `hats.ng_logos_combined_programs` (oldGC, RITS, fECD, CATS, IE3, CCGG, MSD;
  append-only, never renumber). The order of `programs:` in the YAML does not
  affect it; `programs_names()` converts the builder's internal bit strings.
- `combined_data_export.py [gases] [-o DIR] [--compare]` writes text files with
  the published `/aftp/hats/<gas>/combined/*_global_*.txt` columns plus the four
  semi-hemispheric bands (HN, LN, LS, HS; each with `_sd`) between Global and the
  sites (default `~/combined_data`, never `/aftp`), with a new header; Programs is a
  7-digit string derived from the lookup table. Per-gas header metadata (DOI, scale,
  authors, notes) is in each gas's `publish:` block in the config.
- The SQL DDL files live in `sql/`, which is untracked (not in git, not
  deployed). `omi/logos_combined.php` reads `programs` as the abbreviation list.
- oldGC is read from `hats.fecd_oldgc` (see below); CCGG comes from
  `ccgg.flask_data_view`.
- Per-program scale offsets (`offsets_pct`) are applied only where programs
  clearly disagree: CFC113 CATS/OTTO -2.1% (to MSD) and CFC12 RITS +1.7%,
  M1 +0.74%. `combined_data_batch.py --offsets [gas]` estimates all of them
  from the programs' shared site-months (a weighted least-squares chain to
  `offset_reference`, with `offset_breaks` splitting fECD at OTTO -> FE3 and
  MSD at M1 -> M3) for review; the config lists what was left out and why.
- CFC113 uses no ECD data from 2021 (`program_limits`): CFC-113a co-elutes
  on the ECDs and is growing. CATS input is provisional until the cal-tank
  fill-code fixes and recalcs are done.

## oldGC flask data (hats.fecd_oldgc)

The original HATS flask GC-ECD ("oldGC" or FE1, inst_num 251, 1977-1995;
successor OTTO/FE2 started in 1994) survives only as
published monthly means: CFC-11 (pnum 114), CFC-12 (22) and N2O (5) at ALT,
BRW, CGO, MLO, NWR, SMO and SPO, from
`/aftp/hats/{cfcs/cfc11,cfcs/cfc12,n2o}/flasks/OldGC/monthly/{SITE}_{gas}_MM.dat`.
`fecd_oldgc_import.py [-i]` loads them into `hats.fecd_oldgc` (site_num,
inst_num, parameter_num, month, mean, sd, n, and the file's calibration scale; DDL in
`sql/fecd_oldgc.sql`). Upsert on (site_num, parameter_num, month), so reruns are
safe. 2,885 rows, loaded 2026-09-26.

## RITS (pre-CATS in-situ GCs, 1987-2001)

RITS (Radiatively Important Trace Species) ran one in-situ GC per site before
CATS: inst_num 246 BRW, 247 NWR, 248 MLO, 249 SMO, 250 SPO (defined in
`ccgg.inst_description`, ids AGI-011..015 until renamed RITS-01..05).

- Only the published hourly values survive, in
  `/aftp/hats/{gas dir}/insituGCs/RITS/hourly/{site}_{N2O,F12,F11,CCl4,MC}_All.dat`
  (time + mole fraction, no sd, port or channel). They are already on the
  current scales. There is no RITS CFC-113, SF6 or halon data.
- `rits_aftp2db.py` imports them (dry run by default, `--insert` to write):
  one `ng_insitu_analysis` row per sample time on port 1 (the single air
  inlet), one `ng_insitu_mole_fractions` row per gas with `channel=''` and
  `mf_method_num` = the `published` method (5), so no batch recalc touches
  them. It also creates the `analyte_list` rows and the `ng_port_info` Air
  row for each instrument; each also has a Stop row at its last sample.
- `insitu_monthly_means_batch.py rits -i` fills `ng_insitu_monthly_means`. RITS
  never changes, so it only needs rerunning after a re-import.
- logos_compare's "insitu" program includes RITS alongside IE3 and CATS
  (`_query_rits_monthly_mean_data()`, reading the monthly-means table). Where
  two instruments cover the same site-month, their monthly means are averaged
  with equal weight (`_average_instrument_monthly_means()`); RITS publishes no
  uncertainty to weight by.

## CATS ingest pipeline

- `cats_export.py` (in `~/bin/`) — exports GCwerks data to per-molecule CSVs
  in `/hats/gc/cats_results/` (e.g. `brw_N2O.csv`, `brw_F12.csv`)
- `cats_gcwerks2db.py` — merges per-molecule CSVs and loads into
  `ng_insitu_analysis` + `ng_insitu_mole_fractions`; handles CATS channel
  suffixes (q, f, cc); syncs GCwerks flags (F, *, B) as tag 324
- `cats_aftp2db.py` — imports published mole fractions from
  `/aftp/hats/.../insituGCs/CATS/hourly/{site}_{compound}_All.dat` into
  `ng_insitu_mole_fractions.mole_fraction`; requires gcwerks2db to run first
- `cats_ingest.py` — orchestrator: export → gcwerks2db → aftp2db
  → cats_batch (fits + MF). It does not reset cal methods unless given
  `--set-methods` (runs `cats_set_mf_method.py` on the window); instead
  `cats_gcwerks2db.py` sets `mf_method_num` only on insert, from the
  analyte/channel's nearest air row at or before the new row's time (with or
  without a mole fraction, so an analyte left on ref for lack of scale
  assignments stays on ref). Until 2026-11-09 it copied the *latest* row's
  method, so reloads stamped today's method on rows inserted into the past;
  `mf_method_num` also defaults to 1 (ref) in the table, so an insert that
  omits it lands on ref. Short ref runs this left were fixed with
  `sql/cats_short_ref_runs_261109.sql`
- Port layout (all sites): port 2=cal1 (Std), port 4=air1, port 6=cal2 (Ref),
  port 8=air2; cal2 is near-ambient and used as the normalization reference
- Mole fractions: `mf = normalized_resp × coef0` from `hats.scale_assignments`
  keyed on (cal2 serial number, parameter_num)

**IE3 vs. CATS port scheme — do not conflate.** CATS's "cal2 = Ref" naming
above is CATS-specific; IE3 (inst_num=236, standalone, not a per-site CATS
instance) uses its own port layout with a distinct structural "Ref" port:
- Query `hats.ng_port_info WHERE inst_num=236` for live port assignments;
  `hats.ng_port_inlet_types` gives the port_type_num meanings (1=Air,
  2=Ref, 3=Std, 4=Stop, 5=Off).
- IE3's reference tank sits on `IE3_Instrument.STANDARD_PORT_NUM` (port 5,
  port_type_num=2/Ref) — separate from its Std tanks (port_type_num=3,
  currently ports 1 and 9). This is the tank
  `IE3_Instrument.calc_mole_fraction()` resolves via `self.port_config` and
  looks up in `hats.scale_assignments` (see `ref_tank_serial()` /
  `ref_tank_coef0()` in `logosdata/logos_instruments_insitu.py`) — if that
  tank has no `scale_assignments` row, mole fractions come back NaN for
  every parameter on that instrument.
- A tank's fill notes may casually label it "Cal-1"/"Cal-2" for a given
  site/project — that's independent of its structural port_type in
  `ng_port_info`. Always check `ng_port_info`/`ng_port_inlet_types` for the
  actual Ref/Std role rather than trusting a fill-note label or assuming
  the CATS cal1/cal2 convention applies to IE3.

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

## logos_tanks.py / logos_tanks

- Standalone launcher: `logos_tanks [instrument]`
- Valid direct-launch instruments: `m4`, `fe3`, `bld1`, `prs`
- If omitted, the default instrument is read from `~/.logos-tanks.conf` as
  JSON key `default_inst`; if missing, the launcher prompts once and saves it.
- The same config file stores saved tank sets under `sets_by_analyte`.
