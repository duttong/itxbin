# LOGOS web pages (lds): Load page, jobs, PRS, Timeseries

Moved from CLAUDE.md 2026-12-15.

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
- **Shorter analyte lists (2026-12-17):** `analytes =` in logos_data.conf `[instrument.<id>]` cuts the Data view's list
  (`shown_analytes()`), and Timeseries' by compound (`_ts_shown()`); `[instrument.cats.<site>]` wins for one CATS site (SUM:
  empty = all). Read at each init, no restart. Data's Copy Tags to all still reaches the hidden ones; Timeseries' Tags go to
  does not. The desktop and the Load page ignore it.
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
