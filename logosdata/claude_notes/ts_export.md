# logos_data Timeseries tab export buttons

Moved from logosdata/CLAUDE.md 2026-12-15.

## Timeseries tab export buttons (SAVE group)

Instrument-specific; built in `TimeseriesWidget.__init__` and handled by
`_run_mstar_export()` / `_run_fecd_export()`. The M* buttons all share
`_run_mstar_export()`, which takes an `exporter_cls` argument.

| Button (M4) | Exporter | Output |
|---|---|---|
| All Sites and Time | `MstarDataExporter` | one file, per-pair rows, all sites |
| Selected Sites and Time | `MstarDataExporter` | same, checked sites + year range |
| Selected Sites, Times, Monthly Means | `MstarMonthlyExporter` | one file, one row per site per month |
| Global Means | `MstarGlobalMeansExporter` | one file, monthly global/hemispheric means + the background-site means behind them + every other site (PFP pseudo-sites included) |

FE3 gets two fECD buttons (`FecdDataExporter`), which prompt for a directory
and write one file per site.

### Preview ("Plot") buttons

Each export row is `[Export] [Plot] [ⓘ]`. **Plot** opens an
`ExportPreviewFigure` showing exactly what that export would write — built by
`_preview_export()`, which constructs the exporter the same way the export
button does and plots its own `query_data()`, so the preview cannot drift from
the file.

The preview's toolbar carries a **year range**, an **analyte** combo,
**Reload** and **Save**, mirroring the main figure's toolbar.

- The **year range stages** (`_mark_pending()`) and **Reload** applies it.
  Walking the spinboxes otherwise fired one query per step — 12 steps = 12
  queries, seconds each for global means. Reload goes pale yellow while staged.
- An **analyte change reloads immediately**, as in the main figure: it's one
  discrete event rather than a run of them.
- **Ctrl+Shift+Up / Ctrl+Shift+Down** step the analyte, the same sequences the
  main figure uses, so they reload too.
- **`s` or Ctrl+S** saves, and the button reads `Save (s)`. `QKeySequence.Save`
  is the platform's own — Ctrl+S here, since logos_data runs on the Linux host
  even when displayed on a Mac over X11; it becomes Cmd+S only if the app is
  ever run natively on macOS.
- Every shortcut is parented to **`self._fig.canvas`**, so it fires only while
  that figure has focus, never from the Timeseries panel.
- matplotlib binds `s` *and* `ctrl+s` to "save the figure image", so
  `_setup_shortcuts()` detaches its default key handling
  (`mpl_disconnect(manager.key_press_handler_id)`) from preview figures —
  otherwise both dialogs open. That also drops matplotlib's other default keys
  (`g` grid, `l` log, …) in preview windows; the toolbar's floppy-disk button
  still saves a PNG.
- **Note on testing:** a bare-letter `QShortcut` cannot be triggered by
  `QTest.keyClick` under the offscreen platform (Ctrl+S can). That's a test
  harness limit, not a bug — `logos_data.py:6141` uses the same
  `QShortcut(QKeySequence("S"))` for the Processing tab's save.

Overrides go through `from_timeseries_widget(..., analyte=, start_year=,
end_year=)`, so the Timeseries tab's own selection is **left untouched**. An
all-time export has no range to pick, so its spinboxes are omitted
(`start_year is None`).

**Save applies a staged change first** (`_on_save` calls `reload()` when
`_pending`), so it can never write a different selection from the one drawn —
the plot, the footer and the file always agree.

`_preview_export()` takes the sites as a **callable**, not a list, so each
reload re-reads the site checkboxes rather than freezing them at open time.

**Save** calls `TimeseriesWidget.save_exporter()`, the same path the export
button uses, so saving from a preview and pressing Export are identical.
`save_exporter()` dispatches on the exporter's `WRITES_DIRECTORY` class
attribute — False writes one file via `export()`, True prompts for a directory
and calls `export_all()` (fECD only).

`save_exporter(..., parent=)` names the dialogs' owner. **A preview passes its
own window**: a dialog parented to the Timeseries panel hands focus back to the
main window when it closes, which left the figure buried behind it. `_on_save()`
also calls `_raise()` in a `finally` — `raise_()`, `activateWindow()` and
`canvas.setFocus()` — so the figure comes forward and the `s` shortcut keeps
working after a save. The export buttons still parent to the panel, as they
should.

Each exporter describes its own preview through two hooks, keeping the shape
knowledge with the format rather than in the plotting code:

- `preview_series(df)` → `[{label, site, x, y, yerr, marker, …}]`. `site` lets
  the figure colour a series with `build_site_colors()`, matching the main
  timeseries figure; it is None for a series that isn't one site (Global/NH/SH).
  Optional keys: `colour`, `linestyle`, `linewidth`, `markersize`, `zorder`,
  `background` (drawn faint and behind).
- `preview_title()` → the window title and axes title.

The global-means preview draws the background sites faintly with the three
means as lines on top, so the means can be read against the data behind them.
`FecdDataExporter` gained a `query_data()` that concatenates its per-site
frames purely for this — its export still writes one file per site, and the
preview footer says so.

An empty selection warns and opens no window. Adding an export means adding
those two hooks and passing `on_plot=` to `_export_row()`.

`mstar_header.txt` holds the shared GML header for the first three; its
COLUMN DESCRIPTIONS block is a `{columns}` placeholder filled from
`mstar_columns_pairs.txt` or `mstar_columns_monthly.txt`. The standalone
`mstar-export.py` reads the same pair of files — update both readers if the
placeholder changes.

### Standard-deviation floor (`apply_sd_floor`)

Shared by the **monthly-means** and **global-means** exports, so a site-month's
sd reads the same in both (verified: 3,844/3,844 identical for HFC-134a).

A month of one or two flask pairs reports `STDDEV` near zero whenever those
pairs happen to agree — an artefact of sample size, not a tightly constrained
month. Median sd scales straight with n (n=2 → 0.198, n=3 → 0.285, n=4 → 0.395,
n=5 → 0.538), which is the tell.

- **Floor = mean of the usable monthly sds over the trailing 12 months** (the
  month itself plus the 11 before it), per site. `SD_FLOOR_WINDOW`/
  `SD_FLOOR_MIN_MONTHS` in `data_export.py`.
- **Only months with n ≤ 2 are floored** (`SD_FLOOR_MAX_N`). Tested, not
  assumed: at n=2 a month's sd barely predicts the next month's (lag-1
  correlation of log sd 0.20–0.41 across analytes) — it's sampling noise. At
  n ≥ 3 it does (0.32–0.73), so flooring would discard real information. It
  would also bias the record upward, since a floor raises and never lowers:
  flooring every month inflates the mean sd **21–33%** across analytes, versus
  **5–12%** confined to thin months. An earlier revision floored everything;
  55% of what it moved was n ≥ 3.
- **Averaging spreads, not recomputing an sd across the window**, is what keeps
  it trend-free. A recomputed 12-month sd is ~1.5 ppt for HFC-134a purely
  because the gas rises ~5 ppt/yr, and would raise 100% of months. The mean of
  spreads gives HFC-134a (+4.57/yr) 0.365 and CFC-11 (−1.72/yr) 0.358 — opposite
  trends, same floor. It tracks the measurement, not the signal.
- **Mean, not median** (user's choice). Mean sits above median on a right-skewed
  sd distribution, so the floor is slightly conservative: raises ~61% of months,
  median 1.11×, p75 1.79×, with 5.7% above 5× (the near-zero ones).
- **Single-pair months are excluded from the window average** — a lone pair has
  no spread, and counting its zero would drag the floor toward zero, defeating
  the point. They still *receive* the floor, which is the only sd available to
  them. Months with no data keep NaN; a window under `SD_FLOOR_MIN_MONTHS`
  yields no floor and the measured value passes through untouched.
- The rolling window is **calendar-based**: each site is reindexed to continuous
  months internally so a gap costs a month rather than being skipped. Rows are
  never added — the result carries exactly the input's rows.
- **Watch the NaN-floor case.** `sd.where(sd >= floor, floor)` looks right but
  silently NaNs the measurement when the floor is NaN, since any comparison with
  NaN is False. It is written `sd.where(~(sd < floor), floor)` for that reason.
- Effect on the global product: the mean is **unchanged** (verified — the floor
  writes only `sd`/`sd_floor`, leaving `mf` and `n` identical on key). Against an
  unfloored `Global_sd` median of 0.233, flooring n ≤ 2 gives 0.239 and flooring
  everything gave 0.282. The global path no longer uses the old
  `AVG(pair_stdv)` fallback for n=1.
- A caution when comparing rules: `apply_sd_floor` sorts by site, so positional
  comparisons of the in/out frames misalign. Merge on `(site, date)`.

### PFP pseudo-sites in the M* exports

PFP (programmable flask package) samples are a **different kind of flask**: they
carry a `ccgg_event_num` instead of a `pair_id_num`. `ng_pair_avg_view` admits
them through the `ccgg_event_num > 0` branch of its `WHERE` clause — they are
*not* missing from the view, contrary to what older comments said — but files
them under the **base site**, so raw `MLO` rows blend programmatic HatsFlask
pairs with PFP pairs.

The view exposes no `run_type_num`, so the pseudo-site the Timeseries plot shows
(`TimeseriesWidget.query_data()` relabels `run_type_num = 5`) cannot be rebuilt
the same way in the exporters. `_site_label_sql()` in `data_export.py` keys off
`pair_id_num = 0` instead. That is sound rather than empirical: the view only
admits a row when `pair_id_num > 0 OR ccgg_event_num > 0`, so `pair_id_num = 0`
*inside the view* necessarily means a CCGG event flask.

- Scoped to `_PFP_SITES = {'MLO_PFP': 'MLO', 'MKO_PFP': 'MKO'}` — only MLO and
  MKO carry such rows, on M3/M4 only. OTTO/FE3 have none, so the fECD exporter
  is unaffected.
- All three M* exports split them. `_base_sites()` expands pseudo-sites to the
  base site for the `WHERE`, then a subquery filters on the relabelled
  `export_site` (MySQL can't reference a SELECT alias from `WHERE`).
- The split is **conservative**: relabelling only. Verified row-for-row —
  `mlo` 1903 → `mlo` 1243 + `mlo_pfp` 660, `mko` 467 → `mko_pfp` 467, all 18
  other sites byte-identical, 16177 rows in and out.
- MKO is 100% PFP, which is why `MSTAR_EXPORT_EXCLUDE` holds `MKO_PFP`; after
  the split plain `MKO` has no rows at all.

**Why it matters:** PFP runs ~0.45 ppt below programmatic flask at MLO (median
−0.50, sd 0.74 for HFC-134a) and outnumbers it ~3:1, so a blended monthly mean
is pulled toward PFP. Splitting shifts the global mean by −0.077 ppt on average
(max 0.21, 0.06% of signal) and moves agreement with the published GML product
slightly *closer* (HFC-134a 0.021 → 0.015 ppt).

**History:** PFPs were deployed at MLO in 2021 and became the only sampling
there after the Nov 2022 Mauna Loa eruption cut power and access to the
observatory — no programmatic flask analyses at all in 2023–2024. They resumed
in 2025, so the two programmes run concurrently again.

**Open question:** a pseudo-site inherits its base site's latitude, so during
the concurrent stretches (2021–22, 2025 onward) the MLO location contributes two
weighted values to the LN band. Whether to instead prefer the flask value and
drop `mlo_pfp` where both exist is undecided — see the note in
`gml_global_means_config.yaml`. Nothing implements it yet.

### Global Means export

The math follows <https://github.com/duttong/GML_means>
(`gml_annualmeans.py`'s `semi_hemispheric_means`), but runs off
`ng_pair_avg_view` instead of the published GML website files and stops at
monthly resolution:

- Sites are bucketed into `HN / LN / LS / HS` at ±`phi` (30°) and averaged with
  `cos(lat)` weights; `Global` is the unweighted mean of the four bands, NaN
  unless all four are present that month.
- `weight_lat_overrides` move SPO to −66 (and PSA to −80 for the gases listed
  in `gas_weight_lat_overrides`) **for the weights only** — Steve's method.
  The data and `gmd.site` are untouched.
- `_sd` columns propagate the site standard deviations through the same
  weights (`var = Σ (wᵢ/Σw)² sdᵢ²`), which GML_means does not report. A site
  month whose own sd is unknown contributes 0.
- A site's monthly sd is the spread of its pair means, falling back to the
  single pair's own `pair_stdv` when `n = 1` (a one-pair month has no spread).
- **Two weighting methods** (`weighting_method` in the config, `bins` or
  `latitude`). A gas with an entry in `gas_bins` (CH3Br, CH3Cl, CH3CCl3, from
  Montzka's own method) uses **bins** while the method is `bins`: three hand-chosen
  bins per hemisphere, a bin being the *unweighted* mean of its sites with data
  that month, a hemisphere the weighted mean of its bins with fixed weights (not
  required to sum to 1), Global = (NH + SH)/2. `mlo_pfp` sits in the MLO bin so MLO
  is not counted twice. Every other gas, and every gas under `latitude`, uses the
  four cos(lat) bands above. Output columns for a bin gas are `NHtrop`... in place
  of `HN/LN/LS/HS` (`mean_labels` on the calculator and exporter carry the
  names). A hemisphere is blank unless all its bins have data; interior site gaps
  are still gap-filled first. While a gas is on bins its site list is the union of
  its bins' sites, not `gas_background_overrides`. The header text for each method
  comes from `global_means_method_*` / `global_means_columns_*` in the yaml.
  `global_means_compare.py GAS...` (itxbin root) builds A latitude with the
  config sites, B latitude with the bin sites and C bins, so B-A is the site
  choice and C-B the weighting; `--plot DIR` writes a figure.
  Measured (1991-2026, Global, C-A): CH3Br -0.03 ppt mean, CH3CCl3 +0.05,
  CH3Cl **-3.2 ppt** (NH -6.5, ~0.6%): probably the cos(lat) HN band being dominated by NWR,
  LEF and HFM (enhanced sites), which his bins cap at 0.25 (not verified).
- **"Edit Global Means Config" button** (SAVE group, M4) opens
  `GlobalMeansConfigDialog`, a plain-text editor on the live yaml. Save is gated
  by `validate_config_text()`: it must parse (`_StrictLoader` rejects duplicate
  keys, which YAML would otherwise merge silently -- a bin renamed onto another
  deletes it), build a calculator for every gas under both methods, and keep the
  header blocks. The exporter re-reads the file each time, so an edit applies
  to the next export. The deployed copy is a git checkout, so the `deploy` shell
  function (`~/.bashrc`) commits a dirty yaml, `pull --rebase`s and pushes, and
  aborts the rebase with a message on conflict. The file must be writable by
  whoever runs logos_data (it is `-rw-r--r-- gdutton` on `/hats/gc/itxbin`).
- Interior gaps in a site's monthly series are filled when
  `interpolate_site_gaps` is on; those months carry `n = 0`. Leading/trailing
  gaps are never extrapolated.
- **`interpolation_method` (`seasonal`)** fits additive Holt–Winters per site —
  level, trend, 12-month seasonal term (`statsmodels ExponentialSmoothing`) — and
  takes the model value *only* where an observation is missing; observed months
  are never replaced. This is what the GML_means loader uses for MSD gases (only
  its `oldgc` program uses linear). Falls back to linear for a series under
  `MIN_SEASONAL_POINTS` (24, two cycles) or a fit that won't converge. `sd` is
  always time-interpolated, never modelled — a seasonal cycle in the mole
  fraction says nothing about a month's pair scatter. Costs ~3s vs ~1s per
  export. Set to `linear` to revert without code changes.
- **`max_interpolation_months` (3) caps the bridge.** A longer run of missing
  months is left empty rather than straight-lined, all-or-nothing per run — note
  pandas' own `limit` would instead fill the first N months of a longer gap.
  Without the cap, MLO's 33-month eruption outage (2022-12 → 2025-08) was filled
  with a linear ramp biased up to 3.4 ppt above the real co-located `mlo_pfp`
  measurement, and then weighted in LN *alongside* it — double-counting MLO with
  one value fabricated. Capping costs nothing in coverage (Global still 382/391
  months for HFC-134a) because the surrogate covers the outage. Every run the cap
  suppresses is long: 5, 6, 7, 13, 16, 25, 33, 42 months; short operational gaps
  are unaffected.
- Note `MstarMonthlyExporter` does **not** interpolate — its gaps are written as
  `nan` with `n = 0`. Only the global-means path fills.
- **Divergence from upstream:** the seasonal fit is now ported, so the only
  remaining difference is that GML_means fills arbitrarily long gaps while the cap
  here refuses them. Agreement with the published product across the three
  configurations (mean |diff|, ppt):

  | analyte | linear, uncapped | linear + cap | seasonal + cap |
  |---|---|---|---|
  | HFC-134a | 0.015 | 0.018 | 0.017 |
  | HCFC-22 | 0.046 | 0.061 | 0.052 |
  | CH3Br | 0.027 | 0.030 | 0.027 |
  | CFC-11 | 0.437 | 0.442 | 0.423 |
  | HFC-152a | 0.035 | 0.072 | 0.071 |

  The seasonal fit recovers most of what the cap cost; HFC-152a's residual is the
  cap refusing long holes (kum has a 42-month gap), which no method choice
  recovers. Neither change touches the mlo/mlo_pfp double-weighting, which
  upstream has too and which remains the open question above.
- Seasonal vs linear changes filled site-months by mean 0.006 ppt (max 2.07 where
  a chord cut across a seasonal turn) and the global mean by mean 0.007 ppt
  (max 0.18). Coverage is identical either way.
- **The site checkboxes are ignored** — the site list comes from
  `background_sites` / `gas_background_overrides` in the yaml, so the file
  always contains every site feeding the means. `ush` is in that list but has
  no M* data; it's dropped and named in the file header. (`mlo_pfp` also used
  to be dropped, until the PFP split above gave it its own rows.)
- **Every other site is written too.** `from_timeseries_widget(sites=...)`
  (the button passes `sites_by_lat` minus `MSTAR_EXPORT_EXCLUDE`, so BLD is out
  and `MLO_PFP`/`MKO_PFP` are in) becomes `extra_sites`: `<site>`, `<site>_sd`,
  `<site>_n` columns after the background sites. They go through the same
  `query_site_months()` (PFP relabel + sd floor) but never `prepare()`, so they
  take no part in a mean, are not gap-filled (a missing month is `nan`, n = 0)
  and need no latitude. `self.sites` stays the background list; `extra_sites`
  drops any site already in it. The header's `{additional_sites}` line names
  them and is dropped when there are none.
- **Header SAMPLING SITES table** (`{site_table}`, `_site_table()` /
  `site_info()`): every site written, in column order (background, then
  additional), with lat / lon / elevation / role / name from `gmd.site`. A PFP
  pseudo-site shows its base site's row named "(PFP)". Under the latitude method
  a background site whose weighting latitude was moved (SPO 66S; PSA 80S for the
  listed gases) says `weighted as 66S`; none is shown under bins. A site with
  no `gmd.site` row prints `not in gmd.site`.
- Config keys use GML gas names (`HFC134a`); analytes are display names
  (`HFC-134a`). `GlobalMeansConfig.gas_key()` matches by stripping hyphens,
  with `analyte_aliases` for the rest (`PCE` → `C2Cl4`).
- Verified against the published `GML_jul_annual_means.csv` by rolling the
  monthly output up to calendar-year means: MSD-sourced gases agree to
  0.03–0.8%. Gases in `combined_source_gases` (CFC11/12/113, CCl4, SF6) are
  published from blended fECD+MSD data, so an M*-only file won't match them
  exactly — the header says so.
