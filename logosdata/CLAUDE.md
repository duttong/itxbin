# CLAUDE.md — logosdata package

This package contains the logos_data GUI application and all supporting
modules. See the parent `itxbin/CLAUDE.md` for database tables, instrument
numbers, and compound parameter numbers.

## Launching

Use the `logos_data` script in the itxbin root (not `logos_data.py`):

```bash
logos_data fe3
logos_data ie3 --site smo
logos_data            # reads preferred_instrument from ~/.logos_data_user.conf
```

Requires a display: connect with `ssh -Y` or set `$DISPLAY`.

## Configuration files

### logos_data.conf (author-managed)
Lives in this directory alongside the code. Controls per-instrument UI:

| Key | Type | Effect |
|---|---|---|
| `tabs` | comma list | Which tabs are visible (`processing, timeseries, tanks, figures`; `ai` remains supported but disabled) |
| `default_analyte` | string | Analyte selected on startup |
| `csv_export` | bool | Show "Save run to .csv" button on Processing tab |
| `change_run_type` | bool | Show "Change Run Type" control on Processing tab |

Edit this file to change UI behaviour for all users. Do not use it for
personal preferences.

### ~/.logos_data_user.conf (user-managed)
Created automatically on first run if absent. Currently supports:

```ini
[user]
preferred_instrument = fe3
```

## Tab structure (MainWindow)

Tabs are built conditionally from `logos_data.conf`. The configured tabs:

1. **Processing** — always present; date range, run/analyte selection, plotting
2. **Timeseries** — `TimeseriesWidget`; long-term mole fraction trends
3. **Tanks** — `TanksWidget`; reference tank history
4. **Figures** — `FiguresWidget`; custom instrument plots. Shares the date
   range and run selector with Processing; M4 offers Thermocouples.

**LOGOS AI** (`LOGOSAITab`, backed by `LOGOSChatAgent`) is preserved in source
but disabled by all instrument configs.

`self.timeseries_tab`, `self.tanks_tab`, `self.figures_tab`, and `self.logos_ai_tab` are `None`
when their tab is disabled — guard before use.

Processing, Timeseries and Tanks pages sit in a `QScrollArea` (`_scrolled()`
in `init_ui`). A tab widget is as tall as its tallest page (~900 px), so on a
laptop screen Qt crushed the Processing combos to slivers; now a short page
scrolls. So `tabs.currentWidget()` is the scroll area: unwrap it with
`.widget()` before comparing to a page (`_on_tab_changed` does).

## Key MainWindow state

- `self.instrument` — Instrument instance (M4_Instrument, etc.)
- `self._inst_cfg` — `configparser.SectionProxy` for the current instrument
- `self.run` — `pd.DataFrame` for the currently loaded run (one pnum at a time)
- `self.current_pnum` / `self.current_channel` — active analyte
- `self.current_run_time` — selected run timestamp
- `self.madechanges` — dirty flag; cleared on save

`self.run` carries several computed columns beyond the DB view columns:

| Column | Type | Set by |
|---|---|---|
| `rejected` | int 0/1 | view + `_sync_rejected_state()` |
| `auto_rejected` | bool | `_update_auto_rejected()` |
| `has_info_tag` | bool | `_update_info_tagged()` |

Pending "copy to all analytes" state is **not** stored in `self.run` (a reload
would wipe it). It lives in two MainWindow dicts keyed by `analysis_num`:
`self._pending_tag_adds` / `self._pending_tag_removes`, each mapping
`analysis_num -> set(tag_nums)` of tags (reject **and** info) applied/removed
this session (recorded by `_record_pending_tag()`; multiple tags per injection
supported). A single-analyte Save clears both dicts — saved tags are final for
that analyte and can no longer be copied to the others.

## Save workflow

Save (`s` key or Save button) calls `upsert_mole_fractions(self.run)`.
Mole fractions must be recomputed before saving. For M4 CFC-113/113a,
run `m4_batch.py -p 32 -i` after any GUI edits for authoritative values.
IE3 calibration weeks save differently — see Update Method / Update MF /
Revert below, not this Save button.

## Tagging model (logos_data.py)

### Module-level tag constants

```python
_TAG_LAYOUT       # list of (section, [(letter, desc, r_tag, i_tag), ...])
_INFO_TAG_NUMS    # frozenset of all i_tag values from _TAG_LAYOUT (non-zero)
_INFO_TAG_DESCRIPTIONS  # {i_tag: desc} — same description as paired R tag
_USER_REMOVABLE_AUTO_TAGS  # frozenset — auto tags the user may manually remove
                           # currently {316} (M4 first-reference-run)
```

### MultiTagPanel

Floating panel showing R (reject) and I (informational) checkboxes for each
tag in `_TAG_LAYOUT`, grouped into Sampling, Measurement, and Automatic
sections. Opened via the **Multi-Tag** button or the `G` key cycle.

- **R-only rows** — an entry with `i_tag = 0` gets no I checkbox. Besides the
  auto tags, Measurement Issues has one: **T "Analytical methods test"** (tag
  299, `ccgg.tag_view` name "Sample measured as part of an analytical methods
  test, not used in data analysis"; reject). It is distinct from the Sampling
  T row (16/189), which is a *collection* methods test. Every R tag in the
  Sampling and Measurement sections also appears in the Processing tab's tag
  combobox, which is built from `_TAG_LAYOUT`.
- **Full tag text** — the panel's descriptions are short labels. Hovering
  over the letter or description shows the full `ccgg.tag_view` name of the
  row's R and I tags (`R 168: …` / `I 223: …`), and right-clicking a row opens
  the same text in a copyable dialog (`_show_full_tag_text`). Names come from
  `TagCRUDMixin._fetch_tag_names()`, one query cached for the process; a tag
  missing from the view falls back to the short label (tag 401 has no
  `tag_view` row).
- **Auto tags** — checkboxes are read-only; state reflects DB but cannot be
  changed by the user.
- **`_USER_REMOVABLE_AUTO_TAGS`** — exception: the R checkbox is enabled only
  when the tag is already applied to *all* selected points (remove-only).
  Tag 316: removing it writes a row to `hats.ng_mole_fraction_tag_override`
  (`_OVERRIDE_REMEMBERED_AUTO_TAGS` in `logos_tagging.py`), which
  `flag_first_reference_run()` checks, so the batch loader won't reapply it;
  re-applying the tag deletes the row.
- **Save/Update Comment** button is disabled unless the selected point(s)
  carry at least one tag.
- **Selection gestures**: plain click selects one point; dragging a box
  selects a region (both replace the selection). Region select is **always
  active while the panel is open** — there is no Select Region toggle; the
  RectangleSelector is (re)built on panel open and after every `gc_plot`,
  keyed on panel visibility. **SHIFT+click** toggles a point in/out of the
  current selection; **SHIFT+drag** adds the box contents (union, never
  removes). SHIFT+click on empty space is a no-op (a plain empty-space click
  clears the selection). All shift paths funnel through
  `MainWindow._apply_multi_tag_selection()`, which dedupes, drops stale index
  labels, and re-highlights. SHIFT detection uses Qt keyboard modifiers
  (`_shift_held()`), not matplotlib key events (canvas focus is unreliable);
  the RectangleSelector is built with `state_modifier_keys=dict(square='')`
  to unbind matplotlib's default shift→square-box behavior.
- **Toolbar coexistence**: Pan/Zoom are no longer disabled by the tagging
  modes. An engaged nav tool holds the canvas widgetlock (selectors go
  dormant automatically), `_on_pick_point_inner` returns early while
  `toolbar.mode` is set, and `_on_click_tooltip` already guards likewise —
  so drags pan/zoom while a tool is engaged and go back to selecting when
  it's toggled off. `FastNavigationToolbar` wraps `canvas.set_cursor` to
  keep the tagging crosshair (the base toolbar resets to a pointer on every
  mouse move) and restores it in its `pan()`/`zoom()` overrides.

### Copy Tags to all Analytes

Tag clicks (MultiTagPanel checkboxes or G-mode `_toggle_flags`, reject and
info alike) write the tag to the DB for the **current analyte only** and
record the change in `_pending_tag_adds` / `_pending_tag_removes`. The
**Copy Tags to all Analytes** button (and the plot-legend "Save flags to all
gases" button) call `update_all_analytes()`, which:

1. Propagates pending adds **and removals** to every analyte's mole-fraction
   rows sharing each `analysis_num`, via
   `instrument.update_flags_all_analytes(adds, removes)` (core version for
   M4/FE3/BLD1; insitu override for IE3/CATS tables). Only injections present
   in the currently loaded window are propagated — pending entries from runs
   the user navigated away from are dropped with a console note, so tags are
   never copied without the matching recalc.
2. Reloads every analyte for the current window, recalculates mole fractions
   (fresh smoothing/normalization now excludes newly rejected points), and
   upserts `ng_mole_fractions` + `calibrations`.
3. Clears the pending dicts.

**Save vs. Copy-to-all are mutually exclusive intents**: a single-analyte
Save (`S` key, Save legend button, IE3 "Update Method") finalizes the tags
for that analyte and clears the pending dicts, so a later copy-to-all cannot
accidentally drag previously saved tags along. Use Copy-to-all *instead of*
Save when tags should reach every analyte (it saves all analytes itself,
including the current one). Pending state does survive analyte/run switching
— only Save and copy-to-all clear it.

### Informational tag overlay

"Show Info Tags" checkbox (Processing tab, below "Hide Rejected Data"):

- `_update_info_tagged()` populates `run['has_info_tag']` by querying the
  tag table for any `tag_num` in `_INFO_TAG_NUMS`.
  - **M4/FE3/BLD1**: uses `ng_mole_fraction_num` directly from the DataFrame.
  - **IE3**: uses `mf_num` (added to `ng_insitu_data_view` 2026-05-08); falls
    back to `analysis_num + parameter_num + channel` join if `mf_num` is absent.
- Called on initial data load and whenever the checkbox is toggled on.
- Plot overlay: hollow purple diamond (`marker='D'`, `edgecolors='mediumpurple'`,
  `facecolors='none'`), `zorder=3` — above normal markers, below rejection
  overlays.
- Tooltip shows **Info Tag: \<description\>** for informational tags using
  `_INFO_TAG_DESCRIPTIONS` (does not require the tag to be in `ccgg.tag_view`).

### Rejection overlay markers

Drawn in `_gc_plot_impl` when "Hide Rejected Data" is unchecked:

| Condition | Marker |
|---|---|
| Manual reject | Hollow circle, port-color edge, `zorder=4` |
| Auto-only reject | Hollow circle + `x` overlay, port-color edge, `zorder=5` |
| Informational tag | Hollow purple diamond, `zorder=3` |

`auto_rejected` is True when all of a point's reject tags are in
`AUTO_TAG_NUMS = {316, 26, 25, 2, 32, 324}`.

### Port legend toggle (declutter)

Clicking a port entry in the right-side sample legend (the marker or its
text) hides/shows all of that port's data in the GC plot — main scatter,
rejection overlays, and info-tag overlays together — like a per-port version
of "Hide Rejected Data". Used to uncover a point obscured by other ports.

- State lives in `self._hidden_ports` (a set of `port_idx`), honored by
  `_gc_plot_impl` when drawing. The plot fully rebuilds each `gc_plot()`, so
  this persistent set — not matplotlib `set_visible` — is what survives redraws.
- Hidden ports stay in the legend, dimmed (`alpha=0.35`), so they can be
  toggled back on. Their mean/std/count stats are still computed from full
  data (hiding is purely visual; it does not change other ports' stats).
- `_gc_plot_impl` builds `label_to_port` while making the legend handles;
  after `ax.legend()` it maps each legend Text + handle artist to its port in
  `self._port_legend_artists` and marks them pickable. `_on_legend_pick`
  checks that dict first (before its `Text`-only guard, since handle markers
  are `Line2D`), toggles `_hidden_ports`, preserves the current x/y view via
  `_pending_xlim/ylim`, and redraws.
- `_hidden_ports` is reset in `load_selected_run()` (fresh per loaded run) and
  pruned to `ports_in_run` on each draw. `_port_legend_artists` is cleared in
  `clear_plot()` and at the top of `calibration_plot()` so stale artist refs
  can't match a pick on a non-GC plot.

## Hide Panel (`w`)

The plot toolbar's leftmost button, **◀ Hide Panel** (shortcut `w`), hides
`left_container` (tabs and Processing controls) so the plot fills the window.
`_on_left_pane_toggled()` only allows hiding on the Processing tab, then
redraws via `_redraw_gc_plot_keep_view()` so the legend margin re-fits the new
width. The window-level QShortcuts (r/t/m, d, a, g, s, Ctrl+Shift+arrows) keep
working while the pane is hidden.

## "Additional" data panel (GC plot)

The plot toolbar (next to Chrom View) has an **Additional:** combo box. Picking a
column draws a small panel (1:4 height, `sharex`) above the Response/Ratio/Mole
Fraction plot showing that per-injection value in port colors (rejected points
hollow, or hidden with "Hide Rejected Data"; hidden legend ports hide too).

- Options come from the instrument's `ADDITIONAL_DATA_COLUMNS` class attribute
  (empty in `LOGOS_Instruments` → combo not shown). M4 sets it to the
  `ng_data_processing_view` engineering columns (`init_p`, `net_pressure`,
  `cryocount`, `pfp_press1`, ...), which `load_data`'s `SELECT *` already loads.
  Perseus (PRS) sets it to the names of `ANCILLARY_NUMS`, `hats.ancillary_data`
  values (keyed `(analysis_num, ancillary_num)`, names in `hats.ancillary_def`,
  written by `pr1_gcwerks2db.py`) that `load_data()` pivots on (`_add_ancillary()`,
  -999.99 = NaN), plus `baseline_start`/`baseline_end` (`RAW_LEVEL_COLUMNS`):
  the shown compound's `hats.raw_data.start_level`/`end_level`, as DataQC's
  `prs_fetch_plot_data` (ancillary 31/32 are one compound's levels, PR1
  2025-01..10 only; not read). The web Data view's "Additional (d)" menu reads
  the same list and greys choices with no non-zero value in the span shown.
  Add it to another instrument to enable it there. Columns missing from
  `self.run` are ignored.
- The main axes is created first so `self.figure.axes[0]` is still the main
  plot, and `figure.sca(ax)` keeps `gca()` on it (tagging, tooltips, highlights
  and y-lock depend on this). With the panel on, the title and sub_info banner
  move onto the panel.
- `_adjust_layout_for_legend()` widens the left margin when y tick labels would
  clip, and lines up the two y-labels.
- Keyboard: `d` steps to the next variable and `Shift+D` to the previous one,
  wrapping through "None" (panel off). Set up by
  `_setup_additional_data_shortcuts()` only when the combo has choices. (`a` is
  already the autoscale cycle.)
- The panel is display-only: no tagging or selection. Its scatters use
  `picker=False`, both RectangleSelectors attach to `axes[0]` only, and
  `_on_click_tooltip` ignores clicks in `self._ax_additional` so they can't
  clear a Multi-Tag selection.

## Timeseries figure datasets (M4)

The Mole Fractions figure's dataset legend toggles these. M4 (inst_num=192)
only runs from **2022**; M1 covers 1991-2009 and M3 2009-2023, so anything
M4-only shows the last four years of a 32-year record.

| Dataset | Source | Coverage |
|---|---|---|
| All samples | `ng_data_processing_view` (M4 injections) **+** `query_mstar_pair_data()` (M1/M3 pair means) | **1991-2026** |
| Flask mean | `build_datasets()` (M4 injections averaged per flask) **+** `query_mstar_flask_data()` (M1/M3 rows, already flask means) | **1991-2026** |
| Pair mean | `ng_data_processing_view`, inst_num=192 | M4 only |
| 10-day mean / Monthly mean | `MSTAR_PAIR_AVG_SQL` via `_binned_inst_filter()` | **M1+M3+M4** |

**Two-flask rule (Montzka):** an M* pair mean needs at least two distinct
flasks with a value. `ng_pair_avg_view` drops rejected rows *before* grouping,
so a pair whose partner is rejected (or has a NULL value) still appears there as
a one-flask "pair" -- and its `n` counts analyses, not flasks, so `n` can't
catch it. The view is left as is; every M* consumer (Pair mean, 10-day/monthly
means, M1/M3 pair points, logos_compare M*, the three M* exporters,
`mstar-export.py`, combined_data MSD/PFP) reads `MSTAR_PAIR_AVG_SQL` from
`mstar_pairs.py` instead: the view's grouping and columns plus the two-flask
`HAVING`, same speed. `build_datasets()` applies the same rule in pandas for
M4. FE3/OTTO still use the view unchanged.

**`All samples` spans the whole M-system**: M4 injections from 2022, M1/M3
pair means before that. M1/M3 have no per-injection rows: each `ng_mole_fractions`
row is one flask's mean on one analysis date, imported from Montzka's cmpdfile
`PPT` column (the workbook's `AVE` pair mean is never stored). Those flask means
are drawn under `Flask mean` (`query_mstar_flask_data()`, merged in
`_build_plot()`; unrejected run_type 1 rows with a pair id, reruns averaged,
sample s.d.). The
two halves are drawn with different markers (`o` vs `P`, the M* half dimmed to
0.75 brightness) because the granularity genuinely changes, but they share the
`_dataset_label` so **one legend click clears the entire raw record** — which is
the point, when you want to read the binned means. `_draw_mstar_artists()`
appends into the existing `All samples` handle list via `setdefault().extend()`.

There was briefly a separate `M* pair` legend entry. It meant toggling off
`All samples` still left the pre-2022 scatter on the plot, which is not what
anyone wants. Note M* pair means are conceptually closer to `Pair mean` than to
`All samples`; they sit here so one click clears the pre-2022 scatter, not
because they are per-injection.

- `_binned_inst_filter()` returns `inst_id IN ('M1','M3','M4')` for M4 and
  `inst_num = %s` for everything else, so the binned aggregates pool the whole
  M-system and match what the Export M* Data buttons write. FE3/IE3/CATS are
  unaffected.
- There used to be separate `Mstar 10-day mean` / `Mstar monthly mean` datasets
  (M1/M3 only) alongside M4-only `10-day mean` / `Monthly mean`. Toggling
  "Monthly mean" then showed nothing before 2022, which reads as a bug. They
  were merged; the two M*-only queries were deleted.
- Pooling M3 and M4 is safe: compared like for like (same site, same month) they
  agree to **-0.02 ppt mean, sd 0.37** over their 2022-2023 overlap. A naive
  pooled-across-sites comparison suggests a -7.6 ppt step, but that is a
  site-mix artifact -- early M4 has 1-4 pairs/month from different sites than
  M3's 13-22.
- Only 3 site-months have both M3 and M4 for a given analyte, so merging changes
  almost nothing structurally (1489 rows across the two old datasets -> 1486
  pooled). Four more site-months overlap M1/M3, but those were already pooled.
- M1/M3 have no per-injection rows (only flask means, with date-only
  `analysis_time` and no `run_time`), which is why the Relative Stddev figure
  and right-click navigation don't work for them.

## Timeseries figure analyte list and "(P)"

The Mole Fractions figure's analyte combo (`_figure_analyte_names()`) lists
every channel from `instrument.analytes`, plus a `"<compound> (P)"` entry for
each compound on more than one channel when the instrument keeps
`hats.ng_preferred_channel` rows (FE3, IE3, CATS). It is sorted by compound,
then channel, with `(P)` last, e.g. `CFC12 (a)`, `CFC12 (c)`, `CFC12 (f)`,
`CFC12 (P)`.

- `(P)` follows `ng_preferred_channel` date by date, the same record the
  Timeseries tab's plain name gives for IE3/CATS. It works for FE3 too, even
  though FE3's tab lists channels rather than forcing preferred ones.
- `TimeseriesWidget._channel_selection()` is the one place that turns a name
  into `(channel, use_preferred_channel)`, and `_resolve_pnum()` maps `(P)` to
  the compound's pnum. Every figure query goes through them, including the
  OTTO ones. No real channel is named `P` (`PREFERRED_CHANNEL`).
- A figure opened from a plain tab name lands on `(P)`.
- Preferred plots carry each point's channel in `_meta["channels"]`, so
  right-click opens the Processing tab on the channel that point was measured on.
- The Relative Stddev figure is unchanged. Its query ignores channel.

## Pale-yellow "staged or running" cue

`_PENDING_STYLE` / `set_button_pending()` in `logos_timeseries.py` are the one
definition of the `#f6e7a1` pale yellow, used wherever a button's action has
been asked for but not yet applied, or is running. A test asserts the literal
appears exactly once, so it stays that way.

- `_set_button_loading_state()` uses it for "Loading..." states. Its
  `loading_text` argument keeps the label where a button is too narrow for
  anything longer — the **Plot** buttons pass `loading_text="Plot"` and just
  change colour, restored in a `finally` so a failed preview can't strand them.
- `TimeseriesFigure._on_year_changed()` marks **Reload** when the year range is
  staged, since nothing re-queries there and the plot would otherwise disagree
  with the spinboxes silently. `_on_reload_clicked()` clears it via the loading
  state's own reset.
- `ExportPreviewFigure._mark_pending()` / `_clear_pending()` do the same for the
  preview window.

## Timeseries tab export buttons (SAVE group)

See `logosdata/claude_notes/ts_export.md` (export formats, columns, per-instrument rules); read it before changing an export.

## IE3 Calibration view (`_ie3_cal_plot`)

Shown when the Calibration radio is selected and the loaded run is a weekly
cal week (`current_run_time` contains `'(Cal)'`). Plots normalized_resp
(weekly mean) vs. assigned mole fraction for the cal2/ref/cal1 tanks, the fit
line for the selected method, and the fit's predicted value at the ref
tank's response (crimson diamond).

- **Assigned-value error bars**: y-error bars on the cal2/ref/cal1 points use
  `unc_c0` from `hats.scale_assignments_view` (`_ie3_tank_unc()` for cal
  tanks, `ref_tank_unc_c0()` for the ref tank).
- **Predicted-point error bar**: the diamond's y-error bar comes from
  `_ie3_ref_pred_unc()`, which propagates the cal tank(s)' `unc_c0` through
  the fit — weighted linear interpolation for the two-tank fit, or
  `|x|·unc_slope` for the single-tank-through-origin methods (cal1/cal2).
- **Click tooltips**: left-click a point for `Assigned: val ± unc` (cal2/
  ref/cal1) or `Predicted: val ± unc` + `Diff from assigned: val ± unc` (the
  diamond). Routed through `_is_ie3_cal_plot_active()` inside
  `_on_click_tooltip` — this plot's markers are Line2D artists (from
  `errorbar`/`plot`), not the PathCollection scatter the main gc-plot tooltip
  logic expects, so they're handled separately via `_ie3_cal_tooltip_click()`.
  `self._ie3_cal_tooltip_points` holds `{'artist', 'lines': [{'title', 'val',
  'unc'}, ...]}` per point, reset at the top of every `_ie3_cal_plot()` call.
- **Tank drift (`scale_assignments.coef1`/`coef2`) is applied only on the
  IE3/CATS batch path, and only where a gate approves it.**
  `IE3_Instrument.scale_assignment_history()` attaches caldrift's drift terms
  to a fill when it has at least `DRIFT_MIN_N` (3) calibrations, changes the
  value by at most `DRIFT_MAX_PCT` (5%) over the tank's time on this
  instrument's ports, and is not in `DRIFT_EXCLUDE` (fills with a probable
  unrecorded refill, from `cats_qc/tank_refill_check.py`). Approved fills are
  evaluated as coef0 + coef1·x + coef2·x² (x = decimal year − tzero, as
  caldrift) by `fill_value_at()`, which `scale_assignment_values_for_dates()`,
  `_scale_simple_fill_coef0()` and `ie3_cal_test._fill_value_for_date()` all
  use. As of 2026-09-28 the gate approved nothing: every nonzero coef1 on a
  tank IE3/CATS used is either n<3, over 5%, or a refill artifact.
  `DRIFT_INCLUDE` names `(serial, fill_code, pnum)` fills that skip the n
  test (the 5% cap and `DRIFT_EXCLUDE` still apply). Use it only where
  calibrations bracket the tank's time on the instrument and a second
  instrument shows the same drift. Each fill code is a separate air fill, so
  never key an entry on serial alone. First entry 2026-11-09: AAL070409 A
  CCl4 (NWR Cal 1 2005-08, -0.61 ppt/yr, STDGC and M3 agree).
  `ref_tank_coef0()`/`ref_tank_unc_c0()` (core `scale_assignments()`) and
  `cal_tank_coefs()` in `ie3_cal_test.py` still read flat `coef0`. The
  M4/FE3/Perseus path (`populate_cal_mf()`) is unchanged: it warns on a
  non-zero `coef1` and uses flat `coef0`.
- **Don't confuse with `hats.ng_response`**: that table stores the weekly
  cal-fit's own `coef0`/`coef1` (intercept/slope of the fit line, written by
  `upsert_ng_response()` / `ie3_batch.py`) — a different quantity from
  `scale_assignments.coef0`/`coef1` (tank assigned value / drift), despite
  the same column names. Both flow through `_ie3_cal_plot`.

### Update Method / Update MF / Revert buttons

Below the Calibration view, IE3-only, visible only for cal weeks. State is
managed together in `_refresh_ie3_update_button()`, called after any change
to `self.madechanges` / `self._ie3_mf_dirty`:

- **Update Method** (yellow when `self.madechanges`): saves the fit-method
  combo selection to `hats.ng_response` and recomputes the week's fit. Sets
  `_ie3_mf_dirty` and flips the button to...
- **Update MF** (lightgreen, when `self._ie3_mf_dirty`): recomputes and
  upserts the week's air-port mole fractions from the saved fit (in-GUI
  equivalent of `ie3_batch.py -i` for this one week).
- **Revert** (light red `#ffcdd2`, enabled only alongside "Update Method"):
  discards unsaved local edits (fit-method selection, rejection toggles) by
  calling `load_selected_run()` again and re-rendering the active plot — no
  DB writes. Lets you try a method/rejection change and see the resulting
  fit without committing it. Disabled once past "Update Method" — a change
  already saved to `hats.ng_response` can't be undone by a local reload.
