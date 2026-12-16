# Older programs and combined data: M2, combined sets, oldGC, RITS

Moved from CLAUDE.md 2026-12-15.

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
