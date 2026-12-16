# CATS ingest pipeline and port schemes

Moved from CLAUDE.md 2026-12-15.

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
