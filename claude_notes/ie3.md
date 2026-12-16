# IE3 history: ITX port mislabels, AC-cycle response correction

Moved from CLAUDE.md 2026-12-15.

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
