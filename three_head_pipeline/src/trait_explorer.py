"""Trait explorer: add or subtract a trait direction from a batter's vector and see what the model makes of him.

    python src/trait_explorer.py --run runs/sequential/2025
    python src/trait_explorer.py --run models/sequential/2025     # needs data/pitches_2025.parquet

Writes <run>/trait_explorer.html, a self-contained page (open it in any browser):
  1. Pick a trait (HR%, K%, BB% or handedness) and how its direction is found:
       ridge regression   stat ~ w . vector (cross-validated penalty); the direction is w
       group difference   mean vector of the top quartile minus the bottom quartile
                          (for handedness: lefties minus righties)
     Both are fit on batters with at least --fit-min-pitches training pitches, using
     vectors centered on the pitch-weighted mean batter.
  2. Pick a batter and move him along the direction. One step is the gap between the
     bottom- and top-quartile groups (righties and lefties) measured along the direction.
  3. The page decodes the shifted vector with the trained model itself:
       K%, BB%, HR%  outcome head on reference pitches + exact count chain (as in woba_readout.py)
       wOBA          value head against the mean pitcher (as in embeddings_to_woba.py)
     Each is put on the real scale with a + b x readout, fit on this season's batters with
     at least --min-pa PA. The page shows how well each readout tracks the real stat.
  4. It lists the batters closest to the shifted vector (cosine on centered vectors).

"Build a hitter" mode combines traits: start from the average batter (or the chosen batter)
and add or subtract each trait's step k times, e.g. average + 2 x HR% + 1 x Lefty:
    x = start + sum over traits of k x step x direction
The page shows where the result sits along each direction, decodes it with the model, and
lists the closest batters.

The outcome head also gets the batter's side as an input. "Decode as" in the page picks the
side fed to the decoder: his own (switch hitters mix both by their share of pitches), or
always right / always left.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from batter_neighbors import batter_profiles
from features import prepare_pitches
from model import load_checkpoint
from paths import run_config, run_data_paths, savant_names, savant_woba
from woba_readout import count_outcome_table, plate_appearance_outcomes

TRAITS = {"hr_pct": "HR%", "k_pct": "K%", "bb_pct": "BB%", "lefty": "Bats left"}
DECODED = {"k_pct": "strikeout", "bb_pct": "walk", "hr_pct": "home_run"}
RIDGE_PENALTIES = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000)


# --------------------------------------------------------------------------
# Directions
# --------------------------------------------------------------------------

def unit(v):
    return v / np.linalg.norm(v)


def ridge_weights(X, y, penalty):
    return np.linalg.solve(X.T @ X + penalty * np.eye(X.shape[1]), X.T @ y)


def folds(n, k, seed):
    return np.random.default_rng(seed).permutation(n) % k


def ridge_penalty(X, y, k, seed):
    fold = folds(len(y), k, seed)
    def cv_error(penalty):
        miss = 0.0
        for f in range(k):
            tr, te = fold != f, fold == f
            w = ridge_weights(X[tr], y[tr] - y[tr].mean(), penalty)
            miss += (((y[te] - y[tr].mean()) - X[te] @ w) ** 2).sum()
        return miss
    return min(RIDGE_PENALTIES, key=cv_error)


def groups(y, binary):
    """(low mask, high mask): bottom/top quartile, or the two classes for a 0/1 trait."""
    if binary:
        return y == 0, y == 1
    lo, hi = np.quantile(y, [0.25, 0.75])
    return y <= lo, y >= hi


def direction(X, y, method, binary, penalty=None):
    """Unit direction (pointing toward more of the trait) and the length of one step."""
    low, high = groups(y, binary)
    gap = X[high].mean(0) - X[low].mean(0)
    if method == "group":
        return unit(gap), float(np.linalg.norm(gap))
    u = unit(ridge_weights(X, (y - y.mean()) / y.std(), penalty))
    return u, float(gap @ u)


def held_out_r(X, y, method, binary, penalty, k, seed):
    """Correlation between position along the direction and the trait, direction fit on other folds."""
    fold, score = folds(len(y), k, seed), np.zeros(len(y))
    for f in range(k):
        tr, te = fold != f, fold == f
        u, _ = direction(X[tr], y[tr], method, binary, penalty)
        score[te] = X[te] @ u
    return float(np.corrcoef(score, y)[0, 1])


# --------------------------------------------------------------------------
# Decoder export: first layer split so the page only adds W_batter . vector
# --------------------------------------------------------------------------

def linear_layers(head):
    layers = [m for m in head if isinstance(m, nn.Linear)]
    return [(l.weight.detach().numpy().astype(np.float64), l.bias.detach().numpy().astype(np.float64)) for l in layers]


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


@torch.inference_mode()
def reference_constants(model, mean_pitcher, counts, pitch, dim):
    """First outcome-layer pre-activation for each reference pitch with a zero batter vector."""
    first = [m for m in model.outcome_head if isinstance(m, nn.Linear)][0]
    n = len(counts)
    inputs = torch.cat([torch.zeros(n, dim), mean_pitcher.expand(n, -1),
                        F.one_hot(counts, num_classes=12).float(), pitch], dim=-1)
    return first(inputs).numpy()


def fit_line(x, y):
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b), float(np.corrcoef(x, y)[0, 1])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="A trained model folder (e.g. runs/sequential/2025)")
    parser.add_argument("--output", type=Path, default=None, help="Default <run>/trait_explorer.html")
    parser.add_argument("--fit-min-pitches", type=int, default=1000, help="Training pitches to fit directions")
    parser.add_argument("--pool-min-pitches", type=int, default=500,
                        help="Training pitches to be listed and picked in the page")
    parser.add_argument("--min-pa", type=int, default=300, help="PA for the readout calibration")
    parser.add_argument("--reference-pitches", type=int, default=2000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)

    # ---- model, data, season ----
    model, preprocessor, _, value_scaler = load_checkpoint(args.run / "model.pt")
    paths = run_data_paths(args.run)
    raw = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    season = int(run_config(args.run).get("seasons", [pd.to_datetime(raw.game_date).dt.year.max()])[0])
    pitches, _ = prepare_pitches(raw)

    emb = pd.read_csv(args.run / "batter_embeddings.csv")
    dims = [c for c in emb.columns if c.startswith("dim_")]
    dim = len(dims)
    pitchers = pd.read_csv(args.run / "pitcher_embeddings.csv")
    mean_pitcher_np = np.average(pitchers[dims].to_numpy(), axis=0, weights=pitchers.train_pitches)
    mean_pitcher = torch.tensor(mean_pitcher_np, dtype=torch.float32)[None, :]

    # ---- batter table: stats, side, Savant ----
    right_share = raw.groupby("batter").stand.apply(lambda s: s.eq("R").mean()).rename("right_share")
    pa = raw.loc[raw.events.notna()]
    hr = pa.groupby("batter").events.apply(lambda e: e.eq("home_run").mean()).rename("hr_pct")
    table = (emb.merge(batter_profiles(paths)[["mlbam_id", "k_pct", "bb_pct"]], on="mlbam_id", how="left")
                .merge(hr.rename_axis("mlbam_id").reset_index(), on="mlbam_id", how="left")
                .merge(right_share.rename_axis("mlbam_id").reset_index(), on="mlbam_id", how="left")
                .merge(savant_woba(season).reset_index(), on="mlbam_id", how="left"))
    table["bats"] = np.where(table.right_share > 0.95, "R", np.where(table.right_share < 0.05, "L", "S"))
    table["lefty"] = np.where(table.bats == "L", 1.0, np.where(table.bats == "R", 0.0, np.nan))
    names = savant_names(season)
    table["name"] = [names.get(int(i), f"ID {int(i)}") for i in table.mlbam_id]
    X = table[dims].to_numpy(dtype=np.float64)
    center = np.average(X, axis=0, weights=table.train_pitches)
    Xc = X - center

    # ---- decode every batter as the page will (for calibration) ----
    reference = pitches.sample(n=min(args.reference_pitches, len(pitches)), random_state=args.seed)
    counts = torch.from_numpy((reference.balls * 3 + reference.strikes).to_numpy(dtype=np.int64))
    if np.bincount(counts.numpy(), minlength=12).min() == 0:
        raise ValueError("Some counts have no reference pitches; increase --reference-pitches")
    side_pitch = {side: torch.from_numpy(preprocessor.pitch_matrix(reference.assign(stand=side))) for side in "RL"}
    vectors = torch.tensor(X, dtype=torch.float32)
    tables = {side: count_outcome_table(model, vectors, mean_pitcher, counts, side_pitch[side]) for side in "RL"}
    share = table.right_share.fillna(1.0).to_numpy()[:, None, None]
    decoded = plate_appearance_outcomes(share * tables["R"] + (1 - share) * tables["L"])
    with torch.inference_mode():
        value_raw = value_scaler.decode(model.value_from_vectors(vectors, mean_pitcher.expand_as(vectors))
                                        .numpy().astype(np.float64))

    qualified = (table.pa >= args.min_pa).to_numpy() & table.woba.notna().to_numpy()
    calibration = {}
    for stat, outcome in DECODED.items():
        ok = qualified & table[stat].notna().to_numpy()
        calibration[stat] = fit_line(decoded[outcome][ok], table[stat].to_numpy()[ok])
    calibration["woba"] = fit_line(value_raw[qualified], table.woba.to_numpy()[qualified])

    # ---- directions ----
    fit_rows = (table.train_pitches >= args.fit_min_pitches).to_numpy()
    directions, trait_info = {}, {}
    for trait, label in TRAITS.items():
        y_all = table[trait].to_numpy(dtype=np.float64)
        ok = fit_rows & np.isfinite(y_all)
        Xt, y = Xc[ok], y_all[ok]
        binary = trait == "lefty"
        penalty = ridge_penalty(Xt, (y - y.mean()) / y.std(), args.folds, args.seed)
        low, high = groups(y, binary)
        trait_info[trait] = {"range": [0.0, 1.0] if binary else np.quantile(y, [0.02, 0.98]).tolist(),
                             "mid": 0.5 if binary else float(np.median(y)),
                             "high": 1.0 if binary else float(np.quantile(y, 0.9))}
        for method in ("ridge", "group"):
            u, step = direction(Xt, y, method, binary, penalty)
            slope, intercept = np.polyfit(Xt @ u, y, 1)  # trait ~ intercept + slope x (position along u)
            directions[f"{trait}|{method}"] = {
                "u": u.tolist(), "step": step, "n": int(ok.sum()), "n_low": int(low.sum()), "n_high": int(high.sum()),
                "a": float(intercept), "b": float(slope),
                "penalty": penalty if method == "ridge" else None,
                "held_out_r": held_out_r(Xt, y, method, binary, penalty, args.folds, args.seed),
            }
    for method in ("ridge", "group"):
        for t in TRAITS:
            directions[f"{t}|{method}"]["cosines"] = {
                o: float(np.dot(directions[f"{t}|{method}"]["u"], directions[f"{o}|{method}"]["u"])) for o in TRAITS}

    # ---- decoder weights for the page ----
    outcome_layers = linear_layers(model.outcome_head)
    value_layers = linear_layers(model.value_head)
    value_first_w, value_first_b = value_layers[0]
    value_const = value_first_w[:, dim:] @ mean_pitcher_np + value_first_b
    constants = {side: reference_constants(model, mean_pitcher, counts, side_pitch[side], dim) for side in "RL"}
    decoder = {
        "n_ref": len(reference), "hidden": outcome_layers[0][0].shape[0],
        "counts": counts.tolist(),
        "const": {side: b64(constants[side]) for side in "RL"},
        "w_batter": outcome_layers[0][0][:, :dim].tolist(),
        "layers": [{"w": w.tolist(), "b": b.tolist()} for w, b in outcome_layers[1:]],
        "value": {"w_batter": value_first_w[:, :dim].tolist(), "const": value_const.tolist(),
                  "layers": [{"w": w.tolist(), "b": b.tolist()} for w, b in value_layers[1:]],
                  "mean": value_scaler.mean, "std": value_scaler.std},
        "calibration": {k: {"a": a, "b": b, "r": r} for k, (a, b, r) in calibration.items()},
    }

    pool = (table.train_pitches >= args.pool_min_pitches).to_numpy()
    rows = table.loc[pool, ["mlbam_id", "name", "bats", "right_share", "train_pitches", "pa",
                            "k_pct", "bb_pct", "hr_pct", "woba"]]
    rows = rows.astype(object).where(rows.notna(), None).to_dict(orient="records")
    data = {"season": season, "run": args.run.as_posix(), "rows": rows, "vectors": np.round(X[pool], 6).tolist(),
            "center": center.tolist(), "typical_norm": float(np.linalg.norm(Xc[pool], axis=1).mean()),
            "traits": TRAITS, "trait_info": trait_info, "directions": directions, "decoder": decoder,
            "side_input": "batter_bats_right" in preprocessor.binary_features,
            "league_right_share": float(np.average(table.right_share[fit_rows], weights=table.train_pitches[fit_rows])),
            "fit_min_pitches": args.fit_min_pitches, "min_pa": args.min_pa}

    # Expected values for one batter, to check the page's decoder against PyTorch.
    check = int(np.argmax(np.where(pool, table.train_pitches, -1)))
    data["check"] = {"name": table.name.iloc[check],
                     **{s: float(calibration[s][0] + calibration[s][1] * decoded[o][check]) for s, o in DECODED.items()},
                     "woba": float(calibration["woba"][0] + calibration["woba"][1] * value_raw[check])}

    output = args.output or args.run / "trait_explorer.html"
    html = PAGE.replace("__DATA__", json.dumps(data, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    output.write_text(html, encoding="utf-8")

    print(f"Season {season}: {int(pool.sum())} batters in the page, directions fit on {int(fit_rows.sum())}")
    print("Readout vs actual (batters with >= %d PA): " % args.min_pa
          + ", ".join(f"{k} r {v[2]:.2f}" for k, v in calibration.items()))
    for key, d in directions.items():
        print(f"  {key:<14} held-out r {d['held_out_r']:+.2f}  step {d['step']:.3f}")
    print(f"Check ({data['check']['name']}): " + ", ".join(f"{k} {v:.4f}" for k, v in data["check"].items() if k != "name"))
    print(f"Wrote {output}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trait Explorer</title>
<style>
:root { --bg:#fbfaf8; --panel:#fff; --text:#1d1d1b; --muted:#6b6a66; --line:#e4e2dc;
        --accent:#2a78d6; --up:#1f7a45; --down:#b3402e; --new:#eef3f9; --chip:#f1efea; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#161615; --panel:#1f1f1d;
        --text:#ecebe7; --muted:#9c9a94; --line:#33322f; --accent:#7fb0ea; --up:#6cc08f; --down:#e58a78;
        --new:#1f2a36; --chip:#2a2927; } }
:root[data-theme="dark"] { --bg:#161615; --panel:#1f1f1d; --text:#ecebe7; --muted:#9c9a94; --line:#33322f;
        --accent:#7fb0ea; --up:#6cc08f; --down:#e58a78; --new:#1f2a36; --chip:#2a2927; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1100px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:20px; margin:0 0 4px; }
h2 { font-size:15px; margin:0 0 10px; }
p.sub { color:var(--muted); margin:0 0 18px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; margin-bottom:16px; }
.controls { display:flex; flex-wrap:wrap; gap:14px 22px; align-items:end; }
label, .group > span { display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--muted); }
input[type=text], select { font:inherit; color:var(--text); background:var(--bg); border:1px solid var(--line);
        border-radius:6px; padding:6px 8px; min-width:200px; }
.seg { display:inline-flex; border:1px solid var(--line); border-radius:7px; overflow:hidden; }
.seg button { font:inherit; border:0; background:var(--bg); color:var(--text); padding:6px 11px; cursor:pointer; }
.seg button + button { border-left:1px solid var(--line); }
.seg button.on { background:var(--accent); color:#fff; }
.amount { display:flex; align-items:center; gap:8px; }
.amount input[type=range] { width:220px; }
.amount button { font:inherit; border:1px solid var(--line); background:var(--bg); color:var(--text);
        border-radius:6px; padding:5px 10px; cursor:pointer; }
#alphaText { font-variant-numeric:tabular-nums; min-width:64px; font-weight:600; }
.info { color:var(--muted); font-size:12.5px; margin-top:10px; }
.info b { color:var(--text); font-weight:600; }
.grid { display:grid; grid-template-columns:minmax(0,1fr); gap:16px; }
@media (min-width: 1080px) { .grid { grid-template-columns:minmax(0,5fr) minmax(0,7fr); } }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { padding:6px 8px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }
th { font-size:12px; color:var(--muted); font-weight:600; }
td.l, th.l { text-align:left; }
td.up { color:var(--up); font-weight:600; } td.down { color:var(--down); font-weight:600; }
tr.new td { background:var(--new); }
.tag { font-size:11px; background:var(--chip); border-radius:4px; padding:1px 5px; color:var(--muted); margin-left:6px; }
a[data-name] { color:var(--accent); cursor:pointer; text-decoration:none; }
a[data-name]:hover { text-decoration:underline; }
.bar { display:inline-block; height:8px; background:var(--accent); opacity:.55; border-radius:2px;
       margin-right:6px; vertical-align:middle; }
.note { color:var(--muted); font-size:12px; margin-top:8px; }
.build-only { display:none; }
body.build .build-only { display:block; }
body.build label.build-only { display:flex; }
body.build .shift-only { display:none; }
.row2 { margin-top:12px; }
#targets { margin-top:12px; border-top:1px solid var(--line); padding-top:6px; }
.trow { display:grid; grid-template-columns:70px minmax(0,1fr) 40px; gap:10px; align-items:center; padding:6px 0; }
.trow .tname { font-size:13.5px; font-weight:600; }
.trow .amount input[type=range] { flex:1; width:auto; min-width:0; }
.trow .amount button { padding:3px 11px; }
.trow .val { font-variant-numeric:tabular-nums; font-weight:600; text-align:right; }
.trow.off .tname, .trow.off .val { opacity:.45; }
</style></head><body><main>
<h1>Trait explorer</h1>
<p class="sub" id="sub"></p>

<div class="panel">
  <div class="controls">
    <div class="group"><span>Mode</span><div class="seg" id="mode">
      <button data-v="shift">Shift a batter</button><button data-v="build">Build a hitter</button></div></div>
    <div class="group"><span>Direction found by</span><div class="seg" id="method">
      <button data-v="ridge">Ridge regression</button><button data-v="group">Group difference</button></div></div>
    <label>Batter<input type="text" id="search" list="names" autocomplete="off"><datalist id="names"></datalist></label>
    <label class="build-only">Start from<select id="start">
      <option value="avg">The average batter</option><option value="batter">The batter above</option></select></label>
    <label>Decode as<select id="side">
      <option value="own">His own side</option><option value="R">Bats right</option><option value="L">Bats left</option>
    </select></label>
  </div>
  <div class="controls row2 shift-only">
    <div class="group"><span>Trait</span><div class="seg" id="trait"></div></div>
    <div class="group"><span>Amount (steps)</span><div class="amount">
      <button id="minus" title="Subtract one step">− Subtract</button>
      <input type="range" id="alpha" min="-3" max="3" step="0.25" value="1">
      <button id="plus" title="Add one step">+ Add</button>
      <span id="alphaText"></span></div></div>
  </div>
  <div class="build-only" id="targets"></div>
  <div class="info" id="dirInfo"></div>
</div>

<div class="grid">
  <div class="panel"><h2>Projected stats</h2>
    <div class="scroll"><table><thead><tr><th class="l">Stat</th><th>Actual</th><th id="hBefore">Model, before</th>
      <th id="hAfter">Model, after</th><th>Change</th></tr></thead><tbody id="stats"></tbody></table></div>
    <div class="note" id="statNote"></div>
  </div>
  <div class="panel"><h2 id="hNear">Most comparable batters to the shifted vector</h2>
    <div class="scroll"><table><thead><tr><th>#</th><th class="l">Batter</th><th class="l">Bats</th>
      <th class="l">Similarity</th><th>PA</th><th>K%</th><th>BB%</th><th>HR%</th><th>wOBA</th></tr></thead>
      <tbody id="near"></tbody></table></div>
    <div class="note" id="nearNote">Shaded rows were not in his top 10 before the shift. Click a name to load that batter.</div>
  </div>
</div>
</main>
<script>
const D = __DATA__;
const rows = D.rows, X = D.vectors, C = D.center, dim = C.length;
const dec = D.decoder;
const unpack = s => { const b = atob(s), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
const CONST = { R: unpack(dec.const.R), L: unpack(dec.const.L) };
const H = dec.hidden, NREF = dec.n_ref, COUNTS = dec.counts;
const COUNT_N = new Array(12).fill(0); COUNTS.forEach(c => COUNT_N[c]++);
const OUT = ["ball","called_strike","swinging_strike","foul","hit_by_pitch","out_in_play","single","double","triple","home_run"];
const I = Object.fromEntries(OUT.map((n, i) => [n, i]));

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const matvec = (W, x) => W.map(r => dot(r, x));
const norm = a => Math.sqrt(dot(a, a));

// Outcome head on every reference pitch -> mean outcome probabilities per count (12 x 10).
function countTable(v, side) {
  const base = matvec(dec.w_batter, v), K = OUT.length, tab = Array.from({length: 12}, () => new Float64Array(K));
  const cst = CONST[side];
  let h = new Float64Array(H);
  for (let r = 0; r < NREF; r++) {
    for (let j = 0; j < H; j++) { const z = base[j] + cst[r * H + j]; h[j] = z > 0 ? z : 0; }
    let x = h;
    dec.layers.forEach((L, li) => {
      const y = new Float64Array(L.b.length);
      for (let o = 0; o < L.b.length; o++) { let s = L.b[o]; const w = L.w[o]; for (let i = 0; i < x.length; i++) s += w[i] * x[i]; y[o] = s; }
      if (li < dec.layers.length - 1) for (let o = 0; o < y.length; o++) y[o] = y[o] > 0 ? y[o] : 0;
      x = y;
    });
    let m = -Infinity; for (const z of x) m = Math.max(m, z);
    let s = 0; const p = new Float64Array(K); for (let k = 0; k < K; k++) { p[k] = Math.exp(x[k] - m); s += p[k]; }
    const t = tab[COUNTS[r]]; for (let k = 0; k < K; k++) t[k] += p[k] / s;
  }
  tab.forEach((t, c) => { for (let k = 0; k < K; k++) t[k] /= COUNT_N[c]; });
  return tab;
}
// Exact ball-strike chain from 0-0 (same as woba_readout.plate_appearance_outcomes).
function chain(tab) {
  const reach = Array.from({length: 4}, () => [0, 0, 0]); reach[0][0] = 1;
  const res = { walk: 0, strikeout: 0, hit_by_pitch: 0, out_in_play: 0, single: 0, double: 0, triple: 0, home_run: 0 };
  for (let b = 0; b < 4; b++) for (let s = 0; s < 3; s++) {
    let r = reach[b][s]; const p = tab[b * 3 + s];
    const ball = p[I.ball], strike = p[I.called_strike] + p[I.swinging_strike]; let foul = p[I.foul];
    if (s === 2) { r = r / Math.max(1 - foul, 1e-9); foul = 0; }
    res.hit_by_pitch += r * p[I.hit_by_pitch];
    ["out_in_play","single","double","triple","home_run"].forEach(n => res[n] += r * p[I[n]]);
    if (b === 3) res.walk += r * ball; else reach[b + 1][s] += r * ball;
    if (s === 2) res.strikeout += r * strike; else reach[b][s + 1] += r * (strike + foul);
  }
  return res;
}
function valueRaw(v) {
  const V = dec.value; let x = matvec(V.w_batter, v).map((z, i) => z + V.const[i]);
  V.layers.forEach(L => { x = x.map(z => z > 0 ? z : 0); x = matvec(L.w, x).map((z, i) => z + L.b[i]); });
  return x[0] * V.std + V.mean;
}
function decode(v, row, sideChoice) {
  const share = sideChoice === "R" ? 1 : sideChoice === "L" ? 0 : (row.right_share ?? 1);
  let tab;
  if (share >= 1) tab = countTable(v, "R");
  else if (share <= 0) tab = countTable(v, "L");
  else { const a = countTable(v, "R"), b = countTable(v, "L");
         tab = a.map((t, c) => t.map((x, k) => share * x + (1 - share) * b[c][k])); }
  const pa = chain(tab), cal = dec.calibration, lin = (k, x) => cal[k].a + cal[k].b * x;
  return { k_pct: lin("k_pct", pa.strikeout), bb_pct: lin("bb_pct", pa.walk),
           hr_pct: lin("hr_pct", pa.home_run), woba: lin("woba", valueRaw(v)) };
}

// ---------------- UI ----------------
const TI = D.trait_info;
const KMAX = 5;
const state = { mode: "shift", trait: "hr_pct", method: "ridge", row: null, alpha: 1, side: "own", start: "avg",
  k: { hr_pct: 2, k_pct: 0, bb_pct: 0, lefty: 1 } };
const $ = id => document.getElementById(id);
const pct = v => v == null ? "—" : (100 * v).toFixed(1) + "%";
const f3 = v => v == null ? "—" : v.toFixed(3).replace(/^0/, "").replace(/^-0/, "-");
const FMT = { k_pct: pct, bb_pct: pct, hr_pct: pct, woba: f3 };
const LABEL = { k_pct: "K%", bb_pct: "BB%", hr_pct: "HR%", woba: "wOBA" };
const centered = X.map(x => x.map((v, i) => v - C[i]));
const units = centered.map(x => { const n = norm(x) || 1; return x.map(v => v / n); });
const byName = new Map(rows.map((r, i) => [r.name, i]));
const decodeCache = new Map();
const dirOf = t => D.directions[`${t}|${state.method}`];
const sign = v => (v >= 0 ? "+" : "") + v.toFixed(2);

$("sub").textContent = `${D.season} season, ${rows.length} batters with a vector, from ${D.run}. `
  + `Directions are fit on batters with at least ${D.fit_min_pitches} training pitches.`;
$("names").innerHTML = rows.map(r => `<option value="${r.name}">`).join("");
$("trait").innerHTML = Object.entries(D.traits).map(([k, v]) => `<button data-v="${k}">${v}</button>`).join("");

function segment(id, key) {
  const el = $(id);
  const paint = () => el.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === state[key]));
  el.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; state[key] = b.dataset.v; paint(); render(); });
  paint();
}
segment("trait", "trait"); segment("method", "method"); segment("mode", "mode");

// ---- build-a-hitter rows: add (or subtract) each trait's step k times ----
const ROW_NAME = { hr_pct: "HR%", k_pct: "K%", bb_pct: "BB%", lefty: "Lefty" };
$("targets").innerHTML = Object.keys(D.traits).map(t =>
  `<div class="trow" data-t="${t}"><span class="tname">${ROW_NAME[t]}</span>`
  + `<div class="amount"><button data-d="-1" title="Subtract one step">−</button>`
  + `<input type="range" min="${-KMAX}" max="${KMAX}" step="1" value="${state.k[t]}">`
  + `<button data-d="1" title="Add one step">+</button></div><span class="val"></span></div>`).join("");
const kText = (t, k) => k === 0 ? "0" : `${k > 0 ? "+" : "−"} ${Math.abs(k)} × ${ROW_NAME[t]}`;
function paintTargets() {
  document.querySelectorAll(".trow").forEach(el => {
    const t = el.dataset.t, k = state.k[t];
    el.classList.toggle("off", k === 0);
    el.querySelector("input").value = k;
    el.querySelector(".val").textContent = k === 0 ? "0" : (k > 0 ? "+" : "−") + Math.abs(k);
  });
}
$("targets").addEventListener("input", e => {
  const row = e.target.closest(".trow"); if (!row) return; state.k[row.dataset.t] = +e.target.value; paintTargets(); render();
});
$("targets").addEventListener("click", e => {
  const b = e.target.closest("button[data-d]"); if (!b) return; const t = b.closest(".trow").dataset.t;
  state.k[t] = Math.max(-KMAX, Math.min(KMAX, state.k[t] + +b.dataset.d)); paintTargets(); render();
});
paintTargets();

// start (centered) + sum over traits of k x step x unit direction.
function compose(start) {
  const keys = Object.keys(D.traits).filter(t => state.k[t] !== 0);
  const c = start.slice();
  keys.forEach(t => { const d = dirOf(t); for (let i = 0; i < dim; i++) c[i] += state.k[t] * d.step * d.u[i]; });
  return { c, keys };
}
const reads = (t, c) => { const d = dirOf(t); return d.a + d.b * dot(d.u, c); };
const readText = (t, c) => t === "lefty" ? reads(t, c).toFixed(2) : pct(reads(t, c));

function neighbors(v, exclude, k) {
  const c = v.map((x, i) => x - C[i]), n = norm(c) || 1, u = c.map(x => x / n);
  const sims = units.map(w => dot(w, u));
  return rows.map((_, j) => j).filter(j => j !== exclude).sort((a, b) => sims[b] - sims[a]).slice(0, k)
    .map(j => ({ j, s: sims[j] }));
}
function decodeCached(key, v, row) {
  const k = `${key}|${state.side}|${row.right_share}`;
  if (!decodeCache.has(k)) decodeCache.set(k, decode(v, row, state.side));
  return decodeCache.get(k);
}
const statLine = r => `<td>${r.pa ?? "—"}</td><td>${pct(r.k_pct)}</td><td>${pct(r.bb_pct)}</td><td>${pct(r.hr_pct)}</td><td>${f3(r.woba)}</td>`;
const simCell = s => `<td class="l"><span class="bar" style="width:${Math.max(0, s) * 60}px"></span>${s.toFixed(3)}</td>`;

function render() {
  document.body.classList.toggle("build", state.mode === "build");
  $("alphaText").textContent = (state.alpha > 0 ? "+" : "") + state.alpha.toFixed(2);
  const build = state.mode === "build";
  const i = state.row, startIdx = build ? (state.start === "batter" ? i : null) : i;
  if (startIdx === null && !build) return;

  // ---- start and result vectors ----
  let startVec, resultVec, decodeRow, info;
  if (!build) {
    const d = dirOf(state.trait), traitName = D.traits[state.trait];
    startVec = X[i]; resultVec = startVec.map((x, k) => x + state.alpha * d.step * d.u[k]); decodeRow = rows[i];
    const groupsText = state.trait === "lefty" ? `${d.n_low} righties → ${d.n_high} lefties`
      : `bottom quartile (${d.n_low}) → top quartile (${d.n_high})`;
    const cos = Object.entries(d.cosines).filter(([k]) => k !== state.trait).map(([k, v]) => `${D.traits[k]} ${sign(v)}`).join(", ");
    info = `<b>${traitName}</b> direction (${state.method === "ridge" ? `ridge, penalty ${d.penalty}` : "group difference"}): `
      + `held-out r <b>${d.held_out_r.toFixed(2)}</b> between a batter's position along it and his ${traitName}. `
      + `One step = ${groupsText}, length ${d.step.toFixed(3)} (a typical batter sits ${D.typical_norm.toFixed(2)} from the average). `
      + `Cosine with the other directions: ${cos}.`;
  } else {
    const startC = startIdx === null ? new Array(dim).fill(0) : centered[startIdx];
    const { c, keys } = compose(startC);
    startVec = startC.map((x, k) => x + C[k]); resultVec = c.map((x, k) => x + C[k]);
    decodeRow = { right_share: startIdx === null ? D.league_right_share : rows[startIdx].right_share };
    const startName = startIdx === null ? "The average batter" : rows[startIdx].name;
    const moved = norm(c.map((x, k) => x - startC[k]));
    const pairs = [];
    keys.forEach((a, x) => keys.slice(x + 1).forEach(b => pairs.push(`${D.traits[a]}/${D.traits[b]} ${sign(dot(dirOf(a).u, dirOf(b).u))}`)));
    const steps = keys.map(t => `${dirOf(t).step.toFixed(3)} for ${ROW_NAME[t]}`).join(", ");
    info = keys.length === 0 ? "Use + or − on a trait to add or subtract its direction."
      : `<b>${startName} ${keys.map(t => kText(t, state.k[t])).join(" ")}</b>. `
      + `One step is the bottom-to-top quartile gap along that direction (righties to lefties for Lefty): ${steps}. `
      + `The vector moved ${moved.toFixed(3)} in total (a typical batter sits ${D.typical_norm.toFixed(2)} from the average). `
      + `Position along each direction, read as the stat: ${keys.map(t => `${ROW_NAME[t]} ${readText(t, startC)} → ${readText(t, c)}`).join(", ")}. `
      + `The model's own decode below is the real check.`
      + (pairs.length ? ` Cosines between the chosen directions: ${pairs.join(", ")}.` : "");
  }
  $("dirInfo").innerHTML = info;

  // ---- projected stats ----
  const startRow = startIdx === null ? null : rows[startIdx];
  const before = decodeCached(startIdx === null ? "avg" : startIdx, startVec, startIdx === null || build ? decodeRow : rows[startIdx]);
  const after = decode(resultVec, decodeRow, state.side);
  $("hBefore").textContent = build ? "Model, start" : "Model, before";
  $("hAfter").textContent = build ? "Model, built" : "Model, after";
  $("stats").innerHTML = ["k_pct", "bb_pct", "hr_pct", "woba"].map(s => {
    const ch = after[s] - before[s], f = FMT[s];
    const chText = s === "woba" ? (ch >= 0 ? "+" : "") + f3(ch) : (ch >= 0 ? "+" : "") + (100 * ch).toFixed(1) + " pts";
    const good = s === "k_pct" ? -ch : ch, cls = Math.abs(ch) < 0.001 ? "" : good > 0 ? "up" : "down";
    const target = build && state.k[s] ? `<span class="tag">${state.k[s] > 0 ? "+" : "−"}${Math.abs(state.k[s])} steps</span>` : "";
    return `<tr><td class="l">${LABEL[s]}${target}</td><td>${startRow ? f(startRow[s]) : "—"}</td><td>${f(before[s])}</td>`
      + `<td>${f(after[s])}</td><td class="${cls}">${chText}</td></tr>`;
  }).join("");
  const cal = dec.calibration;
  $("statNote").textContent = `Model columns decode the vector with the trained model and a linear calibration. `
    + `How well each readout tracks the real stat this season (r): K% ${cal.k_pct.r.toFixed(2)}, BB% ${cal.bb_pct.r.toFixed(2)}, `
    + `HR% ${cal.hr_pct.r.toFixed(2)}, wOBA ${cal.woba.r.toFixed(2)}. The HR% readout compresses extremes, so read its changes as direction, not size.`;

  // ---- nearest batters ----
  $("hNear").textContent = build ? "Most comparable batters to the built hitter" : "Most comparable batters to the shifted vector";
  const near = neighbors(resultVec, startIdx ?? -1, build ? 15 : 10);
  const before10 = startIdx === null ? null : new Set(neighbors(startVec, startIdx, 10).map(n => n.j));
  let html = "";
  if (startRow) {
    const c = resultVec.map((x, k) => x - C[k]), self = dot(c, units[startIdx]) / (norm(c) || 1);
    html += `<tr><td></td><td class="l">${startRow.name}<span class="tag">${build ? "start" : "himself"}</span></td>`
      + `<td class="l">${startRow.bats}</td>${simCell(self)}${statLine(startRow)}</tr>`;
  }
  html += near.map(({ j, s }, n) => { const r = rows[j];
    return `<tr class="${before10 && !before10.has(j) ? "new" : ""}"><td>${n + 1}</td><td class="l"><a data-name="${r.name}">${r.name}</a></td>`
      + `<td class="l">${r.bats}</td>${simCell(s)}${statLine(r)}</tr>`; }).join("");
  $("near").innerHTML = html;
  $("nearNote").textContent = before10
    ? `Shaded rows were not in ${startRow.name}'s top 10 before the ${build ? "change" : "shift"}. Click a name to load that batter.`
    : "Click a name to load that batter.";
}

function pick() { const i = byName.get($("search").value); if (i !== undefined) { state.row = i; render(); } }
$("search").addEventListener("input", pick);
$("alpha").addEventListener("input", e => { state.alpha = +e.target.value; render(); });
const nudge = s => { state.alpha = Math.max(-3, Math.min(3, state.alpha + s)); $("alpha").value = state.alpha; render(); };
$("plus").addEventListener("click", () => nudge(1));
$("minus").addEventListener("click", () => nudge(-1));
$("side").addEventListener("change", e => { state.side = e.target.value; render(); });
$("start").addEventListener("change", e => { state.start = e.target.value; render(); });
$("near").addEventListener("click", e => { const a = e.target.closest("a[data-name]"); if (!a) return;
  $("search").value = a.dataset.name; pick(); window.scrollTo(0, 0); });

// A model without the batter-side input decodes the same from either side: hide the control.
if (!D.side_input) $("side").closest("label").style.display = "none";
const start = byName.get(D.check.name);
$("search").value = rows[start].name; state.row = start; render();
window.__check = () => { const r = decode(X[start], rows[start], "own"); return { page: r, python: D.check }; };
</script></body></html>
"""


if __name__ == "__main__":
    main()
