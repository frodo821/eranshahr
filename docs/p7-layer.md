# P7 layer：無い層の扱い、S5 の診断、参照の回し直し、参入の判定の費用

段 `p7-layer`（worktree `eranshahr-layer`、main 1d72704 から）。所有者が承認した四つの課題（2026-12-26）：

1. 無い層を「どこでも使える」と読む所を全て探し、根の原因（世界のデータに無いのか、試験地の器具が渡していない
   だけか）を分ける。器具はデータのある所では実の値を渡す。本当に無い層には許さない扱いを決める。主のモデルの経路が
   影響を受ける（既定の結果が変わる）なら、既定を変える前に止めて報告する（新しい扱いはパラメータで既定は切）。
2. 1 の後に S1–S6 を規則 A・B（家畜はモデル）で採点し直す。S5 がなお外れるなら、$G$ を項に分けて理由を調べる。
   S5 を当てるための調整はしない（地域への合わせ込みをしない。事前の期待はそのまま）。
3. p7-entry の伐採の人日の直し（ea3b73c）の後のコードで参照を回し直す：p7-ret の一集落の格子と swA の参照。
4. 参入の判定のノードあたりの費用を、安ければ現実の窓で測り、高ければ見積もる。

この文書の §1–§4 は計算の前に書いてコミットする（§2 の層の値は入力のデータで、結果ではない）。§5 以降が結果。

## 1. 無い層を「使える」と読む所（コードを読んだ結果）

全球の規則（`ProductionParams.world`、P7 の主 `acct-h` もこれ）と生産の系で、層が無いとき既定の値を使う所：

| 所 | 層 | 無いとき | P7 の主の世界 | 器具（p7-ret §7.2） |
|---|---|---|---|---|
| `WorldLand.share_layer`（小川 `stream_slope`、カナート `qanat_slope`、水田 `paddy_flat`） | `land_slope_fraction_below[0.15]`・`[0.05]` | 1（NaN も 1） | **無い** | 無い |
| `ProductionSystem`（`CroplandParams.slope_layer`、耕せる土地 $A=L(1-ice)g$・急な所の維持） | `slope_fraction_below[0.15]` | 1 | ある | 無い |
| `ProductionSystem._ice`（`ice_layer`） | `ice_fraction` | 氷なし | ある | 無い |
| `LandContext.fish_waters`（全球の規則は三つ揃ったときだけ層を使う） | `fish_shelf_area`・`fish_deep_area`・`river_channel_area` | 地域の規則 `_fish_area`（器具の小さな陸では 0） | ある | 無い |
| `WorldLand.avail`（知識のない鍵）、`tsetse_free`、`camelid_highland` | `crop_availability[*]` | 1（ツェツェなし、高地の制限なし） | 定数（`inhabited` 1、他 0） | 無い |
| `WorldLand.summer_share` | `summer_rain_share` | 0.5 | ある | ある |
| `LandContext.soil`・`supply` | `soil_fertility`・`irrigation_supply` | 1 | 無い | 無い |
| `camelid_highland` の標高、`_terrain` | `elevation` | 1／平ら | ある | 200 m（§7.2 で固定） |
| 予算の季節の上限 `season_layer` | `lgp_days` | 上限なし | 無い（感度のみ） | 感度でだけ渡す |
| swA の系統の層（`open_layer`、`EasyLandParams`、`NonFarmParams`） | `swida_*` | 森／1／0 | swA の変種だけ | 開けた土地の試験地で `swida_open_share` = 1 |

**根の原因の区別**（実装から直接導かれる性質と、入力のデータの観測事実）：

- `land_slope_fraction_below[0.15]`・`[0.05]` は**世界のデータにある**（ETOPO 60″ の区画の統計 `subgrid_terrain`、P7 の
  メッシュに投影できる。G4–G6 の全球の実行は使っている）。**P7 の主の世界が渡していない**：`with_gentle_slopes` は
  `slope_fraction_below[0.15]` だけを足す（docstring：「global rules … keep their defaults」）。だから主のモデルでも、小川・
  カナート・水田の平らな割合は全ノードで 1。**主のモデルの経路が影響を受ける**（下の数）。
- 器具が欠いている他の層（`slope_fraction_below[0.15]`、氷、漁の三つ、`crop_availability`）は、P7 の主の世界には**ある**。
  器具が渡していないだけ。
- `soil_fertility`・`irrigation_supply` は P7 の世界にも無い。定義が「1 が普通」（肥沃度の倍率、干ばつの無い年）で、
  許す・許さないの層ではない。今回は変えない。

**P7 のメッシュでの値**（観測事実。陸のあるノード、−7,000 年の海岸で 19,151 ノード、NaN は 0）：

| 層 | 10 % / 50 % / 90 % 点 | 0.9 未満のノード | 0.5 未満のノード |
|---|---|---|---|
| `land_slope_fraction_below[0.15]`（主の世界に無い。今は 1 と読む） | 0.092 / 0.994 / 1.0 | 33.9 % | 20.6 % |
| `land_slope_fraction_below[0.05]`（同） | 0.065 / 0.883 / 1.0 | 51.3 % | 30.3 % |
| `slope_fraction_below[0.15]`（主の世界にある） | 0.898 / 1.0 / 1.0 | 10.2 % | 0.6 % |

`land_slope_*` は 0 m 以上の面積だけを数えるので、海岸のノードと、海面の低い時代に出ている陸棚で小さい（0）。この
理由で p7-crop §1.2 は耕せる土地に `slope_fraction_below` を選んだ。全球の規則の小川・カナートに P7 で何を渡すかは
所有者の決定（§6）。

## 2. 試験地の層の値（入力のデータ。`scripts/p7_ret.py sites-layers`、`SITE_LAYERS`）

規則（`model_livestock` と同じ）：試験地の最寄りの P7 ノード、試験地の年の海岸。`_area` の層はノードあたりの m²。

| 試験地 | ノード | ノードの陸 km² | `slope_fraction_below[0.15]` | `land_slope_[0.15]` | `land_slope_[0.05]` | 氷 | 陸棚の漁 m² | 川 |
|---|---|---|---|---|---|---|---|---|
| S1 | 1092 | 9,198 | 0.790 | 0.790 | 0.281 | 0 | 0 | 0 |
| S2・S2 トウモロコシ | 11970 | 6,407 | 0.923 | 0.632 | 0.406 | 0 | 3.77e9 | 0 |
| S3 | 19120 | 8,056 | 1.0 | 1.0 | 0.998 | 0 | 0 | 0 |
| S4 | 19067 | 7,157 | 1.0 | 1.0 | 0.9993 | 0 | 0 | 0 |
| S5 | 16345 | 9,182 | 1.0 | 1.0（1 − 1e−16） | 0.9997 | 0 | 0 | 0 |
| S6 | 18239 | 3,817 | 1.0 | 0.530 | 0.530 | 0 | 3.47e9 | 0 |

**計算の前に読めること**（実装から直接導かれる性質）：S3・S4・S5 の小川の重み（`land_slope_[0.15]`）は実のデータでも 1。
p7-entry §6.3 の「小川の灌漑が入るのは無い層を使える扱いにしたため」という読みは、この三つの試験地では成り立たない
（実の値でも同じく入るはず）。

## 3. 実装（器具だけ。`src/` は変えない）

- `scripts/p7_ret.py`：`sites` と `sites-entry` に `--layers {none, model, data}`（既定 `none` = p7-ret §7.2、前の出力を
  そのまま再現する）。
  - `model`：P7 の主の世界にあって器具に無かった層（`MODEL_LAYERS`：`slope_fraction_below[0.15]`、`ice_fraction`、漁の
    三つ。`_area` は集落の陸 $\pi\cdot25$ km² とノードの陸の比で縮める。`entry.representative` と同じ）と、`P7Foragers.layers`
    の `crop_availability[*]` の定数。小川の層は主の世界と同じく無い。
  - `data`：`model` と `land_slope_fraction_below[0.15]`・`[0.05]`（データにあり主の世界に無い層）。
  - **本当に無い層の扱い（器具）**：`model`・`data` で試験地の値が無い（または NaN の）層があれば止まる（`KeyError`）。
    無い層を黙って「使える」と読まない。今の 7 つの試験地では全ての層に値がある。
  - 気候（Beyer）と標高 200 m は §7.2 で固定した条件なので変えない。
- `sites-layers`：`SITE_LAYERS` を P7 の入力から計算し直して比べる（`sites-livestock` と同じ形）。
- `entry-decomposition`：参入の仕組みの判定（`entry_judgement`）の、代表集落の全ての経路を年ごとに記録し、作物・比ごとに
  $\Delta Q_T$ を生業の項に分ける（項の和が $G$）。基準の 0 年目の限界の産出 $\alpha_k Y_k/L_k$ と平均の産出 $Y_k/L_k$
  （kg/人日）も出す。
- `entry_judgement` の出力に、判定のある 1 年の時間と判定したノードの数を足す（値は変えない）。
- 試験：`test_site_layers_cover_every_site`、`test_site_layer_values`、`test_stream_reads_the_sub_node_slope_share`。

主のモデルの既定は変えない（§1 のとおり主の経路も影響を受けるので、§6 で所有者に決めてもらう）。

## 4. 計算の前に決めた条件（この節をコミットしてから回す）

新しい合否の基準は作らない。採点は p7-ret §7.3 の規則 A・B、期待とラベルは p7-ret §7.1 のまま、主・副・除外の分け方も
p7-entry §6.1 のまま。全球の実行の帯（`PREREG`）は足さない。出力は全て新しいファイル（`data/cache/runs/p7layer-logs/`）と
新しい run（`p7layer-*`）。

1. **層の直しの後の採点**（`PYTHONHASHSEED=0`）：
   - 再現の確かめ：`sites-entry --herds model --layers none` が `p7entry-logs/sites-entry-model-1.json` と全ての $G$ で
     一致すること（コードの変更が既定の器具を変えていないことの確かめ）。
   - 主：`sites-entry --herds model --layers data`。副：`--layers model`（主の世界と同じ層の組）。対照：`--herds none
     --layers data`。
   - §7 の条件：`sites --herds model --layers data --policies open-loop,closed-loop-base,open-loop-entry,replicator-held`。
   - 表は p7-entry §6.3 と同じ形（試験地の作物の $G$、規則 A・B、当たり外れ、仕組みが入れる作物）。
2. **S5 の診断**（当たり外れによらず回す）：`entry-decomposition --sites S1,S2,S3,S4,S5,S6 --herds model --layers data`
   と、S5 の `--herds none`。見るもの：
   - $G$ の項：作物の得（入れた作物の行）と、移す元の生業の損（狩り・牧畜・漁ほか）。$T=29$、$\beta$ ごと。
   - 年ごとの差（作物の得が何年目から出るか）。
   - 0 年目の限界の産出：狩りの $\alpha Y/L$ と、作物の $G$ の大きさの比較。
   - 結果は 観測事実／実装から直接導かれる性質／検証済みの因果関係／未検証の仮説 に分ける。
3. **参照の回し直し**：
   - 格子：`p7_ret.py grid p7layer-logs/grid-1.json`。`p7entry-logs/grid-fix-2.json` と全ての値で一致するはず（格子の器具は
     変えていない）。直す前の `p7ret-logs/grid-3.json` との差を、p7-ret §4.1・§4.2 の表の値で示す。
   - swA の一集落の 10 年の表（p7-swidA §4）：直しの前後の試験の固定値（`SWIDA_STONE_10`・`SWIDA_IRON_10`）を並べる。
   - swA の全球の実行：伐採（`clearing`）を通る変種 swA、swA-burnt、swAB1、swAB2、swAB1-use、swAB1-use-NH、
     swAB1-use-NH-gan と、`-snap` の swA-snap、swAB1-use-NH-snap の 9 本を、この節のコミットから Modal `staging`
     （1 コア、6 GiB、種 0、−7,200 → 0）で `p7layer-modal-<変種>` に回す。費用の見積もりは前回の実績から約 $4（$20 未満）。
     `p7_swida.py metrics` と `judge`（帯は p7-swidA §6 のまま）。直しを通らない変種（acct、swV、swS、swN、swH、swB1、
     swS-snap）は前の値を使う。前の `metrics-all.json`・`judge-all.json` と並べる。
4. **参入の判定の費用**：器具の `sites-entry` の主の実行で、判定のある 1 年の時間と判定したノードの数から、1 ノードの
   判定の時間を出す。全球の窓での回数は、主の設定の実行 `p7fix1-modal-acct-h` から見積もる：土地の計算し直しの年の数
   （`production.parquet` の `land_computed`）と、作物を知っているノードの数（`final_knowledge.npz`）。参入の仕組みは
   土地を計算し直した年に候補の全ノードを判定するので、年あたりの判定の数の上限は「作物を知り、作物の事業が 0 の
   ノード」。予算のモードの全球の窓（実行したことがない）を新しく回して測るのは、判定の回数が多ければ安くないので、
   見積もりが年 1 分を超えるなら測らない。
5. **同一性**：`src/` を変えないので、既定の経路の結果は変わらないはず。それでも regional 4 vs `p7m-id-merged`、
   world 種 0 vs `p7fix-id2-world`、acct-h の窓 −7,200 → −6,900 vs `p7ret-base-win` を回す（`PYTHONHASHSEED=0`、P7 の窓は
   一度に一つ、新しい run `p7layer-id-*`）。

**計算の前の予想（未検証の仮説）**：

- `--layers data` で、S1・S3・S4・S5 の試験地の作物の $G$ は `none` と同じ（S3–S5 は層の値が既定と同じ 1、S1 は小川の層が
  0.79 だが S1 は冬作を知らず小川が使えない、`slope_fraction_below` は `acct-h` の急な所の維持が 1 で効かない）。S2 と S6 は
  漁の層（と S6 の小川の重み 0.53）で変わる。だから S5 はなお外れる。
- S5 の外れ（$G=+1.49$）は、移す元（狩り、$\alpha=0.85$）の 1 人年の損が小さいことによる（p7-entry §6.4 の仮説）。
