# P4 エンジンと MVP の系：API、モデル式、決定事項、検証

エンジン（系の順序づけ、系ごとの刻み、因果ログ、実行時の介入、出力）と MVP の 6 つの系（生産、人口動態、局所交換、
移住、交易、政体）の仕様。コードは `src/eranshahr/{state,engine,systems,analysis}/`、`space/cost.py`、
`features/irrigation.py`、`data/cities.py`、`data/sources/pleiades.py`（すべて MIT、gmsh を import しない）。
サーサーン朝の実行は `scenarios/sasanian.py`（`Baseline`・`Drought`・`simulate`）と `scenarios/sasanian_cities.py`、
図と表は `scripts/p4_run.py`。

## 1. 使い方

```python
from scenarios.sasanian import Baseline, Drought, build, places, simulate

area = build()  # キャッシュから約 2 秒
sim = simulate(area, Baseline, seed=1, places=places(), snapshot_times=[300, 500, 700])
sim.run()  # 200→700 年で約 40 秒
sim.recorder.rows("polity")  # 表（行の辞書）。sim.write(dir) で Parquet に
famine = max(sim.log.query(kind="famine"), key=lambda e: e.magnitude)
print(sim.log.why(famine))  # 「なぜ」：原因の値と、その出所（上書き・介入を含む）
```

```sh
uv run python scripts/p4_run.py --sweep 3       # baseline・drought・3 シードの掃引。図は data/cache/figures/
uv run pytest -m data tests/scenarios/test_sasanian_run.py   # 実データでの 500 年の実行（約 100 秒）
```

## 2. エンジン（`eranshahr.engine`）

### 2.1 系（`engine.system`）

`System` は次を宣言するクラス（プラグイン群 `eranshahr.systems`。引数なしのファクトリが既定値の系を返す）：

| 属性 | 意味 |
|---|---|
| `name` | 一意の名前。乱数ストリーム `("system", name)` とパラメータのストリーム `("param", "<name>.<field>")` の鍵 |
| `inputs` | **同じ時刻に**読む状態変数。それを書く他の系が先に走る |
| `lagged` | 最後に書かれた値を読む（順序の制約なし。生産は前年の人口を読む） |
| `optional` | 値がなくてもよい遅れの読み（戦争の圧力、都市の引力）。開始時に検査しない。順序は付けないので、同じ年の値が要るときは書き手に `before`（戦争の系）か読み手に `after` を置く |
| `outputs` | 書く状態変数。宣言していない名前を返す・読むとエラー（`ValueError`／`KeyError`） |
| `after` / `before` | 明示の順序（同じ変数を複数の系が書くときに要る） |
| `step`・`offset` | `t0 + offset + k·step` に走る。1 回の実行は `[t, t+step)` を進める |

`initialize(ctx)` は開始時に一度（初期の出力を返してよい）、`run(ctx)` は毎回呼ばれ、`{出力名: 値}` を返す。値を
`Update(value, provenance)` で包むと出所が付く。`SystemContext` は `t`・`dt`・`t0`・`world`・`layers`（作用を適用済みの層）・
`graph`（経路グラフ。初回に作る）・`state`（宣言した変数だけ見える `StateView`）・`rng`（系の乱数。実行を通じて 1 本）・
`log`（`EventRecorder`）・`params`・`record(table, **row)`・`sample(layer, t=None)`（ノードでの値と出所。キャッシュする）・
`mass`（各ノードの集中質量 ∫φ_i、m²）。

パラメータは frozen dataclass の `params` に置く。`Param`（`float` か `Uncertain`）の欄は `Simulation` が開始時に
`realize_params` で引き（ストリーム `("param", "<系>.<欄>")`。欄を足しても他の欄の値はずれない）、系を複製して差し替える。
引いた値は `Simulation.params` と `run.json` に残る。

### 2.2 順序と刻み（`engine.scheduler`）

`system_order(systems)`：辺は「`inputs` で読む変数の書き手 → 読み手」（同じ系が読み書きする変数は除く）と `after`/`before`。
同順位は名前順（Kahn 法とヒープ）。循環は経路つきの `SchedulerError`。読まれる変数の書き手が複数あり、互いの順序が決まって
いなければ `SchedulerError`（曖昧）。`Scheduler` は全系の刻みから次の時刻を出し（許容差 1e-9 年）、その時刻に走る系を
この順で返す。

### 2.3 実行（`engine.simulation.Simulation`）

```python
Simulation(world, systems, *, t0, t1, seed=0, initial=None, interventions=(), params=None,
           snapshot_times=(), snapshot_variables=(), effects_every_step=False, info=None)
```

各時刻で (1) 期限の来た介入を適用してログに記録、(2) スナップショット（その時刻の系が走る**前**の状態）、(3) 系を順に実行。
`run(until=t)` で止めて `intervene(...)` で介入を足し、再開できる（最初から渡したのと同じ結果。テストで確認）。
作用（`apply_effects`・`apply_routing_effects`）は世界が変わったとき（層への介入、地物の変更）にだけ適用し直し、経路グラフも
作り直す。グラフは `RoutingGraph.from_mesh(cost, rings=graph_rings)`（既定 `graph_rings=2`：長い弧つき。§3.9）。
基本のグラフのコストは `movement_cost` 層、なければ `World.cost`（`TerrainCost`）、なければ一様で、どれも
**その世界になった時刻**（開始時か、介入を適用した時刻）の、介入を含む層から作る。したがって `movement_cost` や地形の
コストの入力（標高、陸の割合、降水量）への介入は、適用した時刻からグラフ（局所交換、移住、交易）に効く（テスト
`test_a_movement_cost_intervention_reaches_the_graph_from_its_time`）。時間だけによる層の変化（CHELSA の世紀ごとの値、
`when` つきのシナリオの上書き）ではグラフを作り直さない（河川の作用だけで数秒かかる。`effects_every_step=True` なら
毎時刻作り直す）。
`write(dir)` は表ごとの `<表>.parquet`、`events.parquet`、`snapshots.npz`、`run.json`（シナリオ名・指紋・シード・
パラメータ・系と順序・介入・時間）を書く。

状態（`state.variables`）：`StateVar(name, value, t, writer, provenance)`。ノードごとの値には `NodalProvenance`
（ノード → 出所の索引と、出所の表）。系が書くと出所に `model:<系>` が足され、生産は入力の層の**仮定**（`override`・
`intervention`）だけを受け継ぐ（データの系譜全体は写さない）ので、人口の出所から「どの仮定の下で育ったか」が分かる。

### 2.4 介入（`engine.interventions`）

- `LayerIntervention(t, layer, override)`：時刻 `t` から層に上書きを積む。種類は `SourceKind.INTERVENTION` に、`when` は
  `t` 以降に直される。値の出所に `intervention:<名前>` が付く。
- `StateIntervention(t, name, variable, fn, where, detail)`・`scale_state(t, name, variable, factor, where)`：状態を直接
  変える（虐殺、強制移住）。変えたノードだけ出所に `intervention:<名前>` が付く。
- 適用はログに `intervention` の事象として、**実際に適用した時刻**（介入の時刻以降で最初に実行が訪れる時刻）に残る。
  予定の時刻は原因 `scheduled_time` と要約（違うときは「scheduled for …」）に、`run.json` には `t` と `applied_at` の両方を
  書く（`Simulation.applied_at`）。

### 2.5 因果ログ（`engine.events`）

`Event(id, t, system, kind, summary, magnitude, unit, region, nodes, causes, caused_by)`。`Cause(name, value, unit, detail,
provenance)` は原因の値と、その値の出所（層の標本の出所。上書き・介入を含む）。`EventLog`：`query(kind, system, t0, t1,
region, node)`、`ancestors(e)`、`because_of(what)`（原因の出所が `what`（名前・種類・`Source`）に触れる事象と、その子孫）、
`why(e)`（事象、原因、`caused_by` をたどった先の事象を字下げして並べた文）、`rows()`（表）。

### 2.6 出力・分析（`engine.output`、`analysis`）

`TableRecorder`（行を集め、`pyarrow.Table`・Parquet に）、`write_snapshots`/`read_snapshots`（`cache.write_arrays` と
同じ決定的な npz。配列名は `<変数>@<repr(t)>` で時刻を正確に表す）。`analysis.seed_sweep(make, seeds, extract)` は同じシナリオをシードごとに走らせ、系列を `Sweep`
（`quantiles`・`rows`）にまとめる（P5 のアンサンブルの最小限）。`analysis.snapshot_difference`・`series_difference` は 2 つの
実行の差（`series_difference` の行は鍵の順。数値の列は数として並べる）。

### 2.7 シナリオからの組み立て（`engine.build`、`scenario.dsl`）

`Scenario` に P4 のフック（既定は「何もしない」なので P2/P3 のシナリオは変わらない）：`features(base, p)`、`effects(p)`、
`systems(p)`、`interventions(p)`、`initial(layers, world, p, t0)`（実行の開始時刻 `t0` での初期状態）。`realize(base, seed, features=None)` は層に加えて地物と作用を
`Realization` に入れる。`engine.build.simulation(scenario, mesh=, layers=, seed=, t0=, t1=, features=, cost=, projection=, ...)`
が `World` と `Simulation` を作る。`initial_population(layers, world, t)` は密度の層 × 集中質量（総量は P1 の密度場の積分に一致）。

## 3. 系とモデル式（既定値は各パラメータのクラス）

人口は**ノードごとの人数**（`population`、`(N,)`）で持つ。密度は人数 / 集中質量。時間の単位は年。

### 3.1 生産（`systems.production.ProductionSystem`、毎年）

耕地の純収量（kg/m²/年。休閑と種籾を引いた後）：

    y = y_max · tech · soil · f_T(T) · [ (1 − ι) f_W(P) + ι ψ s ]

- `f_T`：年平均気温の台形（0 / 8 / 26 / 33 °C）。`f_W = clip((P − 150)/(550 − 150), 0, 1)`（天水）。
- `ι = clip(灌漑割合 / 耕地割合, 0, 1)`。灌漑割合は HYDE を、作用 `irrigation` が川の近くで引き上げたもの（§3.7）。
- `ψ = 1.6`（灌漑の収量 / 天水の最良）、`s`：層 `irrigation_supply`（新しい標準名。1 が平年の流量。なければ 1）。
- `tech`：政体の性質（境界のノードは面の割合で重み）、なければ 1。`soil`：層 `soil_fertility`、なければ 1。
- `y_max = 0.02 kg/m²/年`（200 kg/ha/年 = 総収量約 500 kg/ha、半分休閑、5 分の 1 を種籾）。**較正値**（§5）。

環境収容力（ノードあたりの人数）：

    K = y · C · m / need + d_past · L · m · clip((P − 50)/(300 − 50), 0, 1) + K_res

`C` は耕地割合（HYDE、**開始年で固定**：耕地は実行の結果ではない）、`L` は陸の割合、`m` は集中質量、`need = 250 kg/人/年`、
`d_past = 1 人/km²`（良い放牧地）。`K_res`（`calibrate=True` のとき）は開始時に一度だけ決める較正項
`max(0, P(t0)/u_ref − K_model(t0))`、`u_ref = 0.9`：モデルが説明できない生業（カナート灌漑、遊牧、手工業と交易、遠くから
養われる都市）。気候に反応しないので、反実仮想はモデルの部分にだけ効く。総量は表 `production` の `residual` に出る。

その年の食料：収穫の係数 `ε`（対数正規、平均 1、対数の標準偏差 0.15）を一辺 200 km の気候セルごとに系の乱数で引き、

    F = need · ε K · min(1, P_pop / (ℓ K)),   ℓ = 0.25

（人手が足りなければ耕せない）。`food_ratio = F / (need · P_pop)`、`surplus = max(0, F − need · P_pop)`。出力：
`carrying_capacity`、`food`、`food_ratio`、`surplus`、`capacity_residual`、`harvest`（係数と層の標本。飢饉の説明に使う）。

### 3.2 人口動態（`systems.demography.DemographySystem`、毎年）

1. 飢饉：`d = max(0, 1 − φ/φ_c)`、`φ_c = 0.9`。生存 `exp(−μ_f d dt)`、`μ_f = 0.3`。
2. 戦争：生存 `exp(−μ_w w dt)`、`μ_w = 0.01`、`w` は戦争の系の `war_pressure`（なければ 0）。戦争の系は人口動態と
   移住より先に走るので、戦争 `[s, e)` は `s` から `e − 1` 年の死者と避難を生む（テスト
   `test_a_war_kills_in_its_own_years_only`）。
3. 疫病（`MortalityShock(name, start, end, rate, region, polities, detail)`）：期間中、該当ノードは `(1 − rate)^dt`。
4. 成長：生き残り `P'` が `K` 未満なら厳密なロジスティック解 `K P' e^{r dt} / (K + P'(e^{r dt} − 1))`、`r = 0.005`。
   `K` 以上なら増えない（不作の年に飢饉が減らす）。

非負で、どの `dt` でも安定。政体ごとに表 `demography`（人口、増加、死因別の死者）。飢饉の死者が政体・年で 1000 人以上なら
事象 `famine`（原因：食料比、収穫係数、収容力に対する人口、天水・気温・灌漑の係数、降水量・気温・灌漑供給の値と出所）。
疫病の期間は毎年 `epidemic`。

### 3.3 局所交換（`systems.movement.LocalExchange`、毎年）

メッシュの辺 `{i, j}` ごとに、人口圧 `u = P/K` の高い方から低い方へ

    F_{i→j} = g_ij (u_i − u_j),   g_ij = D · Kh_ij / c_ij²

`Kh` は `K` の調和平均（誰も養えないノード、例えば海とは交換しない）、`D = 1e7 m²/年`、`c_ij` は**経路グラフ上の**
`i` から `j` への最安の経路のコスト（直接の弧より高くない迂回。道路、舟、渡河の費用が効く。上り下りで違う）。向きは
ステップ開始時の `u` の大小で決め、`c_ij`（`i→j` のとき）か `c_ji` を使う。後退オイラー：

    (I + dt A) P_new = P,   A = L diag(1/K)

`A` の各列の和は 0 なので総人口は丸め誤差まで保存し、`I + dt A` は列対角優位の M 行列なので `P_new ≥ 0`（無条件安定）。
辺のコストは経路グラフごとにキャッシュする（`mesh_edge_costs`）。局所交換は最近傍の過程なので、長い弧（§3.9）は使わない
（`to_csgraph(long_arcs=False)`。`rings=1` と `rings=2` のグラフで辺のコストは同一。テストで確認）。直接の弧がない辺（壁）は、辺の地形のコスト（長さ × 両端の
コストの平均）以下の迂回があればそのコスト、なければ `inf`（交換しない）。迂回の探索は辺の端ごとの上限で打ち切るので、
結果は Dijkstra の始点のまとめ方にも、道路などの追加のノードの有無にもよらない。

### 3.4 移住（`systems.movement.Migration`、毎年）

送り出し `M_i = P_i (1 − exp(−(m_f d_i + m_w w_i) dt))`、`m_f = 0.5`、`m_w = 0.05`。行き先 `j` の重み

    s_ij ∝ A_j exp(−c_ij / λ),   A_j = K_j max(0, 1 − P_j/K_j) + β U_j

`λ = 150 km`（経路コスト）、範囲は `3λ` までの打ち切り Dijkstra（行は経路グラフごとに LRU でキャッシュ、最大 2,000 万要素）、
`β = 1`、`U` は交易の系の都市の質量（`urban_pull`）。50 人未満の送り出しと上位 4000 ノードを超える分は動かさない。
人数をそのまま移すので総量は保存し、負にならない。政体ごとに 5000 人以上なら事象 `migration`（その年の飢饉の事象を
`caused_by` に持つ）。

FEM の拡散（`systems.movement.Diffusion`、系 `diffusion`）は選択肢として残した（密度を P1 の後退オイラーで拡散、集中質量。
経路は無視）。鈍角の三角形がある（傾いた・粗密のある）メッシュでは P1 の剛性行列の非対角が正になり、負の値が出うる：
負の人数は 0 にし、残りを比例で縮めて総量を保つ（`clip_conserving`。切った量は表 `diffusion` の `clipped`）。

### 3.5 交易（`systems.trade.TradeSystem`、5 年ごと）

都市は `AreaLayer`（地物名 `cities`）の面、性質 `population`（推定人口）、`founded`・`abandoned`（その間だけ交易）。
都市はその代表点に最も近いメッシュのノードに置く（同じノードに落ちた 2 都市の間のコストは 0 ではなく、代表点の間の
直線距離 × そのノードのコスト。実データの 43 都市はすべて別のノード）。質量は後背地（経路コスト 50 km 以内のノード）の人口に比例して変わる：
`M_c = pop_c · H_c(t) / H_c(t0)`。流れ（穀物換算 kg/年）：

    T_ab = κ · M_a · M_b / M_ref · exp(−c_ab / λ_T),   κ = 10、M_ref = 10 万人、λ_T = 400 km

`c_ab` は有向の最安経路のコスト。各流れは最安経路をたどり、弧ごとの流量を表 `routes`（弧、両端、ラベル、流量）に、組ごとを
表 `trade`、都市ごとを表 `cities` に記録する。出力：`trade_income`（都市ごとの出入りの合計）、`urban_pull`、
`city_reference`（開始時の後背地人口）。経路と費用は経路グラフごとに一度だけ計算する。

**都市**（`data.cities`）：`CitySpec(key, name, pleiades, size, population, founded, abandoned, lonlat, note)`。位置は
Pleiades の代表点（`locate`。なければ `lonlat`）。規模の既定：首都 30 万、大 4 万、地方 1.5 万、町 8 千（シナリオの仮定）。
**市域の規則**：半径 `r = sqrt(P / (π ρ))`、`ρ = 15,000 人/km²`（城壁内の前近代の中東都市の密度）、最小 0.5 km。重なる円は
最も近い都市までの距離の 0.45 倍に縮める（`AreaLayer` は面が重ならない）。`auto_cities` は Pleiades から規則（集落・都市・
城塞集落、位置が precise、時代 `late-antique-sasanian-middle-east` か `proto-byzantine`、既存の都市から 25 km 以上）で町を
提案する（サーサーン朝の baseline では使わず、選んだ一覧だけを使う）。

**Pleiades**（`data.sources.pleiades.Pleiades`、出典 `pleiades`）：places の CSV ダンプ。版は日付（`20261212`、大きさと
sha256 を固定）か `latest`。変数 `places`：代表点が bbox 内の場所を id 順に、点と数値の列 `id`・`min_date`・`max_date`・
`precise`、および各行の JSON（`title`・`feature_types`・`periods`、`place_meta` で読む）。CC BY 3.0。

### 3.6 政体（`systems.polity.PolitySystem`、毎年）

`PartitionLayer`（地物名 `polities`）の面。性質（`state.polity.POLITY_DEFAULTS`）：`tech`、`tax_rate`、`trade_tax_rate`、
`mobilization`、`soldier_cost`、`military_quality`。面への集計は切断積分による厳密な割合（`Membership`）。

    tax       = tax_rate · surplus + trade_tax_rate · trade
    soldiers  = min(tax / soldier_cost, mobilization · population)
    strength  = military_quality · soldiers

`trade` は面積の最大の部分がその政体にある都市の交易量。表 `polity` に政体・年ごとに記録（`at_war`：その年に戦争の
圧力のかかるノードを持つか）。出力は政体ごとの兵力 `military_strength`。

**戦争の系**（`systems.polity.WarSystem`、系 `war`、毎年。`before = ("demography", "migration")`）：**戦争の仮定**
`War(name, start, end, sides, intensity, width)`（`WarParams(wars)`）。期間 `[start, end)` の年に、両側のノードに
`intensity · exp(−d / width)`（`d` は両者が共有する境界までの距離。重なる戦争は最大）の `war_pressure`。その年の人口動態と
移住が読む。開戦の年に事象 `war`（両者の直前の兵力を原因に）。

### 3.7 灌漑の作用（`features.irrigation.IrrigationEffect`、組み込みの作用 `irrigation`）

川幅 `min_width = 50 m` 以上の川の帯の縁から距離 `d` の点で、灌漑割合を少なくとも
`share · 耕地割合 · clip(1 − d / reach, 0, 1)`（`share = 0.8`、`reach = 20 km`）に上げる。地点の標高が最も近い中心線の点より
`max_rise = 30 m` を超えて高ければ上げない（重力灌漑）。上書きの名前は `irrigation.river_proximity`。

### 3.8 地形のコスト（`space.cost.TerrainCost`）

単位は「平らで乾いた低地を歩く 1 m」。`c = f_land c_land + (1 − f_land) c_sea`、
`c_land = exp(3.5|s|) · (1 + 0.25 max(0, z − 1000)/1000) · (1 + 0.5 clip((150 − P)/150, 0, 1))`、`c_sea = 0.25`。
`s` はノードの勾配（周りの三角形の |∇z| の面積平均。Tobler の歩行関数の指数）。

### 3.9 経路グラフの長い弧（`RoutingGraph.from_mesh(cost, rings=2)`）

**問題**：メッシュの辺だけを通る最短経路は直線より長い。サーサーン朝のメッシュで、一様なコスト、200 km 以上離れた組の
（グラフ上の距離 / 直線距離）は中央値 1.052、p90 1.110、最大 1.160。直線に近いのは真っすぐな辺の列（領域の外周、粗密のある
メッシュの揃った辺の列）だけなので、平らな地形では移住と交易の経路がそこへ引き寄せられていた（以前の
`p4_trade_routes.png` で東と北の縁に沿う経路、長い直線）。

**対策**：辺で 2 歩離れた節点の組（2-ring）を「長い弧」（ラベル `"mesh.long"`、`arc_mesh = −1`）で両向きに結ぶ。重みは線分に沿った
P1 のコスト場の**厳密な**積分（線分がメッシュの辺と交わる点で区切ると場は線形なので、台形則が厳密。辺の弧の重み
「長さ × 両端の平均」も同じ積分）。地形のコストは等方的（勾配の絶対値）なので両向き同じ重み。線分が領域から出る組
（凹んだ境界や穴を横切る）は足さない。比は中央値 1.010、p90 1.025、最大 1.036（`rings=3` なら 1.003 / 1.008 / 1.015 だが
弧は 6 倍）。弧は 106,132 → 322,630（3.0 倍）、作るのに 1.2 秒。移住、交易、`shortest_path`・`costs` は長い弧を使い、局所交換は使わない
（§3.3）。`Simulation(graph_rings=1)` で元に戻せる。

**作用との関係**：作用は弧を線分の幾何で扱うので、長い弧にも同じに効く。城壁は線分が交わる弧を切る・割増する（長い弧が壁を
飛び越えることはない）。河川は線分の水の区間ごとに渡河費用（途中の横断で 1 回、端で半分ずつ、橋）を払わせ、長い弧は
`"mesh.long"` のまま（船の値段は付かない。船は河川の節点の間の弧だけ）。道路・運河は追加の節点と乗り降りの弧なので長い弧とは
関係しない。海岸：コストを線分に沿って積分するので、入り江や半島を横切る長い弧はその陸・海の割合の分を払う（辺の弧 2 本と
同じ積分）。乾燥や陸の割合は節点のコストを通して入る。

## 4. サーサーン朝の実行（`scenarios/sasanian.py`）

- **政体**（`polities(mesh)`）：ローマ（西）、サーサーン朝（東）、帰属しないアラビアの砂漠の 3 面。299 年のニシビスの和約の
  後、c. 300 年の**近似の**境界：北端（45.5E）→ ベザブデのティグリス → シンガラ → キルケシウムのすぐ下（ローマ側）→
  ストラタ・ディオクレティアナ沿い（パルミラはローマ）→ 西端。砂漠との境はユーフラテス沿い（アナ、ヒート、アンバールは
  東岸）→ ヒーラ（ラフム朝、サーサーン側）→ 湾奥 → 南端。出典の目安は Dodgeon & Lieu 1991、Barrington Atlas（地図
  67、89–91）。別の `PartitionLayer` で差し替えられる。性質：両帝国とも `tax_rate 0.2`、`trade_tax_rate 0.05`、
  `mobilization 0.01`、`soldier_cost 1500 kg`、`military_quality 1`。砂漠は課税なし、`tech 0.8`。
- **都市**：`scenarios/sasanian_cities.py` の 43 都市（クテシフォン＝マダーインはセレウキアとヴェー・アルダシールを含む
  1 都市、ハトラは 241 年まで、ドゥラ・エウロポスは 257 年まで、グンデーシャープールは 260 年から、ビーシャープールは 266
  年から、ダラは 505 年から。ヒーラは Pleiades に集落の項がないので座標を手で与えた。バビロンは除外、メルヴは領域外）。
- **道路**：大ホラーサーン道（クテシフォン–フルワーン–ビーソトゥーン–カンガーヴァル–ハマダーン–レイ–クーミス–ニーシャープール–
  トゥース）、コスト 0.5/m。
- **作用**：`roads`、`rivers`、`irrigation`。
- **系**：生産（`calibrate=True`）、人口動態（ユスティニアヌスのペスト 541–544 年、年 5%）、局所交換、移住、交易、政体、
  戦争（戦争の仮定：337–363、502–506、527–531、540–562、572–591、602–628 年）。
- **初期状態**：実行の開始年 `t0` の HYDE の人口（`PopulationEnvelope` なら lower と upper の間を q で）。較正項 `K_res` も
  その人口に対して決まる。
- **干ばつ**（`Drought`）：メソポタミア（38–48E、29–38N）で 500–530 年、降水量と灌漑供給を ×0.7（`drought_factor`）。

## 5. 較正と検証（実データ、seed 1、2026-12-13）

**較正**：`y_max` は、HYDE（200 年）の耕地 115,000 km² に 800 万人（耕地 1 km² あたり 70 人、1 人 1.4 ha）が暮らすことから、
総収量で 500 kg/ha 程度（休閑と種籾の後 200 kg/ha）とした。このとき開始時の `ΣK_model = 900 万人`、較正項
`ΣK_res = 284 万人`（`u_ref = 0.9`。ΣK の 24%）、`ΣK = 1,184 万人 ≈ 1.48 × P0`。`y_max = 0.04` では `ΣK = 1,760 万人`
（P0 の 2.2 倍）で、人口がそこへ向かって育ち続ける（最初の 50 年で 800 → 881 万人）。モデルが場所を説明できない人口（`P0 > K_model` のノード）は主にイラン高原の北の
縁（レイ、カスピ海南岸）と、耕地があるのに降水量が 150 mm 未満のノード（オアシス）にある。

**総人口**（百万人、各世紀の年始。`scripts/p4_run.py`）：

| 年 | モデル | 干ばつ | HYDE base | lower | upper | モデル / base |
|---|---|---|---|---|---|---|
| 200 | 8.00 | 8.00 | 8.00 | 2.47 | 13.53 | 1.00 |
| 300 | 8.76 | 8.76 | 8.44 | 2.86 | 14.03 | 1.04 |
| 400 | 8.79 | 8.79 | 8.41 | 3.09 | 13.73 | 1.05 |
| 500 | 9.09 | 9.09 | 8.40 | 3.33 | 13.46 | 1.08 |
| 600 | 7.56 | 7.21 | 8.43 | 3.60 | 13.27 | 0.90 |
| 700 | 8.14 | 7.91 | 8.70 | 3.97 | 13.43 | 0.94 |

どの世紀も HYDE の lower–upper の範囲内で、base の 0.90–1.08 倍（桁で一致）。541 年のペストで 910 → 740 万人に落ち、
その後回復する（HYDE はこの落ち込みを持たない）。500 年間の内訳：成長 +490 万、飢饉 −211 万、戦争 −99 万、疫病 −167 万、
移住で動いた人 357 万。事象：飢饉 448、移住 224、戦争 6、疫病 4。3 シード（100–102）の掃引で 700 年の総人口は
810 / 812 / 814 万人（5/50/95%）：収穫の揺らぎによる広がりは小さい。

**337–364 年の落ち込み**（`p4_population_trajectory.png`、どのシードでも）：シャープール 2 世の戦争の仮定（`WARS` の
337–364 年）による。戦争の年に国境近くで年 1.0–1.2 万人が戦死し（300 年代の戦争の死者 30 万）、避難で飢饉の死者も増える。
成長（年 0.95 万人）を上回るので総人口は 895 → 864 万人に下がり、終わると回復する。意図どおり（シナリオの仮定。強さは
`war_mortality = 0.01` と `War.intensity`・`width` で決まる）。戦争の死者は戦争の年（337–363 年）に限られる。

**政体**（500 年）：サーサーン朝 606 万人、税 74,400 t/年（うち交易 4,500 t）、兵 49,600。ローマ（領域内の東方属州）
228 万人、税 32,200 t、兵 21,400。砂漠 75 万人、税 0。兵は多くの年で動員の上限（人口の 1%）に掛かり、税は戦争と
人口が収容力に近づくと減る。

**交易**（平均の流れ、穀物換算 t/年、往復の和）：クテシフォン–グンデーシャープール 2,310、カラクス–クテシフォン 2,190、
アミダ–クテシフォン 2,180、クテシフォン–ニシビス 1,950、クテシフォン–エデッサ 1,580、クテシフォン–ハマダーン 1,530。
経路の利用（t·km/年）は川 2,800 万、陸（メッシュ、長い弧を含む）760 万、道路 480 万：ティグリス・ユーフラテスの舟運と大ホラーサーン道が
主な幹線になる（`p4_trade_routes.png`）。すべての都市が交易する（500 年の都市ごとの交易量はザランジが最小で
クテシフォンの 1/120）。高原の都市は小さく遠い（最も近い都市までの経路コストがイスファハーン 349 km、シールジャーン
364 km、ザランジ 691 km、`exp(−c/400 km)` が小さい）ので流れは幹線の 1/1000 程度。図は弧の流量を対数の線幅で、最大の
1e-4 まで描く（以前は最大の 2% 未満を描かず、高原の都市が孤立して見えた）。長い弧（§3.9）を入れてから、陸の経路は
都市の間をほぼ真っすぐ結び、領域の縁や粗いメッシュの辺の列に沿うことはなくなった。縁に近く見える残りの経路は地物による：
南はペルシア湾・オマーン湾の海岸（海のコスト 0.25）、東はヘルマンド川の舟運、北はカスピ海（海として渡れる。仮定）と
カラクム砂漠の HydroRIVERS の河道の舟運（トゥース–アルタクサタは北へ 211 km と西へ 442 km を舟で行く）。後者は乾いた
河道を航行可能としている可能性が高く、河川の航行可能性（幅 50 m 以上）を流量や季節で絞る必要がある（未決）。

**干ばつ − baseline**（千人）：530 年にローマ −255、サーサーン −300、砂漠 −43（計 −598）。600 年に −346、700 年に
−225 と、終わってからも差が残る。メソポタミアの中で減り、ザグロスとイラン高原の縁で移住者の分だけ増える
（`p4_drought_diff_530.png`）。干ばつの実行では 93 の事象の原因に上書き `mesopotamian_drought` が現れ、`why` は
飢饉 → 移住の連鎖と、×0.7 された降水量（255 mm/yr）と灌漑供給（0.70）を出所つきで示す。

**時間**（Apple Silicon、1 プロセス）：500 年の実行が 54–58 秒（局所交換 20、移住 7.7–9.5、生産 5.1–5.3、作用と経路グラフ
17–18、交易 2.3、人口動態 0.8、政体 0.1、戦争 0.0）。研究領域の読み込み 1.5 秒。`p4_run.py --sweep 3` 全体で 287 秒。
長い弧の前は 42–44 秒（作用と経路グラフ 6.3、移住 5.9–6.6）、全体 226 秒：弧が 3 倍になり、河川の作用（弧ごとの水の区間）と
移住の Dijkstra が重くなった。

**図**（`data/cache/figures/`）：`p4_population_{300,500,700}.png`、`p4_trade_routes.png`、
`p4_drought_diff_{530,600}.png`、`p4_population_trajectory.png`。実行の出力は `data/cache/runs/p4/{baseline,drought}/`。

## 6. テスト（`make check`、実データは `-m data`）

| 要件 | テスト |
|---|---|
| スケジューラの順序と系ごとの刻み | `tests/engine/test_scheduler.py`：`test_writers_run_before_readers_whatever_the_listing_order`、`test_lagged_reads_do_not_order_and_ties_go_by_name`、`test_after_and_before_constraints`、`test_cycles_are_reported`、`test_unordered_writers_of_a_read_variable_are_ambiguous`、`test_per_system_steps_and_offsets`、`test_runs_can_pause_and_resume` |
| 決定性・乱数のストリーム | `tests/engine/test_simulation.py`：`test_same_seed_same_outputs_and_other_seed_differs`、`test_adding_a_system_does_not_shift_another_systems_stream`、`test_adding_a_parameter_does_not_shift_another_parameters_draw` |
| 介入（その時刻から、INTERVENTION の出所、適用した時刻に記録） | `test_layer_intervention_changes_values_from_its_time_with_provenance`、`test_an_intervention_between_instants_is_logged_when_applied`、`test_runtime_intervention_equals_one_given_at_the_start`、`test_state_intervention_marks_the_changed_nodes`、`tests/systems/test_movement.py::test_a_movement_cost_intervention_reaches_the_graph_from_its_time` |
| スナップショットの鍵 | `test_snapshot_keys_are_exact` |
| 宣言と出力 | `test_undeclared_reads_and_writes_are_errors`、`test_outputs_are_written` |
| 移動の質量保存・非負 | `tests/systems/test_movement.py`：`test_exchange_conserves_mass_and_stays_non_negative`（hypothesis）、`test_local_exchange_system_conserves_population`、`test_migration_conserves_population_and_follows_room_and_cost`、`test_fem_diffusion_option_conserves_population`、`test_fem_diffusion_stays_non_negative_on_an_obtuse_mesh` |
| 経路グラフの長い弧 | `tests/space/test_long_arcs.py`：`test_long_arcs_bring_paths_close_to_the_straight_line`（格子・粗密のあるメッシュ）、`test_long_arcs_are_the_two_ring_and_priced_by_the_exact_cost_integral`（決定性も）、`test_a_long_arc_never_leaves_the_domain`、`test_a_long_arc_never_jumps_a_wall`、`test_a_long_arc_crossing_a_river_pays_the_crossing`、`test_long_arcs_along_a_river_or_road_are_no_shortcut`、`test_exchange_costs_ignore_long_arcs` |
| 移動と地理 | `test_a_mountain_barrier_slows_exchange`、`test_no_exchange_with_nodes_that_support_nobody`、`test_a_road_speeds_exchange`、`test_rivers_make_exchange_directional`、`test_exchange_moves_from_high_to_low_pressure_and_equalises`、`test_wall_detours_do_not_depend_on_chunking_or_extra_nodes` |
| 生産（解析解） | `tests/systems/test_production.py`：`test_suitability_factors`、`test_rainfed_capacity_and_food`、`test_irrigation_supply_and_tech`、`test_pastoral_capacity`、`test_harvest_noise_has_mean_one_and_is_shared_by_cells`、`test_calibration_residual_covers_the_initial_population` |
| 人口動態（解析解） | `tests/systems/test_demography.py`：`test_logistic_is_exact_and_never_overshoots`、`test_growth_through_the_engine`、`test_famine_mortality`、`test_war_and_epidemic_mortality` |
| 飢饉を因果ログで説明 | `test_the_event_log_explains_a_famine`、`tests/engine/test_events.py::test_queries_chains_and_why` |
| 交易の重力モデル | `tests/systems/test_trade_polity.py`：`test_gravity_flows_grow_with_mass_and_fall_with_cost`、`test_closer_and_bigger_cities_trade_more_and_a_road_raises_flow`、`test_trade_system_records_flows_routes_and_respects_dates`、`test_cities_at_the_same_node_trade_at_their_distance_not_for_free` |
| 政体の税と兵力 | `test_polity_tax_and_military_bookkeeping`、`test_trade_is_taxed_by_the_polity_holding_the_city`、`test_war_pressure_is_highest_at_the_frontier_during_the_war`、`test_a_war_kills_in_its_own_years_only` |
| 都市・Pleiades | `tests/data/test_cities.py`：`test_pleiades_extract`、`test_locate_and_auto_selection`、`test_city_extents` |
| 灌漑の作用・地形のコスト | `tests/features/test_irrigation.py`、`tests/space/test_cost.py` |
| 分析 | `tests/engine/test_analysis.py`：`test_seed_sweep_quantiles`、`test_differences`、`test_series_difference_sorts_times_numerically` |
| シナリオ | `tests/scenarios/test_sasanian.py`：`test_drought_lowers_precipitation_and_irrigation_in_mesopotamia_only`、`test_engine_hooks_need_the_study_area`、`test_initial_population_is_taken_at_the_runs_start`、`test_polity_cache_depends_on_the_projection` |
| 河川の修正の回帰 | `tests/data/test_rivers.py::test_large_rivers_can_be_straight_polylines`、`tests/features/test_river_effect.py::test_rivers_with_centrelines_of_different_lengths` |
| 実データ（`-m data`） | `tests/scenarios/test_sasanian_run.py`：`test_population_follows_hyde_in_order_of_magnitude`、`test_polities_trade_and_events`、`test_the_drought_acts_from_500_in_mesopotamia` |

## 7. 決定・逸脱・未決

- **移動は経路グラフの上**（要件の「反応・拡散方程式」からの逸脱。所有者の決定）。FEM の拡散は系 `diffusion` として残る。
- **較正項 `K_res`**：HYDE の人口の約 2 割はモデルの収容力で説明できない。説明できない分を開始時に固定の収容力として足し、
  総量を表に出す。反実仮想（干ばつ）はモデルの部分にだけ効く。
- **耕地は固定**（開始年の HYDE）。気候の変化（CHELSA の世紀ごとの値）は収容力に効くが、耕地の拡大・放棄はモデル化しない。
- **経路グラフは世界が変わるときだけ**作る（河川の作用が約 6 秒）。費用の場はその時刻の（介入を含む）層から作るので、
  移動のコストや地形のコストの入力への介入は適用した時刻から効く。時間だけによる変化（CHELSA の降水量の世紀ごとの値、
  シナリオの `when` つきの上書き、たとえば干ばつ）はグラフに入らない：干ばつは収量には効くが、移動のコストには効かない。
- **川の交通の非対称**は隣り合うノードの間では小さい（乗り降りの費用が効く）：舟の 0.1 / 0.4 の係数でも、5 km の隣接間の
  交換の比は約 1.5。遠距離（移住、交易）では大きく効く。
- 較正項の割合（ΣK の 24%）は大きい。モデルが場所を説明できない人口が多いということで、収量の式（とくにイラン高原の
  カナート灌漑、カスピ海南岸、オアシス）を改めれば減らせる。
- 未決：都市の規模を後背地の人口から当てはめ直すこと、戦争の結果による境界の移動（P6）、交易が収容力（食料の輸入）に
  効くこと、遊牧の移動、疫病の空間的な広がり（いまは一様な率）。
