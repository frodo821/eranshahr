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

### 3.1 生産（`systems.production.ProductionSystem`、毎年。P4.1 で源ごとに組み直した）

収容力（平年に養える人数、ノードあたり）は**源ごとの和**で、どの項も文書化したモデルとシナリオのパラメータ（`ProductionParams`）を持つ。
ノードごとに当てはめる項はない（P4 の較正項 `K_res` は**削除**した）：

    K = K_rain + K_irr + K_gw + K_past + K_fish − X + I

**耕地**（`C`：HYDE の耕地割合（ノードの全面積に対する）、開始年で固定、陸の割合 `L` を超えない）。純収量（kg/m²/年、休閑と種籾の後）：

    y_rain = y_max · tech · soil · f_T(T) · f_W(P) · κ(P)        天水
    y_irr  = y_max · tech · soil · f_T(T) · ψ · s                灌漑

- `f_T`：年平均気温の台形（0 / 8 / 26 / 33 °C）。`f_W = clip((P − 150)/(550 − 150), 0, 1)`。
- **作付け強度** `κ(P) = 1 + (κ_max − 1) clip((P − 550)/(1000 − 550), 0, 1)`、`κ_max = 2`。`y_max` は半分を休閑する乾地農法の
  収量で、雨の多い所では毎年作付けする（湿った低地では稲）。カスピ海南岸の耕地あたりの人口が高原の倍近いことへの答え（§5）。
- `ψ = 1.6`、`s`：層 `irrigation_supply`（平年 1。干ばつで下がる）。`tech`、`soil` は P4 と同じ。
- `y_max = 0.015 kg/m²/年`（**較正値**、§5）。
- `K_rain = y_rain (1 − ι − γ) C m / need`、`K_irr = y_irr ι C m / need`。`ι` は HYDE の灌漑割合（川・運河。作用 `irrigation` が
  川の近くで引き上げる、§3.7）、`γ` は地下水で灌漑する割合（次項）。`need = 250 kg/人/年`。

**地下水（カナート・泉・オアシス）**：降水が帯水層を涵養する `R_i = ρ max(0, P − P_r) m_i L_i`（m³/年、`ρ = 0.1`、
`P_r = 100 mm`）。地下水は地形に沿って流れる：各ノードは最急降下のメッシュの隣へ流し（窪地と領域の縁では流れ出ない）、ノードに
届く水は `A_i = R_i + Σ_{j→i} (A_j − E_j)`（標高の高い順に計算）。耕地があり、勾配が `s_max = 0.05` 以下（扇状地と平野。
山の斜面は涵養だけ）で、灌漑する価値がある（`ψ > f_W κ`：供給が平年なら灌漑が天水に勝つ）ノードで、取水 `E_i = min(η A_i, w (1 − ι) C_i m_i)`
（`η = 0.3`：通る地下水のうちカナートと井戸が捕える割合、`w = 0.8 m/年`：灌漑の用水量 8,000 m³/ha）、`γ = E_i / (w C_i m_i)`、
`K_gw = y_irr(s = 1) γ C m / need`。山麓のカナートと砂漠のオアシスの泉（ヤズド、ケルマーン、タバス：水は山に降る）を一つの
仕組みで表す。帯水層の貯留は持たないので、降水が減ればその年に減る（干ばつは地下水にも効く）。実データでは取水はほとんど
需要（耕地）で頭打ちになり、`η` を 0.1–0.5 で変えても総量はほぼ変わらない（流路に沿って何度も取るため）。

**遊牧**：耕地でない陸の飼料はマイアミ・モデルの純一次生産（Lieth 1975）
`NPP = min(3000 (1 − e^{−0.000664 P}), 3000 / (1 + e^{1.315 − 0.119 T}))` g/m²/年（乾物）。閉じた森林（ヒルカニアの森）では
`g` が 600 mm の 1 から 1000 mm の `g_min = 0.3` へ下がる。森林は年平均気温 `T_forest = 8 °C` 以上で満ち、`T_tree = 4 °C`
以下（森林限界より上、高山の夏の牧草地）では無い（P4.1 の見直し）。**乾燥**：使える飼料の割合 `a(P)` は 50 mm の 0 から
200 mm の 1 へ（200 mm 未満の放牧は一時的で、少ない井戸に縛られる。50 mm 以下は放牧の対象外）。**塩の平原**（下）では 0：

    K_past = max(L − C, 0) m · NPP · g(P, T) · a(P) · (1 − salt) · φ_past / F_person

`φ_past = 0.025`（NPP のうち家畜を通して牧畜民の食料になる割合：地上部 × 適正利用 × 搾乳・屠畜。**較正値**、§5）、
`F_person = 10,000 kg/年`（1 人を養う群れ、約 4 TLU × 2.3 t）。50 mm の砂漠で 0.2、300 mm のステップで 1 人/km² 程度。

**塩の平原（カヴィール・プラーヤ・サブハ）**：地下水の流れの終点（最急降下の経路の終わり）が領域の内側の陸のくぼみで、
その集水域が `A_salt = 2,000 km²` 以上、くぼみの降水量が `P_salt = 200 mm` 未満の閉じた盆地では、くぼみから `h_salt = 50 m`
以内のノードを塩の平原とし、遊牧も地下水（塩水）も 0 にする（川の灌漑は残す）。土壌（塩分）のデータがないので地形と気候からの
代わり。実データでダシュテ・カヴィール（ナマク湖）、ルート、ジャズ・ムリヤーン、カラクムの南、メソポタミアの塩の窪地
（ラッザーザ、ナジャフ海）を捕える。砂の海（ルブ・アル・ハーリー、ナフード）は捕えない（未決）。

**漁業**：陸が半分以上のノード（陸揚げ地）から `r_fish = 15 km` 以内の開水面が、最寄りの陸揚げ地に魚を揚げる。大陸棚
（水深 `d_shelf = 50 m` 以下）で `y_fish = 1 t/km²/年`、それより深い所はその 0.2 倍、層 `fish_productivity`（なければ 1）を掛ける
（シナリオはウルミア湖 0：高塩分でアルテミアだけ、ヴァン湖 0.2：ソーダ湖で魚はタレク 1 種）。川は水路の面積（幅 × 長さ）あたり
`y_river = 5 t/km²/年`、最寄りのノードに揚げる。魚 1 kg は穀物 0.3 kg 相当（エネルギー）。`K_fish = 0.3 Σ 収量 × 面積 / need`。
湿地（メソポタミア南部）は水域として表していないので含まれない（未決）。水域は世界ごとに一度、開始時の水位で求める。

**都市の糧食**（地物 `cities`。都市の `population` を都市人口 `U_c` とし、他所で育った食料が要る）：各ノードの食料生産（上の和）
のうち割合 `τ = 0.2`（地代・税・市場）が都市に出せる。ノードから都市 c への到達のしやすさは `a_ic = exp(−c_ic / λ_g)`
（`c_ic` は経路グラフでのノードから都市への最安の費用：道路、下りの川、海。`λ_g = 150 km 相当`）、都市の間では引力 `U_c a_ic`
で分ける：

    o_ic = τ K_i a_ic · U_c a_ic / Σ_c' U_c' a_ic'
    I_c  = min(U_c, Σ_i o_ic)        都市 c の輸入（人）
    X_i  = Σ_c o_ic I_c / Σ_j o_jc   ノード i の輸出

収容力の総和は変わらない（移すだけ）。経路が切れたり高くなったりすると（戦争、川の封鎖、道路の付け替え）`c_ic` が上がって
都市の輸入が減り、都市が飢える。費用は経路グラフごとに一度（逆向きのグラフで都市からの Dijkstra）。表 `provisioning`
（都市ごとの輸入と供給元の収穫係数）。交易の系（§3.5）の重力モデルの流れとは別の計算だが、同じ経路グラフを使う。

**その年の食料**：収穫の係数 `ε`（対数正規、平均 1、対数の標準偏差 0.15、一辺 200 km の気候セル）、人手：

    F = need · [ε (K − I) min(1, P_pop / (ℓ (K − I))) + ε_I I],   ℓ = 0.25

`ε_I` は都市の供給元の輸出で重みをつけた収穫係数。`food_ratio = F / (need · P_pop)`、`surplus = max(0, F − need · P_pop)`。
出力：`carrying_capacity`、`food`、`food_ratio`、`surplus`、`capacity_sources`（`CapacitySources`：上の各項のノードごとの値）、
`harvest`。表 `production` は源ごとの総和（`rainfed`、`irrigated`、`groundwater`、`pastoral`、`fish`、`urban_imports`）。

**干ばつ**は気候に依る全ての収容力に効く：天水（`f_W`、`κ`）、地下水の涵養（降水）、遊牧（NPP）、川の灌漑（`irrigation_supply`）。
漁業は変えない。都市の糧食は供給元の収容力を通して効く。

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

単位は「平らで乾いた低地を歩く 1 m」。`c = f_land c_land + (1 − f_land) c_water(d)`、
`c_land = exp(3.5|s|) · (1 + 0.25 max(0, z − 1000)/1000) · (1 + 0.5 clip((150 − P)/150, 0, 1))`。
`s` はノードの勾配（周りの三角形の |∇z| の面積平均。Tobler の歩行関数の指数）。

**水深に依る水上の費用**（P4.1）：`d` は層 `water_depth`（ノードの水の部分の平均水深）。

    c_water(d) = c_shallow                                                     d < d_draft
               = c_sea + (c_shoal − c_sea) clip((d_open − d)/(d_open − d_draft), 0, 1)   d ≥ d_draft

`d_open = 10 m` 以上は外洋の帆走（`c_sea = 0.25`）、喫水 `d_draft = 1 m` から 10 m までは浅瀬・水路を測りながら（`c_shoal = 0.5`
まで）、喫水未満は船が浮かばず干潟・葦原・塩田を歩く（`c_shallow = 3.0`、どの乾いた平地より高い）。`water_depth` がなければ水は
全て 0.25（P4 と同じ）。**別々の水域は間の陸でしか隔てられない**：ペルシア湾からカスピ海への経路は間の陸の費用を払う（長い弧も
費用場を弦に沿って積分する、§3.9）。カスピ海の舟は湖の中では使える。実データ（300 年）：海岸のノード（陸と水が混ざる）の
水の部分の水深の中央値は海 5.4 m、カスピ海 3.5 m（低水位で浅い棚が岸）、喫水未満は海 4%、カスピ海 21%。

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

### 3.10 川の水理と船（P4.1、`features.river`、`data.rivers`）

- 川の各辺は制御点ごとに幅・流量・**水深・流速**のプロファイルを持ち、弧長で補間する（契約は `docs/p2-contracts.md`）。
- 水理幾何（Leopold & Maddock 1953 の形、Moody & Troutman 2002 の全球の係数）：`w = 7.2 Q^0.5`、`d = 0.27 Q^0.39`、
  `v = Q/(w d) = 0.514 Q^0.11`（`b + f + m = 1`、`a c k = 1`）。GRWL の実測の幅があるところでは連続式 `w d v = Q` を保って
  `Q/w` を `f : m` で水深と流速に分ける：`d = c (a Q/w)^{f/(f+m)}`。例：Q = 700 m³/s、GRWL 191 m のクラ川で 3.5 m、1.06 m/s。
  定数は `RiverOptions`（`width_a`、`width_b`、`depth_c`、`depth_f`）と `HydraulicGeometry`。
- **観測されない河道**：HydroRIVERS の流量（WaterGAP の自然流量の長期平均）は乾燥した内陸流域で砂漠へ数百 m³/s を流す
  （カラクムを横切るテジェン–ムルガーブ 400 m³/s、ハームーンへのヘルマンド 510 m³/s、アラビアのワジ、カレ・シュール、アトレク）。
  水深だけで判定しても、406 m³/s なら水深 2.8 m で航行できてしまう。GRWL は平均流量で幅 30 m 以上の川を全て写すので、GRWL が
  制御点の 20% 未満でしか川を見ない辺で水理幾何の幅（中央値）が 30 m を超えるものは、一時的な河道・砂漠で失われる・分水される
  とみなし、流量を幅 30 m の流量 `(30/7.2)^2 = 17 m³/s` に抑える（水深 0.8 m、航行不可）。実データで 49 辺（性質
  `discharge_capped = 1`、`RiverData.capped`）。**幅は抑えない**：幅は川が持つ河道（自然流量の水理幾何の幅、GRWL があれば
  その幅）のままで、灌漑の作用（幅 50 m 以上の川が灌漑する、§3.7）と渡河はそれを使う。抑えた流量で水深と流速だけを求める
  （`w d v = Q_capped`）。P4.1 の最初の版は幅も 30 m にしてしまい、川の灌漑の耕地が 15,729 → 13,334 km² に減っていた
  （カラ・チャイ／コム川 約 1,420 km²、ゴルガーン・アトレク 約 260、ザーヤンデ川 約 50、ヘルマンド下流）。灌漑の判定は幅のまま
  にした（流量で判定する方が物理的だが、P4 の作用の契約と閾値の根拠（幅 50 m）を変えないため。流量に換えるなら 50 m に当たる
  Q = 48 m³/s）。GRWL は現代のもの（ダムと取水も川を細らせる）なので、ジャッラーヒー川のように
  古代には流れていた川も含まれうる（未決）。`RiverOptions(grwl_min_width=30, unobserved_factor=1, min_observed_fraction=0.2)`。
- **航行**は水深で決める：喫水 `Boats.draft = 1 m` 以上（幅 50 m の規則をやめた）。実データで船の弧は 15,730 → 11,580。
- **船の費用**は旅の時間：下り `φ u_walk / (u_b + v)`、上り `φ u_walk / max(u_b − v, u_tow)`（1 m あたり、陸の単位）。
  `u_b = 1.0 m/s`（静水での川舟、1 日 30–40 km）、`u_tow = 0.4 m/s`（岸からの曳航、1 日 15–20 km）、`u_walk = 1.1 m/s`
  （陸の単位が表す荷を負った徒歩、隊商で 1 日 25–30 km）、`φ = 0.2`（同じ速さで荷を運ぶ労力の舟／駄獣の比。ディオクレティアヌスの
  価格令（301 年）の陸 : 川 : 海の運賃はおよそ 30 : 5 : 1）。v = 0.5 m/s で下り 0.15、上り 0.44（P4 の 0.1 / 0.4 と同程度）、
  流れの速い川ほど下りが安く上りが高い。岸の地形の費用は使わない。パラメータは `RiverEffect(boats=Boats(...))`。
- 渡河は幅の規則のまま（浅瀬か渡し船かの違いは基本費用 1000 m に含める。水深で分ける根拠が弱いので変えない）。
- 実データの確認：トゥース→アルタクサタの最安経路は P4 ではカラクムの河道 211 km と西へ 442 km を舟で行った。いまはカラクム・
  カレ・シュール・アトレクのどこにも舟を使わず（舟はクラ・アラス川の約 470 km だけ）、ゴルガーン湾からクラ河口へカスピ海を渡る
  （長い弧 616 km の多くが海上）。逆向きも同じ。

### 3.11 水域と水位（P4.1、`data.water`）

海と湖は種（seed）と**水位の層**（`sea_level`、`lake_level.<名前>`、m、時間に依ってよい）を持つ `WaterBody`。底の標高 `z_b`
（ETOPO 2022：陸の地形と海・湖の水深）で、水位 L の水域は `z_b < L` のセルのうち種を含む連結成分（4 近傍）、水深は `L − z_b`。
海を先に、順に満たす（先の水域が取ったセルは取らない）。種が水位より高ければ干上がる。よって**海岸線は固定でない**：
カスピ海が下がれば大陸棚が出て、海が上がればメソポタミアの低地が沈み（+2 m で湾が西へ 46.6E まで）、海面下の陸（カスピ海の
低地）は水域につながる時だけ沈む。メッシュの節点へは面積重みの平均で射影する：`land_fraction = 1 − 水の割合`、
`water_depth` = 水の部分の平均水深。両方とも水位の層の**派生層**（`DerivedLayer`、`docs/p2-contracts.md` の `layers.names` の節）なので、`layers.override("sea_level", ...)`
で海岸が動く。出所は点ごとに受け継ぐ：水のある点はその水域の水位の層の履歴（`Override`・介入を含む）の後にモデル、乾いた陸は
モデルだけ。よって海面の上書きは沿岸のノードの収容力の出所と飢饉の原因（`land_fraction`、仮定があるときだけ原因に出す）に
現れる。シナリオの仮定の水位（ウルミア、ハームーン）は種類 `OVERRIDE` の層にしたので同じく原因に出る。状態は水位の組ごとに
メモリとディスク（`cache/fields/water-*.npz`、鍵はメッシュ・ETOPO の製品・水域・水位と水の計算の版 `WATER_VERSION`。
塗りつぶしや合成の底を変えたら版を上げる。`PROCESSING_VERSION` とは独立）に保存。
メッシュに埋め込んだ海岸線（NE）はそのまま（埋め込みは選択肢として残る）。`StudyAreaConfig(water_bodies=..., water_levels=...)`、
水域がなければ NE の陸の割合（P3 と同じ）。

**平らな湖面**：ETOPO は一部の湖で底でなく**湖面**を持つ（ウルミア 1268 m、ヴァン 1647.5 m：何千セルも 10 cm 単位で平ら）。
そうした湖（`surface` を与えた水域）では、湖面から `surface_tol = 2.5 m` 以内で種につながるセルを現代の湖とし、岸からの距離に
比例する深さを文献の平均水深に合わせた合成の底を置く。ウルミア：湖面下の平均 1 m（20 世紀の水位 1274 m で平均約 6 m、Kelts &
Shahrabi 1986）。ヴァン：平均 171 m（最大 451 m、Degens et al. 1984。合成の底の最大は 499 m）。

サーサーン朝の設定（`scenarios/sasanian.py` の `WATER_BODIES`、`WATER_LEVELS`）：

| 水域 | 水位（m） | 根拠・不確かさ |
|---|---|---|
| 海（ペルシア湾・オマーン湾） | 0 | 現代の平均海面（仮定。後期完新世の湾の海面の差は 1–2 m 程度） |
| カスピ海 | 180 年 −32、550 年まで −32、650 年に −29、以後 −29（線形） | Leroy et al. 2022（Geomorphology 403, 108136, §3.1）：180 年頃 −32 m。180–450 年はデータなし（「慎重に、下降」）。中期サーサーン朝の低水位 −31.5〜−32 m（5 世紀のタンミーシェの長城の終端 約 −31.5 m、6 世紀のデルベントの長城は −33.8 m まで海へ延びる、ゴルガーン湾のコア）、さらに低かった可能性（クラ川デルタの欠層 −42〜−37 m、cal AD 436–651、Hoogendoorn et al. 2005、留保つき）。後期サーサーン朝〜直後の中程度の高水位 −28.5〜−29 m（6–8 世紀）。2014 年は −27.4 m。550 年以前の不確かさ −42〜−28 m |
| ウルミア湖 | 1274 | 1995 年以降の低下の前の 20 世紀の水位（約 1274 ± 3 m、記憶による。要確認）。古代の水位は知られていない（仮定） |
| ヴァン湖 | 1647.5 | ETOPO の湖面。後期完新世は今日の ±10 m 程度（記憶による。要確認） |
| ハームーン | 474 | ETOPO は干上がった底（470.5 m、平ら）。満ちたハームーンは深さ 1–3 m（記憶による）。474 m で研究領域内に約 1,100 km²、平均 2.1 m（仮定 ±2 m。476 m なら約 7,000 km²） |

小さな湖（バフテガーン、マハルー、北緯 40 度より北のセヴァン）と現代のダム湖（サルサール、アサド、モースル、カールーンのダム：
ETOPO では平らな湖面が谷底の代わりにある。標高の層はそのまま）は陸として扱う。実データ（300 年）：海 241,800 km²（平均 76 m）、
カスピ海（領域内）134,200 km²（373 m）、ウルミア 4,400 km²（6.0 m）、ヴァン 3,300 km²（171 m）、ハームーン 1,100 km²（2.1 m）。
NE の陸の割合との差は平均 0.03、0.5 を超えて違うノードは 288（主にカスピ海の低水位で出た岸と湖）。水の状態の計算は初回 3.4 秒
（格子の射影の構築）、以後はキャッシュから。HYDE の製品の鍵（`hyde35`）と `PROCESSING_VERSION` は変えていない（研究領域は
HYDE の生ファイルなしでキャッシュから読めた）。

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
- **層**：研究領域の層に水位の層（§3.11）と `fish_productivity`（`FISH_WATERS`：ウルミア 0、ヴァン 0.2）。
- **系**：生産（源ごと、§3.1。較正項なし）、人口動態（ユスティニアヌスのペスト 541–544 年、年 5%）、局所交換、移住、交易、政体、
  戦争（戦争の仮定：337–363、502–506、527–531、540–562、572–591、602–628 年）。
- **初期状態**：実行の開始年 `t0` の HYDE の人口（`PopulationEnvelope` なら lower と upper の間を q で）。
- **干ばつ**（`Drought`）：メソポタミア（38–48E、29–38N）で 500–530 年、降水量と灌漑供給を ×0.7（`drought_factor`）。

## 5. 較正と検証（実データ、seed 1、2026-12-13、P4.1）

**診断（P4 のモデル、200 年）**：較正項 `K_res` は 284 万人（ΣK 1,184 万の 24%）。HYDE / 0.9 に足りない分を地域別に見ると、
イラン高原の中央 65 万、メソポタミア 36、アルメニア 33、ザグロス 31、シリア・アラビアの砂漠 25、ジャズィーラ 19、
ペルシア湾岸 18、カスピ海南岸はわずか 3（12%）。原因別では、降水量 250 mm 未満の耕地（カナート・オアシス）107 万、
湿った土地（作付け強度、森林）48 万、寒い土地 13 万、都市 5 万。HYDE は耕地あたりモデルの約 2 倍の人を載せている。
カスピ海南岸は地域全体では収容力が過大（K / 目標 1.94）で、足りないのは人口の密な少数のノードだけだった
（レイとゴルガーン、カスピ海の縁）。よって「湿った海岸の過小評価」は気温・収量の形ではなく HYDE の人口の集中の問題で、
米・森林の仕組みを入れても地域の総量は改善しない（森林は放牧を減らす方向にだけ入れた）。

**較正**（P4.1）：較正項をなくし、大域のパラメータ 2 つだけを動かした。源ごとの全てのパラメータを文献の値に置いた後、
`(y_max, φ_past)` の格子で、開始時の ΣK を HYDE / 0.9 の近くに保ちつつ地域ごとの `log(K / 目標)` の rms を最小にすると、
最適は平ら（rms 0.34 付近）で `y_max ≈ 0.012`、`φ_past ≈ 0.02`。ところがこの値では動態が収容力の約 75% に落ち着く
（飢饉・戦争・疫病が人口を K より下に保つ）ため、総人口が 700 年に HYDE の 0.70 倍まで下がった（710 → 613 万人）。
そこで両方を 1.25 倍し **`y_max = 0.015`、`φ_past = 0.025`** とした（ΣK = 1,116 万人 = 1.26 × 目標）。`y_max` は文献の
乾地の小麦の値（総収量 1–1.5 t/ha、種籾と休閑を引いて約 0.02）よりまだ低い。HYDE の耕地を全部使うと耕地あたり
人口が足りないので、低い `y_max` は「HYDE の耕地は実際の耕作地より広い」ことの代わりでもある（未決）。

**収容力の地域別**（200 年、百万人。目標 = HYDE / 0.9。`scripts/p4_run.py`、図 `p41_capacity_sources_300.png`、
`p41_capacity_mismatch_200.png`。見直しの修正（乾燥・塩の平原・森林限界、河道の幅を保つ流量の上限、`L − C` の放牧地）の後）：

| 地域 | HYDE | K | K / 目標 | 不足 | 天水 | 灌漑 | 地下水 | 遊牧 | 漁業 | 都市（輸入 − 輸出） |
|---|---|---|---|---|---|---|---|---|---|---|
| アルメニア・アゼルバイジャン | 1.34 | 2.03 | 1.36 | 0.22 | 0.79 | 0.25 | 0.59 | 0.47 | 0.00 | −0.07 |
| イラン高原の中央 | 1.30 | 1.08 | 0.75 | 0.56 | 0.31 | 0.16 | 0.31 | 0.31 | 0.00 | −0.00 |
| ザグロス | 1.03 | 1.29 | 1.12 | 0.21 | 0.36 | 0.08 | 0.43 | 0.45 | 0.00 | −0.04 |
| ジャズィーラ | 0.91 | 1.42 | 1.40 | 0.19 | 0.56 | 0.34 | 0.38 | 0.20 | 0.00 | −0.06 |
| メソポタミア | 0.71 | 0.71 | 0.89 | 0.42 | 0.04 | 0.29 | 0.08 | 0.09 | 0.00 | +0.20 |
| その他 | 0.56 | 0.73 | 1.17 | 0.18 | 0.20 | 0.03 | 0.20 | 0.32 | 0.00 | −0.02 |
| ファールス・ケルマーン | 0.51 | 0.89 | 1.57 | 0.04 | 0.06 | 0.01 | 0.31 | 0.51 | 0.00 | −0.01 |
| シリア・アラビアの砂漠 | 0.38 | 0.34 | 0.82 | 0.22 | 0.00 | 0.01 | 0.10 | 0.23 | 0.00 | −0.01 |
| ホラーサーン | 0.37 | 0.74 | 1.78 | 0.01 | 0.06 | 0.03 | 0.26 | 0.37 | 0.00 | +0.00 |
| カスピ海南岸 | 0.25 | 0.65 | 2.33 | 0.02 | 0.34 | 0.09 | 0.10 | 0.12 | 0.02 | −0.01 |
| ペルシア湾岸 | 0.23 | 0.24 | 0.93 | 0.13 | 0.01 | 0.00 | 0.07 | 0.11 | 0.04 | +0.01 |
| スィースターン・マクラーン | 0.22 | 0.42 | 1.68 | 0.03 | 0.01 | 0.01 | 0.14 | 0.25 | 0.01 | −0.00 |
| フーゼスターン | 0.16 | 0.29 | 1.60 | 0.01 | 0.01 | 0.11 | 0.10 | 0.06 | 0.01 | +0.01 |
| 計 | 8.00 | 10.82 | 1.22 | 2.24 | 2.76 | 1.44 | 3.05 | 3.49 | 0.08 | 0 |

（「不足」はノードごとの `max(目標 − K, 0)` の和。P4 の不足は上の診断の値。）ノードの `Σ|K − 目標|` は P4（較正項なし）
5.79 M、`y_max = 0.012` で 5.31 M、見直し前 6.56 M、いま 6.42 M。灌漑はいま 1.44 M（見直し前 1.21 M）：流量の上限で河道の
幅まで 30 m にしていた誤りを直し、コム川・カラ・チャイ・ザーヤンデ川などの川の灌漑が戻った（高原の中央 0.01 → 0.16 M）。

**砂漠の収容力**（見直しの 6、人数で。200 年、千人、HYDE / 0.9 に対する超過）：

| 地帯 | 目標 | K（前） | 超過（前） | K（後） | 超過（後） | 超過の主な源（前 → 後） |
|---|---|---|---|---|---|---|
| ダシュテ・カヴィール | 14 | 58 | 46 | 27 | 18 | 遊牧 49 → 21 |
| ダシュテ・ルート | 9 | 45 | 36 | 28 | 20 | 遊牧 33 → 17、地下水 13 → 12 |
| カラクム（北緯 37.3 度以北、低地） | 69 | 257 | 188 | 231 | 163 | 遊牧 165 → 139 |
| シリア・アラビアの砂漠（P < 150 mm） | 275 | 264 | 142 | 126 | 48 | 遊牧 231 → 93 |
| 降水量 < 150 mm の全て | — | — | 307 | — | 140 | 遊牧 |

K が目標の 10 倍を超えるノード（前 3,307、後 2,916）の K は 792 → 632 千人、うち遊牧 399 → 251、残りは漁業（44）と都市の
輸入（HYDE が都市の人口を都市のノードに置かない所）。超過の総量（4.47 → 4.18 M）の大半は砂漠ではなく降水量 200–700 mm の
土地にあり（その帯で超過 3.1 M、不足 1.0 M）、地域の中での人口の置き方の違い（HYDE は谷と都市に集め、モデルは地下水と遊牧で
広げる）による。カラクムはトルクメンの遊牧の土地で、降水量 200 mm 前後なので残した。**カスピ海の帯**：低地（標高 < 100 m）
は K 443 千人に対し目標 143 千人で過大。足りないのはアルボルズの斜面（標高 500–2,800 m、目標 585 千人に K 297 千人。
HYDE の耕地は 0.1–4% しかない）で、森林の減少は効いていない（森林限界の修正は 2,500 m 以上の牧草地を戻すだけ）。米や湿った
作付けではなく、HYDE が耕地の少ない山の斜面（テヘラン・カラジ・ガズヴィーンの北）に人を置いていることによる。西ザグロスの
山麓（北緯 32–35.5 度、標高 200–1,200 m）は K 215 千人に目標 131 千人で地域としては過大、赤いのはメソポタミアの縁
（バグダード周辺の耕地のうち灌漑されない部分：降水 150–220 mm で天水は 0）。

**y_max と φ_past**：P4.2（生計ごとの生産関数と労働の配分）で収量の式を作り直すので、ここでは較正し直さず `y_max = 0.015`、
`φ_past = 0.025` のまま（乾燥と塩の平原で ΣK は 11.28 → 10.82 M、目標の 1.22 倍）。トレードオフ：`(0.012, 0.02)` はノードの
食い違い 5.31 M で最良だが人口が 700 年に HYDE の 0.70 倍、いまの値は 6.42 M で 0.83 倍。

**総人口**（百万人、各世紀の年始。`scripts/p4_run.py`。括弧内は P4）：

| 年 | モデル | 干ばつ | HYDE base | lower | upper | モデル / base |
|---|---|---|---|---|---|---|
| 200 | 8.00 | 8.00 | 8.00 | 2.47 | 13.53 | 1.00 |
| 300 | 7.88 (8.76) | 7.88 | 8.44 | 2.86 | 14.03 | 0.93 |
| 400 | 7.86 (8.79) | 7.86 | 8.41 | 3.09 | 13.73 | 0.93 |
| 500 | 8.11 (9.09) | 8.11 | 8.40 | 3.33 | 13.46 | 0.97 |
| 600 | 6.71 (7.56) | 6.32 | 8.43 | 3.60 | 13.27 | 0.80 |
| 700 | 7.19 (8.14) | 6.94 | 8.70 | 3.97 | 13.43 | 0.83 |

どの世紀も HYDE の lower–upper の範囲内で、base の 0.80–0.97 倍。P4 より 10–12% 低い：較正項（どこでも人口を支えた）が
なくなり、収容力が人口のいない所（遊牧・地下水の乾いた土地）に移ったため。541 年のペストの落ち込み（HYDE にない）の後の
回復も遅い。3 シード（100–102）の 700 年は 7.16 / 7.19 / 7.19 M（5/50/95%）。開始の年の飢饉（200 年、3,848 ノード、
30 万人）は HYDE の人口が局所の K を超えるノード（飢饉のノード全体で人口 / 収容力 = 1.99）から始まるため。
（因果ログのこの原因は、ノードの比の人口重みの平均が K ≈ 0 のノードで 1e299 になっていたので、飢饉のノード全体の
人口 / 収容力に直した。）

**政体**（500 年）：サーサーン朝 569 万人、税 73,900 t/年（うち交易 8,500 t）、兵 49,200。ローマ（領域内）197 万人、税
28,800 t、兵 19,200。砂漠 45 万人。

**交易**（平均の流れ、t/年）：クテシフォン–イスタフル 4,220、カラクス–クテシフォン 4,220、クテシフォン–グンデーシャープール
3,850、クテシフォン–ハマダーン 3,300、アミダ–クテシフォン 3,030。都市の糧食（§3.1）で都市の需要が後背地からの輸入に
なり、流れは P4 の約 1.5–2 倍。経路の利用は川 4,650 万、陸 1,380 万、道路 1,130 万 t·km/年。舟運は水深で絞られ、
ティグリス・ユーフラテス・カールーン・クラ・アラスとアムダリヤに限られる（`p41_river_depth.png`）。トゥース–アルタクサタは
カラクムを舟で行かず、ゴルガーン湾からカスピ海を渡る（§3.10）。

**干ばつ − baseline**（千人）：510 年 −516、530 年にローマ −236、サーサーン −369、砂漠 −65（計 −671）、600 年 −393、700 年
−252。干ばつは天水の降水量・灌漑の供給・地下水の涵養（同じ降水量の層から）・遊牧（NPP と乾燥）に効く。河川の流量（舟運）
には効かせていない（経路グラフを作り直さないため）。89 の事象の原因に上書き `mesopotamian_drought` が現れる。

**時間**（Apple Silicon、1 プロセス）：500 年の実行が 64–66 秒（局所交換 18、作用と経路グラフ 18、生産 14.5、移住 9.7–11.1、
交易 1.7、人口動態 0.8）。生産は P4 の 5 秒から 14.5 秒に（都市の供給の Dijkstra は経路グラフごとに一度、水の状態は
キャッシュ。毎年の地下水の経路づけと遊牧が主）。最初の実行は ETOPO から水の状態を作るので +3.4 秒。
`p4_run.py --sweep 3` 全体で 406 秒（うち収容力の表 51 秒）。

**図**（`data/cache/figures/`）：`p4_population_{300,500,700}.png`、`p4_trade_routes.png`、
`p4_drought_diff_{530,600}.png`、`p4_population_trajectory.png`、P4.1 の `p41_river_depth.png`（川の水深と航行）、
`p41_water_depth.png`（水深、カスピ海 −32 m）、`p41_capacity_sources_300.png`（源ごとの収容力）、
`p41_capacity_mismatch_200.png`（HYDE との食い違い）。実行の出力は `data/cache/runs/p4/{baseline,drought}/`。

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
| 生産（源ごと、解析解） | `tests/systems/test_production.py`：`test_suitability_factors`（台形・作付け強度・マイアミ）、`test_rainfed_capacity_and_food`、`test_wet_lands_are_cropped_every_year`、`test_irrigation_supply_and_tech`、`test_groundwater_routing_down_a_chain`、`test_downslope_receivers_on_a_tilted_plane`、`test_groundwater_irrigates_the_piedmont_from_the_mountain_rain`（水収支、干ばつ）、`test_pastoral_capacity`（森林も）、`test_fish_are_landed_within_range`（深い水も）、`test_cities_are_fed_from_their_hinterland_and_capacity_is_conserved`、`test_a_dearer_route_starves_the_city`、`test_harvest_noise_has_mean_one_and_is_shared_by_cells` |
| 川の水理と船 | `tests/data/test_rivers.py`：`test_depth_and_velocity_by_continuity`、`test_rivers_grwl_does_not_see_are_capped`。`tests/features/test_river_effect.py`：`test_downstream_is_cheaper_than_upstream_on_an_embedded_stem`（時間の式）、`test_navigability_follows_depth_and_boats_follow_the_current`、`test_boat_arcs_cost_travel_time_whatever_the_banks`、`test_a_narrow_reach_has_no_boats_but_still_costs_to_cross`（水深が喫水に届く所から） |
| 水域・水位・派生層 | `tests/data/test_water.py`：`test_bodies_fill_from_their_seeds_only`（海面下でもつながらない窪地は陸、干上がり、合流）、`test_land_fraction_and_depth_follow_level_overrides`（キャッシュも）、`test_a_flat_dem_lake_gets_a_bed_of_its_mean_depth`、`test_disconnected_bodies_are_not_crossable_by_water`、`test_water_cost_by_depth`。`tests/layers/test_derived.py` |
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
- **較正項 `K_res` は削除**（P4.1、所有者の決定）。代わりに地下水・遊牧・漁業・作付け強度・都市の糧食を仕組みとして入れ、
  較正は物理的な意味のある大域のパラメータ（`y_max`、`φ_past`）だけ（§5）。
- **耕地は固定**（開始年の HYDE）。気候の変化（CHELSA の世紀ごとの値）は収容力に効くが、耕地の拡大・放棄はモデル化しない。
- **経路グラフは世界が変わるときだけ**作る（河川の作用が約 6 秒）。費用の場はその時刻の（介入を含む）層から作るので、
  移動のコストや地形のコストの入力への介入は適用した時刻から効く。時間だけによる変化（CHELSA の降水量の世紀ごとの値、
  シナリオの `when` つきの上書き、たとえば干ばつ）はグラフに入らない：干ばつは収量には効くが、移動のコストには効かない。
- **川の交通の非対称**は隣り合うノードの間では小さい（乗り降りの費用が効く）：舟の 0.1 / 0.4 の係数でも、5 km の隣接間の
  交換の比は約 1.5。遠距離（移住、交易）では大きく効く。
- ウルミア湖（幅 40–50 km）は粗い所のメッシュ（25 km）で 2 要素ほどの幅しかなく、陸の割合が 0.1 を下回るノードがない
  （0.13–0.95、湖の面積と水深は保存される）。湖の岸をメッシュに埋め込めば直る（未決）。
- 時間だけによる水位の変化（カスピ海の −32 → −29 m）は層（`land_fraction`、`water_depth`）には効くが、経路グラフは
  作り直さない（干ばつと同じ扱い）。移動のコストに入れたいときは水位の介入にする（世界が変わるのでグラフも変わる）。
- 未決：都市の規模を後背地の人口から当てはめ直すこと、戦争の結果による境界の移動（P6）、遊牧の移動、疫病の空間的な広がり
  （いまは一様な率）、湿地（メソポタミア南部）を水域として扱うこと、帯水層の貯留（干ばつの緩衝）。
