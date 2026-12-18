# eranshahr のモデルの記述（HEAD 989c18e、ブランチ p2-space の時点）

## 0. この文書について

- **目的**：いまのコードが**何であるか**を記す。史実と比べた評価も、直し方の提案もしない。
- **コードが正**：`docs/*.md`（`p6-borders.md` §13、`plan.md`、`global.md`、`war-onset-survey.md`、`war-weariness-survey.md`）の意図と
  コードが違う所は、コードの動きを書き、食い違いを §17 に並べる。
- **行番号**は HEAD 989c18e のもの（`file:line`）。`border_model.py` は `src/eranshahr/systems/border_model.py`、
  `sasanian_borders.py`・`sasanian.py` は `scenarios/` の下。
- **主なシナリオ**は `ModelledOnset`（`sasanian_borders.py:952-977`）。比べる相手として `Historical`（`sasanian_borders.py:608-656`）と
  P4 の `Baseline`（`sasanian.py:463-537`）にも触れる。
- **パラメータの分類**：
  - 【文献】コードか文書に引用がある（多くは「要確認」の印つき）；
  - 【導出】ほかの数から導いた値；
  - 【仮置】置き方・アドホック；
  - 【上限】上限・下限・閾値・ガード。
- **§13.21 の修正（ブランチ `p6-fixes`、`p6-borders.md` §13.21）**：文書の四つの穴（§17 の 2・4・5・6・9）を直した。
  変わった所は【§13.21】の印をつけて書き直した。行番号は 989c18e のままで、新しいコードの行は関数名で示す。
  旧いモード（Historical、Modelled、ModelledInformation、P4）は変わらない。変わるのは onset の系（`ModelledOnset` と
  一つずつ外す版）だけ。所有者の決定（2026-12-16、検証の後）：(2) の条件の項 `war_weariness_terms` は**既定で切**
  （`ModelledOnsetWearyTerms` が入れる）。(4)・(5)・(6) は入。重み `θ` は足さない（合わせ込みになる）。
- 実行の結果（どれだけ戦争が起きたか等）は書かない。それはコードの性質ではないからである。例外は §15.4 の一つの確認で、
  史実の年表のデータから入口の単位を調べた（シミュレーションは回していない）。

---

## 1. シナリオの系譜と、何が与えられ何が生まれるか

### 1.1 系譜

```
Scenario (scenario/dsl.py)
 └ Baseline (sasanian.py:463)            P4：固定の 3 面（ローマ・サーサーン朝・無主の砂漠）、境界の系なし
    └ Historical (sasanian_borders.py:608)   単位 221 個、Cliopatria の年表を 200–700 で再生（HistoricalBorders）
       └ Modelled (:723)                    年表を分岐（既定 300）まで再生、その後 BorderModel
          ├ ModelledOutcomes (:780)         講和の勝敗だけ史実（WAR_OUTCOMES）
          ├ ModelledP6d / Exhaustion / ... (:788-866)  仕組みを一つずつ切った版
          ├ ModelledSheroe (:885)           シェーローエの疫病 627–629 を足す
          └ ModelledOnset (:952)            onset（開戦の危険率）、ONSET_PARAMS
             ├ ModelledOnsetProduct (:980)  講和を product の形に
             └ ModelledOnsetNo<Term> (:993-1044)  onset の項を一つずつ外す
```

### 1.2 ModelledOnset で、与えられるもの（台本）と生まれるもの（内生）

| 事柄 | ModelledOnset | Historical |
|---|---|---|
| 200–300 年の境界 | **台本**：Cliopatria v0.2.2 ＋手で選んだ出来事 `CURATED`（`sasanian_borders.py:246-392`）を再生（`HistoricalBorders`、`systems/borders.py:341-447`）。300 年以降の年表の変更は `until=300` で捨てる（`borders.py:133-136`） | 200–700 年すべて台本 |
| 300 年に存在する政体 | 年表の 300 年の状態から：サーサーン朝、ローマ、アルメニア、ラフム朝、アディアベネ（＋無主 `polity:none`）（年表データで確認、§15.4） | 年表どおりに生まれ消える（エフタル、ウマイヤ朝なども） |
| 300 年以降に新しく生まれる政体 | 内生：反乱国（離反、§10.8）。外から：ラーシドゥーン（633 年、入口、§15） | 台本 |
| 従属の関係 | **台本**：300 年までに状態に入った `Relation` が日付つきで残る（アルメニア→ローマ 299–363、ラフム朝→サーサーン朝 270–602、`sasanian_borders.py:188-193`）。300 年以降に始まる関係（ペルサルメニア 387、ガッサーン朝 529）は年表の変更とともに捨てられ、入らない | 台本 |
| ローマ–ペルシアの戦争 | **内生**：onset の危険率（§10.10）と休戦の再開（§10.9）。`WARS` のフックは使わない（`sasanian_borders.py:962-976`） | **台本**：6 つの戦争 `WARS`（`sasanian.py:337-347`）。戦争の系の圧力だけを生み、境界は動かさない |
| 300 年以前の 5 つの戦争 | 戦わない。競合 `R` の初期値にだけ入る（`ROME_PERSIA_BEFORE`、`sasanian_borders.py:895-904`；`border_model.py:1872-1881`） | ― |
| アラブの征服 | **台本（フック）**：`ARAB_CONQUEST` = 633–652、ラーシドゥーン対サーサーン朝（`sasanian_borders.py:681-689`）。開戦の時と組と上限の終わりは台本。講和の時期と割譲は内生 | 台本（年表） |
| 戦争の進行・講和・割譲 | 内生（野戦軍、信念、交渉、§10） | 台本 |
| 継承の危機・離反・内戦 | 内生（確率、§10.8）。【§13.21】内戦も戦争の圧力（死と流出）を生む | なし |
| 首都 | 【§13.21】台本（300 年の首都、`CAPITALS`）＋内生（失えば最も人口の多い単位へ移る、反乱国は最も人口の多い単位） | なし |
| 要塞 | 台本：9 都市を要塞と置く（`FORTRESSES`、`sasanian_borders.py:661-674`） | 使わない |
| 外部の兵力 | 境界の入力：ローマとラーシドゥーンの `external_strength` ~ 一様(10,000, 40,000)（`sasanian_borders.py:175-178`） | 表に記すだけ |
| 疫病 | 台本：ユスティニアヌスの疫病 541–545（`sasanian.py:350-356`） | 同じ |
| 気候・土地利用・初期人口 | 外から（CHELSA、HYDE） | 同じ |

### 1.3 実行の範囲

`Members`（`sasanian.py:723-754`）の既定で `t0 = 200`、`t1 = 700`。`simulate` は `t1 + 0.5` まで回す（`sasanian.py:623`）。
分岐 `branch = 300`（`sasanian_borders.py:731`）。

---

## 2. 実行ループ・時刻・順序・乱数

### 2.1 ループ（`engine/simulation.py:236-248`）

各時刻 `t` で次を行う。

1. 介入を当てる（シナリオは介入を持たない：`scenario/dsl.py:78-80`）；
2. スナップショットを取る；
3. 経路グラフの入力の変化を見る（`_watch_graph`）；
4. その時刻に当番の系を全体の順序で走らせる。

各系は文脈 `SystemContext` を受け取る（`engine/system.py:117-200`）。文脈の中身：
- 効果を当てた層、経路グラフ；
- 宣言した状態だけ：`inputs` はその時刻の値、`lagged` と `optional` は最後に書かれた値；
- 自分の乱数の流れ；
- `dt = step`（`simulation.py:635`）。

### 2.2 刻み

- 1 年：border、production、war、demography、local_exchange、migration、polity（`systems/__init__.py:3-16`）。
- 5 年：trade（`systems/trade.py:283`）。
- 時刻は天文年の実数。年より細かい暦はない（`core/time.py`）。

### 2.3 一年の中の順序（`system_order` で確かめた）

```
borders(BorderModel) → production → war → demography → local_exchange → migration → polity → trade(5年ごと)
```

順序を決める辺（`engine/scheduler.py:97-139`）：
- `borders` は `before=(production, …, war)`（`systems/borders.py:111-119`）；
- `war` は `before=(demography, migration)`（`polity.py:283`）；
- `polity` は `after=("war",)`（`polity.py:125`）；
- そのほかは読み書きの辺。

**遅れ（lag）**：
- 境界のモデルは、`military_strength`・`surplus`・`population`・`food_ratio` を**前の年の**値で読む（`optional`、`border_model.py:753-756`）。
- 生産は人口を前の年の値で読む（`production.py:1237`）。
- 移住と政体は交易の出力（`urban_pull`、`trade_income`）を最大 5 年遅れで読む。初めは 0（`trade.py:350-351`）。

### 2.4 乱数（`core/rng.py:18-34`、`engine/system.py:168-178`）

- 流れの作り方：`RngStreams(seed).stream(*key)`。鍵を blake2b で `SeedSequence` の spawn key にする。
- 系ごとに一つの持続する流れ（`("system", 名)`）がある。
- 不確かなパラメータは `("param", "<系>.<欄>")` から一度だけ引く。シナリオのパラメータ（`EXTERNAL_PARAMS`）は
  `Scenario.realize`（`scenario/dsl.py:122-`）で引く。
- 境界のモデルは、出来事ごとの**鍵つきの部分流**だけを使う：`("campaign", 戦争, 年, 単位)`、`("battle", …)`、`("peace", 戦争, 年)`、
  `("belief", 戦争, 側)`、`("succession", 政体, 年)`、`("secession", 政体, 年, 単位)`、`("renewal", 根, a, b, 年)`、
  `("onset", a, b, 年)`、`("armies", 戦争, 年)`。
- 乱数が入る所は四つ：
  - 生産の収穫の因子（§4）；
  - 境界のモデルの上の引き；
  - `external_strength` の引き；
  - `PopulationEnvelope` の `hyde_q`（ModelledOnset では使わない）。
- 人口動態、移住、局所交換、交易、戦争の系は決定的である。

---

## 3. 空間・メッシュ・データ・環境

### 3.1 空間とメッシュ

- **単位（セル）**は P1 有限要素メッシュの**ノード**。質量は集中質量 `∫φ_i`（m²、`state/world.py:73-80`）。ラスターのセルはない。
- **研究領域**：38–62°E、25–40°N、LAEA 投影、中心 50°E 33°N（`space/projection.py:36-39`）。
- **解像度**：gmsh で海岸と大河の本流の近くは 5 km、内陸は 25 km（`sasanian.py:241-250`、`data/study_area.py:149-161`）。
  サーサーン朝のメッシュは約 17,886 ノード（`docs/p6-borders.md` §12.3）。
- **海もメッシュに入る**。陸は場 `land_fraction` で表す。

### 3.2 経路グラフ（`space/routing.py`、`space/cost.py:74-94`）

- **有向グラフ**：メッシュの辺ごとに 2 本の弧があり、重さは `長さ·(c_i+c_j)/2`。2 環までの長い弧もある（`graph_rings=2`、`engine/build.py:59`）。
- **地形の費用** `TerrainCost`（平らで乾いた低地を 1/m とする m 相当）：
  - 陸：`exp(3.5|勾配|)` ×（1000 m を超える 1 km ごとに +0.25）×（150 mm/年 未満の乾燥で最大 +0.5）；
  - 深い水（≥10 m）は 0.25/m、喫水 1 m で 0.5、1 m 未満の浅い水は 3.0/m。
- **効果**：
  - 川（`RiverEffect`）：渡河の費用と上り下りの舟の弧；
  - 道（`RoadEffect`）：ホラーサーン街道、`ROAD_COST` 0.5（`sasanian.py:366-381`）；
  - 灌漑（`IrrigationEffect`）。
- **作り直し**：グラフの入力の対数の変化の 99 % 分位が `log(1.2)` を超えたら作り直す（`simulation.py:162-163, 547-569`）【上限】。
  境界が動き、効果が `polities` を読むときも作り直す。

### 3.3 データ層（入力）

| データ | 使い方 |
|---|---|
| HYDE 3.5 | 人口密度（初期人口）、耕地、灌漑率。100 年刻み |
| CHELSA-TraCE21k | 気温 bio01、降水 bio12。世紀ごとのスナップショットを 250…750 年に置き、間を線形補間、外は端で止める（`data/study_area.py:595`、`mesh/fields.py:133-138`） |
| ETOPO 2022 | 標高 |
| Natural Earth | 海岸 |
| HydroRIVERS＋GRWL | **現代の**川の流路（`sasanian.py:11-12`） |
| 水面の高さ | 海 0 m；カスピ海は Leroy et al. 2022 の節点（`sasanian.py:153-161`）；ウルミア・ハームーンは仮定（`sasanian.py:163-179`） |
| Pleiades | 都市の位置と単位の種 |
| 都市の人口 | 手で選んだ値と大きさの級（`sasanian_cities.py`） |
| Cliopatria v0.2.2 | 境界の多角形 |

### 3.4 行政単位（`sasanian_borders.py:428-479`）

- **種**：手で選んだ都市（優先 2）と、期間内に確かめられた Pleiades の settlement/fort/station（優先 1）。
  `D_SEED` = 50 km 以上離す（【仮置】、設計の 50–100 km）。
- **作り方**：経路グラフの費用で単位を作る（`features/units.py`）。陸の割合 < 0.5 は水とする。単位は 221 個。
- **帰属**：区切りの年ごとに、単位の重み（面積×陸の割合）の 0.5 以上を覆う政体を所有者とする（`data/borders.py`）。
- **全球（G5、`scenarios/world_borders.py`）**：全球の閉じた球には `PartitionLayer` の平面が無いので、単位は**メッシュの
  ノードの集合**（`features/node_units.py` の `NodeUnits`。ノードの中線双対のセルの和、ノードの割合は 0/1）。種は Reba et al.
  の都市（優先）と、HYDE の 0 年の人口密度で 150–250 km に縮む間隔の最遠点（`SeedSpacing`）。陸の単位は約 2,000。帰属は
  Cliopatria の多角形にノードの経緯度が入るかの多数決（同じ規則）。史実モードは単位の形を動かさないので、これで足りる。
  境界のモデル（G6）は辺の曲線を要る（`NodeUnits.edge_polyline` は `NotImplementedError`）。詳細は `docs/global.md` §6 G5。
- **全球の疫病（G5）**：アントニヌスの疫病（165–180 年）を地域と同じ `MortalityShock` で、ローマ帝国のその年の単位のノードに
  かける。累積の死亡率はメンバーごとに U(0.07, 0.20) から引く（`scenarios/world_borders.py` の `ANTONINE_MORTALITY`）。

### 3.5 環境（`Simulation._environment`、`simulation.py:422-464`）

環境は系ではない。エンジンが層に効果を当て、経路グラフを作る。時間とともに変わる入力は次のとおり。

- **気候**：CHELSA の世紀補間。ゆっくり変わる。
- **水面の高さ**：カスピ海は 550→650 年で −32→−29 m。
- **シナリオの上書き**：`Drought` は 500–530 年にメソポタミアの降水と灌漑の供給を ×0.7（`sasanian.py:554-577`）。ModelledOnset では使わない。

`IrrigationEffect`：
- `irrigated_fraction = max(HYDE, 0.8·pot·耕地)`。`pot` は 20 km 以内、川幅 ≥50 m、高さの差 ≤30 m（`features/irrigation.py:36-103`）【仮置】。
- ポテンシャルは効果を当てた時刻に一度だけ計算する。

**乱数なし**。

---

## 4. 生産（`ProductionSystem`、`systems/production.py`、1 年）

**状態**
- 読む：前の年の人口；`polity_state`（`tech` のため、`production.py:1238, 1434-1437`）；自分の前の `labour_shares` と `granary`。
- 層：気温・降水（その年）、耕地・灌漑率（**`land_use_year=None` なので開始年 t0 に固定**、`production.py:466, 1300-1303`）、
  標高（t0）、水深、`fish_productivity`。
- 書く：
  - `food`（kg/年/ノード）、`food_capacity` K_f（人）、`food_ratio` φ = food/(need·P)（P=0 のノードでは 1e9）；
  - `surplus`（政体に渡す穀物 kg/年）、`granary`（kg）、`harvest`、`labour_shares`、`livelihoods`；
  - `carrying_capacity` K*（50 年ごと）。

**一年の手順**（`production.py:1818-2024`）

1. **土地のポテンシャル Λ と基準の労働 H°**（`:1412-1656`）。生計は 9 つ：
   - 天水、運河、小川、カナート、夏作、ナツメヤシ（作物）；
   - 牧畜（移牧を含む）、漁労、町。
   主な式：
   - 気温の台形 `f_T(T; 0,8,26,33)`；
   - 水 `f_W = clip((P−150)/400, 0, 1)`；
   - 作物の係数 `crops = tech·soil`；
   - 小川・地下水は流出の経路づけで計算（`:1542-1583`）；
   - 牧畜は Miami NPP（Lieth 1975）から飼料量（`:1009-1014, 1617-1642`）；
   - 漁は岸から 15 km、陸棚 ≤50 m（`:1361-1410`）；
   - 塩の平原は閉じた盆地の底（`:1106-1128`）。
   - Λ は、気候のずれ `max(|ΔP|/150 mm, |ΔT|/3 °C)` が 0.02 を超えたときだけ計算し直す（`:1476-1492`）【上限】。
2. **純のポテンシャル** `ν_k = 1 − 1/r_k − f_k − l_k`。それぞれ種の比、飼料、収穫後の損失（`:1831-1832`）。
3. **人**（`:1846-1850`）：
   - 都市の部屋 `Ū = Σ_c U_c w_ci / A_c`。`U_c` は `founded ≤ t < abandoned` のときの手で選んだ人口；
   - 住む人 `L = min(P, Ū)`；
   - 農の人 `H = σ_pu L + (1−σ_nf)(P−L)`。
4. **労働の配分**：状態の配分から、緩やかな移行 `ds_k/dt = Σ_j ρ_jk(σ_k s_j − σ_j s_k) + ε(m_k − s_k)`（SSP-RK3、`:712-834`）。
5. **出力** `Y = Λ (H/H°)^{1−a}`（`:547-565`）。
6. **収穫の因子**：`gross = ε Y / ν`。そこから損失、種、飼料を引く（`:1872-1880`）。
7. **地代** `θ·produced`（θ = 0.25）の使い道：
   - 地元の非農の人；
   - 次に都市へ。最安の経路で配給し、受け入れやすさは `a_ic = exp(−c/λ_g)`、λ_g = 150 km、8λ_g で打ち切る（`:1706-1757`）；
   - 残りが国の穀物。
8. **穀倉**（`:1901-1919`）：
   - 腐り 10 %/年；
   - `0.25·need·P` まで満たす；
   - φ が 0.8 を下回る分を引き出す。
   - `surplus = 国の穀物 − 蓄えた分`。
9. **K_f**：ニュートン法 3 段（`:837-904`）。**K\***：二分法 60 回（`:923-991`）。

**乱数**：収穫の因子 `ε = exp(σz − σ²/2)`、σ = 0.15。200 km の格子のセルごとに年ごとに独立（`:1761-1777`）。自己相関はない。

**主なパラメータ**（`ProductionParams`、`:292-469`；出典は `docs/p4-engine.md` §3.1。多くは要確認）

| パラメータ | 既定値 | 分類 |
|---|---|---|
| `yield_max` | 0.02 kg/m² | 【文献】Halstead 2014 の範囲に合わせた |
| `irrigated_ratio` ψ | 2.0 | 【文献】 |
| `seed_ratio` | 5, 15, 10, 10, 20, … | 【文献】Halstead, Slicher van Bath, Jursa |
| `post_harvest_loss` | 0.1 | 【文献】FAO 2011 |
| `need` | 250 kg/人/年 | 【仮置】 |
| `rent_share` θ | 0.25 | 【文献】所有者の決定、Rubin 1995 の 1/6–1/3 |
| `elasticity` a | 0.5–0.85 | 【文献】＋判断 |
| `labour_days` | | 【文献】Boserup |
| `work_days` | 100 | 【導出】 |
| `transition_years` | | 【文献】Adams 1981 ほか |
| `forage_per_person` | 10,000 | 【文献】Dahl & Hjort |
| `pastoral_offtake` | 0.011 | 【仮置】較正で下げた |
| `runoff_coefficient` | (0.03, 0.3) | 【仮置】較正で下げた |
| 降水・気温の閾値、塩、漁の係数の多く | | 【仮置】 |
| `granary_size` 0.25、`granary_spoilage` 0.1 | | 【仮置】 |
| `relief_threshold` | 0.8 | 【上限】 |
| `harvest_sd` 0.15、`harvest_cell` 200 km | | 【仮置】 |
| `land_change` | 0.02 | 【上限】 |

**技術**：政体の性質 `tech` を収量に掛ける（`:1522`）。サーサーン朝の実行ではすべての政体が 1.0。
例外は `Baseline` の無主の砂漠の 0.8（`sasanian.py:328`）で、境界のシナリオでは `records` がすべてに 1.0 を与える
（`sasanian_borders.py:406-409`）。時間とともに変わらない。

**生計の表（G4 から）**：生計は `ProductionParams.livelihoods` の表（`systems/livelihoods.py` の `Livelihood`、プラグインの群
`eranshahr.livelihoods`）で決まる。既定は地域の 9 つ（`REGIONAL_LIVELIHOODS`、上の表と同じ順と値。組み直しの前後で P4 と
p6d12 の実行はビット単位で同じ）。`seed_ratio` などの組は「表の列の上書き」（`None` なら表の値）。全球の実行
（`scenarios/world.py`）は `WORLD_LIVELIHOODS`（`systems/livelihoods_world.py`、14 の生計：冬作・灌漑・小川・カナート・水田・
雑穀・根菜・ミルパ・アンデス・ナツメヤシ・遊牧・移牧・狩猟採集・漁）と `world=WorldLandParams()`（全球の規則：作物の有無の層、
夏の雨の割合、ノードの面積の割合の長さ、川の帯の灌漑、人の住んだ範囲）と `state_grain="elite"`（国家の穀物は支配層の世帯が
食べる。`docs/global.md` §4.4）を使う。`world=None`（既定）では全球の規則はどれも働かない。詳細と検証は `docs/global.md`
§6 G4。

---

## 5. 局所交換（`LocalExchange`、`systems/movement.py:316-374`、1 年、demography の後）

- **状態**：P と K_f を読み、P を書く。
- **辺の費用**：長い弧のないグラフの上で、直の弧より安い迂回があればその値（`:141-206`）。
- **式**（後退オイラー法、`:225-313`）：
  - 圧力 `u = P/K`；
  - 調和平均の容量 `Kh = 2K_iK_j/(K_i+K_j)`；
  - 伝導度 `g = D·Kh/c²`；
  - `(diag K + dt L) y = P` を解き、`P_new = K y`。
  - 向き（どちらの費用を使うか）は段の初めの `u` で固定する。
- **パラメータ**：
  - `mobility` D = 1e7 m²/年【仮置】（`docs/global.md` でメッシュの細かさへの依存を要確認とする）；
  - `min_capacity` 1 人【上限】：K < 1 のノードは交換に加わらない。
- **ガード**：負を 0 に切り、総数を保つように縮める（`:300-303`）。CG が失敗したら LU に替える。
- **乱数なし**。

---

## 6. 交易（`TradeSystem`、`systems/trade.py`、5 年）

- **状態**：人口と `city_reference`（開始時の後背地の人口）を読み、`trade_income`（都市ごとの輸出＋輸入、kg/年）と
  `urban_pull`（都市のノードの質量）を書く。
- **式**：
  - 都市の質量 `M_c = pop_c·H_c(t)/H_c(t0)`。`H_c` は経路の費用 50 km 以内の人口；
  - 流れ `T_ab = κ M_a M_b/M_ref · exp(−c_ab/λ)`、κ = 10、M_ref = 1e5、λ = 400 km（`:211-230`）【仮置】。
- **流れは穀物の収支を動かさない**。政体の交易税（コイン、兵は買わない）と、移住の引力の指標にすぎない。
- `border_cost` と `war_closure` は既定 0（`:104`）。【§13.21】ModelledOnset（と一つずつ外す版）では
  `border_cost` = 2.4e5（境を越えるごとの通行税、m 相当：`λ|ε|ln(1+τ)`、ε = −5.03 Head & Mayer 2014、τ = 12.5 % の
  *octava*、【導出・仮置】）、`war_closure` = 0.8（戦争中の二国の交易の 8 割が止まる：Glick & Taylor 2010、【文献、近代の値】）。
  `war_closure` はフック `wars` に加えてモデルの戦争（`model_wars`：再開・onset・内戦）も読む（前はフックが空なら読まなかった）。
  どちらかを境界の状態なしで置くと誤り。
- **交易の流れは穀物を動かさない**：摩擦が変えるのは交易の量（`trade_income`、政体の交易税のコイン）だけで、人口・兵力・
  境界には帰らない（`urban_pull` は都市の質量で、流れに依らない）。
- **乱数なし**。

---

## 7. 人口動態（`DemographySystem`、`systems/demography.py`、1 年）

- **状態**：φ（`food_ratio`）、`harvest`、`war_pressure` w、`polity_state` を読み、人口 P を書く。
- **式**（ノードごと、`:191-228`）：
  1. 立ち上げ（`t < t0 + spin_up`、サーサーン朝では 20 年、`sasanian.py:358`）の間は、飢饉なし、出生 = 死亡；
  2. 飢饉：`d = max(0, 1 − φ/0.8)`、`s_f = exp(−μ_f d dt)`、μ_f = 0.3/年；
  3. 戦争：`s_w = exp(−μ_w clip(w,0,1) dt)`、**μ_w = 0.01/年**（w = 1 で年 1 %）；
  4. 疫病：有効な `MortalityShock` ごとに `(1−rate)^dt`；
  5. `P' = P s_f s_w s_e`；
  6. 出生 `b = b0·min(max(φ,0), 1.5)^0.3`、死亡 `d = b0·max(φ, 0.2)^(−0.5)`、b0 = 0.04、`P'' = P' exp((b−d)dt)`。
- **パラメータ**：
  - b0 0.04【文献】Wrigley & Schofield、要確認；
  - 弾力性 0.3、0.5【仮置】；
  - φ_sat 1.5、φ_min 0.2、φ_f 0.8【上限】；
  - μ_f 0.3、μ_w 0.01【仮置】。
- **疫病**：外から与える打撃だけで、伝染も密度依存もない。
  - ユスティニアヌスの疫病：541–545 に年 5 %、全域（`sasanian.py:350-356`）。
  - シェーローエの疫病：`ModelledSheroe` だけ（`sasanian_borders.py:869-891`）。
- **乱数なし**。

---

## 8. 移住（`Migration`、`systems/movement.py:416-615`、1 年）

- **状態**：P、K_f、φ を読む。任意で w、`urban_pull`、`polity_state` も読む。P を書く。
- **式**：
  - 出る割合 `rate = m_f·max(0,1−φ/0.8) + m_w·clip(w,0,1)`、m_f = 0.5/年、m_w = 0.05/年【仮置】；
  - 出る人 `leave = P(1−e^{−rate·dt})`；
  - 引力 `A_j = K_j max(0, 1−P_j/K_j) + β U_j`；
  - 費用 `c` の打ち切りダイクストラ（λ = 150 km 相当、3λ まで）で、`A_j e^{−c/λ}` に比例して配る（`:545-590`）。
- **上限**：出る人が 50 人以上の源のうち、多い順に最大 4000 の源だけ。
- **割譲の逃亡**（`cession_flight`）は既定 0 で、どのシナリオも入れない。
- **領域の外への移住はない**。総人口は保たれる。**乱数なし**。

---

## 9. 政体（`PolitySystem`、`systems/polity.py:114-272`、1 年、war の後）

**所属**：境界の状態があるとき、政体は**支配者（controller）**が持つ単位の、ノードの持ち分の和である
（`GroupedMembership`、`state/borders.py:878-962`；`systems/common.py:222-248`）。無主 `polity:none` は政体でない
（税・兵・前線がない）。

**式**（`polity.py:198-272`）。政体 p ごとに：
```
taxable_p  = Σ_{p の支配するノード} surplus − (1 − e_occ)·（p が占領中の単位の surplus）
grain_p    = tax_rate · taxable_p
soldiers_p = min(grain_p / soldier_cost, mobilization · population_p)
strength_p = military_quality · soldiers_p            → military_strength（境界のモデルが翌年読む）
exported   = surplus − soldier_cost·soldiers − 占領の損失   （研究領域の外へ出る：吸い込み）
```

**パラメータ**：
- `occupation_efficiency` e_occ = 0.5【仮置】（`:102-105`）；
- `collection_slope` = None（使わない）。
- 政体の性質は `POLITY_PROPERTIES`（`sasanian.py:311-329`）。ローマとサーサーン朝は同じ値：
  - `tax_rate` 1.0（国の穀物はすべて政体が使える）；
  - `mobilization` 0.01；
  - `soldier_cost` 1500 kg/年；
  - `military_quality` 1.0；
  - `trade_tax_rate` 0.05。
  すべて【仮置】（「桁の仮定」と docstring が言う）。
- **`records` はローマ以外のすべての政体にサーサーン朝の性質を写す**（`sasanian_borders.py:402-418`）：アルメニア、ラフム朝、
  反乱国も同じ税・動員の規則である。
- **首都（`capital`）はどの `PolityRecord` にも与えられていない**（`records` は `capital` を渡さない）。【§13.21】onset の系では
  境界のモデルが首都の単位を持つ（`BorderModelParams.capital`、`capitals`、§10.3、§10.4、§10.8）。

**交易税**：`trade_tax_rate · trade` はコインとして表に記すだけで、兵を買わない。

【G6 の直し 2・3、全球のモデルモード `WorldModelled` だけ】**牧民の兵**（`herder_mobilization` μ_h = 0.1【仮置】）：牧畜が農の労働の
半分以上のノードの牧民 `H` は、その 1 割が家畜で養われる兵で、国の穀物を使わない。兵は
`min(grain/soldier_cost, mobilization·(P − H)) + μ_h·H`。**保持のための記録**（`mobilizable`、2026-12-18 から既定）：政体の系は、
各ノードの兵に取る牧民と μ_h を状態 `mobilizable` に書き、境界のモデルの保持（§10.13）が新しい土地の潜在的抵抗力をそこから
数える。兵の数そのものは変えない。地域のシナリオと G5 はどちらも切。

**外部の兵力**：`external_strength` は表の列に記すだけで、`military_strength` には足さない（`:228-243`）。使うのは境界のモデルである（§10.3）。

---

## 10. 境界（`BorderModel`、`systems/border_model.py`）— 最も詳しく

### 10.1 状態

**`PolityState`**（`state/borders.py:179-`）は次を持つ。
- 単位（`PartitionLayer`、221 個）；
- 単位ごとの `owner`（主権者）と `controller`（実際に持つ者、占領中は違う）；
- 政体の記録 `PolityRecord`：性質、`capital`、`external`；
- 関係 `Relation`：client か alliance で、期間つき。

境界のモデルは状態ごとに「宗主 → 属国の関係」の索引（`client_index`、状態の版ごとに一度）と、まだ講和していない戦争の
索引（`_open_wars`：講和した戦争は落ちる。順序は全戦争の走査と同じ）を持つ（G5、`docs/global.md` §4.6 の 2・3。地域の結果は
ビット単位で同じ）。

境界のモデル自身が持つ状態（`_reset`、`border_model.py:760-806`）：
- 占領の記録；
- 疲れ `W_p`、戦争ごとの疲れ `W_{p,w}`、ストレス `S_p`、危機；
- 軍、信念、休戦、競合 `R`、請求 `C`、力の比の移動平均、飢えの履歴。

書く状態：
- `polity_state`；
- `wars_ended`：早く終わった戦争 → 講和の時；
- `model_wars`：再開と onset の戦争（`:835-847`）。

### 10.2 一年の手順（`model_changes`、`:1011-1063`）

`borders` は年の初めに走る。前の年の兵力、余り、人口、φ を使う。台本の変更（`t < 300` の年表）を当てた後に、`t ≥ start`（= 300）
なら次の順で行う。

1. `_found`（`:2383-2411`）：外部の政体を生む。条件は、戦争の側か、時の来た入口（gateway）で、まだ状態にないこと。生まれた政体は**単位なし**。
2. `_merge_hooks`（`:2020-2050`）：始まったフックの戦争が、同じ組の再開の戦争を引き継ぐ。休戦を消す。
3. （情報の形なら）`_init_beliefs`：新しい戦争の事前の信念を置く。
4. `_treaties`（`:2413-2557`）：終わりに来た戦争と、早い講和を引いた戦争の条約。同じ年の条約はすべて同じ状態（どの講和より
   前の占領）から計算し、二つの条約が割譲する単位は `cession_priority` で一つに決める（各単位は一年に一度だけ割譲。
   2026-12-17 に修正、`docs/p6-borders.md` §13.25）。行番号はこの修正の前のもの。
5. `_ended`（`:2559-2591`）：条約で最後の単位を失った政体を終わらせる。外部の政体は終わらない。
6. `_renewals`（`:1629-1698`）：休戦が破れる。
7. `_onset`（`:1864-2018`）：新しい開戦。
8. 戦役：野戦軍（`_army_campaigns`、`:2786-2911`）。`armies=False` なら単位ごとの争い（`_campaigns`、`:2618-2745`）。
9. `_update_weariness`（`:1116-1191`）。
10. `_update_cohesion` と `_secessions`（`:1193-1384`）。
    【G6 の直し 3、全球のモデルモードだけ】その後に `_holding`：保てない新しい土地を失う（§10.13）。
11. 信念の表（`_record_beliefs`）、ずれ（drift、既定 0 で切）。

どの変更も出所は `MODEL`。名前は空で、抑止できない。

### 10.3 支配のポテンシャル（`_potential`、`:974-1009`；`_cost`、`:909-944`）

```
S_side(x) = Σ_{m ∈ 側} fit_m · [ S_m · e^{−c_m(x)/λ} + E_m · e^{−e_m(x)/λ} ]
```

- `S_m`：前の年の `military_strength`。
- `E_m`：性質 `external_strength`（ローマとラーシドゥーンだけ）。
- `λ` = `lambda_logistics` 500 km【仮置、要確認】。
- `fit_m`：出せる割合（§10.5）。
- `c_m(x)`（内の費用）：`m` が**支配する**単位の都市から、経路グラフの多源ダイクストラ。首都は 0、他の都市は `garrison_cost`（既定 0）を足す。
  都市がなければ単位の代表点から。**首都はないので、支配する都市すべてが費用 0 の源になる**。【§13.21】onset の系では首都の単位の
  都市が 0 だが、`garrison_cost` が 0 なので結果は同じ。
  【G6 の直し 1】全球のモデルモード（`WorldModelled`）だけは `supply_integration`：首都の単位が 0、ほかに支配する単位はそれぞれ
  続けて持った年数 `a` で育つ容量 `κ = 1 − e^{−a/25}` の源（上乗せ `−λ ln κ`。【§13.26】`a` は支配の変更を適用した年から数える）。講和の見込み（信念の事前・休戦）も
  `front_balance` で前線の力（このポテンシャル）で測る。地域の系はどちらも切（`docs/g6-expansion-diagnosis.md` §11）。
- `e_m(x)`（外の費用）：`m` が支配する単位と入口の単位が**研究領域の縁**に触れるノードから。縁に触れなければ、入口の単位の代表点から（`:931-939`）。
- **側**：政体と、その有効な従属国（`clients_fight=True`、`:960-972`）。従属国の力は側に足すが、占領するのは戦争の政体だけ。

### 10.4 戦役：野戦軍（`armies=True`、既定）

**軍の数と大きさ**（`:2786-2911`）
- 戦争ごとに各側に一つの軍がある。状態 `condition` ∈ [0,1]。
- 軍の割合 `army_share = min(c, 1/k)`。`c` = `field_share`（ModelledOnset で 0.2）、`k` = その政体の戦争の数。

**消耗**
- 前線の、敵の力の割合を記す：`f_x · s_y/(s_x+s_y)`。
- これに `campaign_attrition` 0.1 を掛けたものが死傷になる（§10.5）。

**軍の出発点**（`_home`、`:2761-2778`）
- 首都の単位。ただし首都はないので使われない。【§13.21】onset の系（`capital=True`）：外部でない政体は首都の単位（持っていれば）。
  外部の政体（ローマ、ラーシドゥーン）は入口が先で、次に首都。軍はどちらの政体でも首都の単位からは退かない（`_refuge`）。
- 次に入口の単位の最初の一つ（`entries` の先頭）。
- 次に支配する単位のうち最も人口の多いもの。
- 冬営（`winter_quarters=True`）：自分の側の持たない単位で年を終えた軍は、翌年、自分の側が**所有**する最も近い単位から出る（`:2851-2856`）。
- 回復：`condition += dt/2`（`army_recovery_years` 2）＋散った兵が戻る。

**一年の行軍**（`_march`、`:2913-3093`）。どちらの側が先に動くかは鍵つきの引きで決める（`:2858`）。

- **目標**：
  - 敵の軍のいる単位。条件は、そこでの勝つ見込み ≥ `seek_battle` 0.6 で、自分の土地にいるか `reach` 以内にいること；
  - そうでなければ、敵が持つ単位のうち `価値·e^{−距離/reach}` が最大のもの。
- **道**：両側が持つ単位（第三者の単位は閉じている）の隣接グラフを、単位間の費用で最短路。
  `reach = march_range` 1.5e6 m 相当/年（`:2803`）【文献：Engels 1978、要確認】。
- **会戦**（`_battle`、`:3148-3220`）：
  - 敵の軍に会ったら、戦争ごとに年に一回まで。
  - 見込みが 0.6 未満なら攻めない（にらみ合い）。
  - 弱い側は、要塞にこもるか、隣の自領に退く（`_refuge`、`:3095-3119`）。退けないのは、行き場がないときか、自分の「本拠」の単位にいるとき。
  - 勝敗：`π = capture_probability(cond·share·pot)`。
  - 負けた側：0.15 を失い（死傷）、0.15 は散る（年のうちだけ）。勝った側は 0.05 を失う。負けた側は本拠に近い隣の自領へ退く。
- **占領**：道の上の、敵が持つ単位ごとに
  ```
  π = q_u · A^γ/(A^γ + (D_u · B)^γ)
  A = cond · share_x · S_x(u)
  B = S_y(u) · c_y · (y の軍がそこにいれば 1、いなければ 0.5)
  q_u = 1/(1+F_u(T_siege−1)),  D_u = 1 + δ_f F_u
  ```
  - `F_u = 1` は要塞の都市がある単位。
  - `T_siege` 3 年、δ_f 1、γ 1。
  - 引きが外れたら、そこで年は終わる。
  - 要塞は、落ちても落ちなくても年の残りを使う。攻囲の損失は 0.05。
  - 取った単位は `Occupy`（取り返しなら `Release`）。占領の記録（戦争、誰が、いつから）を残す。
- 単位ごとの争いのモード（`_campaigns`）では `max_occupations` 2 が効く。野戦軍のモードでは使われない。

### 10.5 疲れ（`_update_weariness`、`:1116-1191`；`fitness`、`:1458-1465`）

**国の疲れ W_p**（ModelledOnset では `material_exhaustion=True`：戦争の年の項なし）

戦争中の年：
```
W ← W + dt·[ w_cas·(casualties/soldiers) + w_occ·occupied ] + w_fis·(max(0,F_1) − max(0,F_0))
casualties/soldiers = 0.1·Σ_wars mean(enemy share) + 戦いと攻囲の損失
occupied = 自分が所有して敵が支配する単位の人口 / 所有する単位の人口
F = Σ dt·(兵の穀物/余り − 最後の平時の年の同じ比)
```

平時の年：
```
W ← W·e^{−dt/τ},  τ = recovery_years = 7（ModelledOnset。既定は 10）
```

その他の式：
- `X_p = 1 − e^{−W_p}`。
- `fitness = (1 − min(X_p, x_collapse = 0.9)) × (危機なら 1 − 0.5)`。

**戦争ごとの疲れ W_{p,w}**（`war_weariness=True`、`_war_gain`、`:1072-1109`）：
- 同じ費用に `w_dur` を足したもの。`w_dur` は ModelledOnset で 0。
- **ModelledOnset では講和の判定に使われない**。`war_exhaustion` を読むのは `_early_peace` の `u_a, u_b` だけで（`:1498-1500`）、
  情報の形の危険率は `u` を読まない（`:199-208`）。表にも記されない。
- 【§13.21】`war_weariness_terms=True`：情報の形で、各側の要求をこの戦争の疲れ `X_w` の分だけ縮める（§10.6）。
  情報の形で `war_weariness` をこれなしに置くと誤り（効かない設定）。**ModelledOnset では両方とも切**（所有者の決定）：
  戦争ごとの疲れは計算しない。入れるのは `ModelledOnsetWearyTerms`、`war_weariness` だけなら `ModelledOnsetProduct`。
- 【§13.23】`whole_polity_shares=True`（`ModelledOnsetWearyStake` だけ）：地域の外に兵を持つ政体（`external_strength` `E`：ローマ、
  ラーシドゥーン）は、地域の中の割合 `f = S/(S + E)`（`S` は地域の中の兵）を持ち、占領の割合と余分の負担を `f` 倍に、費用と
  払った費用の換算の余り `Y` を `Y/f` にする（国の全体を、地域の中の兵と余りの比で見積もる；境界の入力）。死傷はもとから
  全兵力 `S + E` で割る。
- 【§13.24】`fiscal_field=True`（`ModelledOnsetWearyFull` だけ、軍のモード）：財政の項を、平時からの負担の変化の累積の正の部分
  ではなく、戦争の年ごとの野戦軍の追加の費用 `w_fis · field_cost · a · L` にする（`a`：その年の `army_share`、`L`：兵の給与 ÷
  余り、`field_cost` 1【仮置】）。モデルの兵は戦争で変わらないので、前の項は収穫と失った余りの揺れだけを測っていた。
- 【§13.24】`losing_weariness` `β`（`ModelledOnsetWearyFull` で 1【仮置】、既定 0）：戦争ごとの疲れのその年の増え（財政の分を
  除く）を `1 + β max(0, −s)` 倍にする（`s`：その側の戦況、年の疲れの前に測る）。Weisiger 2016、調査 §5.3・§4.3。

**パラメータ**：
- `casualty_weariness` 1【文献：Mueller 1973】；
- `fiscal_weariness` 1、`occupation_weariness` 1【仮置】；
- `campaign_attrition` 0.1【文献：Landers 2003、要確認】；
- `recovery_years` 7【文献：Organski & Kugler 1977 などを指数で読んだ】；
- `collapse_exhaustion` 0.9【上限】。

### 10.6 講和：信念と交渉（ModelledOnset は `peace_hazard_form="information"`）

**事前の信念**（`_init_beliefs`、`:1543-1575`）
- 戦争の最初の年に置く。`π_0` は両側の全兵力（`(S+E)·fit`、従属国を含む）の争いの確率で、[0.01, 0.99] に切る（`_balance`、`:1577-1603`）。
- 各側の対数オッズは自分の側へ `belief_bias` 0.5 ずれ、`N(0, 0.5)` の誤差を持つ（鍵つきの引き）。
- 重さは `belief_weight` 2 戦ぶん（Beta の擬似回数）。

**信号**：会戦（重み 1）と要塞の陥落（重み 1）。両側が同じ記録を見る（`_signal`、`:2052-2060`）。

**費用**（`_war_costs`、`:2062-2105`）
```
c_s = r · ΔW_s · Y_s / (fit_s · V_s)           r = 0.06
d_s = κ · (1 − e^{−r·(W_s − W_s0)·Y_s/V_s})      κ = 0.25
```
- `ΔW` は前の戦争の年の W の増え。初年は 0（material のとき）。
- `Y` は側の余りの和。0 なら `Y = V`。
- `V` は両側の前線の単位の余り `v` ＋ 評判 `ρ·R`（`_stakes`、`:2107-2171`、ρ = 1）。
- `v ≤ 0` のときは `(1, 1, 0, 0)` を返す。
- 危機（新しい王）が来ると `W_s0` を置き直す。

**講和の危険率**（`information_hazard`、`:199-208`）
```
h = h_peace（= 1）  if  E_a − c_a + d_a ≤ E_b + c_b − d_b,  そうでなければ 0
```
- `dt = 1` なので、**範囲が開けば確率 1 でその年に講和する**（引き `draw < h·dt = 1` はいつも真、`:1528-1531`）。
- これに先立って**崩壊**がある（`:1480-1496`）：`X ≥ 0.9` で戦況が負（`collapse_when_losing=True`）の側があれば、その年に講和する。
- 【§13.21】`war_weariness_terms=True`（既定は切、`ModelledOnsetWearyTerms` だけ）：各側の自分の要求 `q`（a は `lo = E_a − c_a + d_a`、b は `1 − hi`）を、
  正のとき `(1 − X_w) q` に縮める（`weary_limits`）。`X_w` はこの戦争の政治の疲れ（死傷・占領・余分の支出、§10.5）。
  範囲の開きと中点（合意）の両方が動く（Filson & Werner 2002、Slantchev 2003、Weisiger 2016、Mueller 1971；
  `war-weariness-survey.md` §5.3）。講和の詳細に `weary X_a, X_b` を記す。
- 【§13.23】`weariness_stake=True`（`ModelledOnsetWearyStake` だけ）：要求を縮める `X_w` を賭け金の単位で数える：
  `X_w = 1 − e^{−σ_w}`、`σ_w = r W_w Y / V`（払った費用 `σ` と同じ換算、`_terms_weariness`）。払った費用は一度だけ数える：
  疲れとして（`sunk_commitment` = 0 でなければ誤り）。

**戦況**（`_war_score`、`:2281-2302`）
```
s = ½ [ (a が持つ b の前線の価値 − b が持つ a の前線の価値)/両前線の価値 + X_b − X_a ]
```
- 価値（`_values`、`:2246-2279`）は次の和（重み 1,1,1,1）：
  - 人口と余り（前線の平均で割る）；
  - 要塞；
  - 勝った側への近さ `e^{−c/λ}`。

**合意**（`_settlement`、`:2173-2196`）
- 範囲の中点 `x* = ½[(E_a−c_a+d_a) + (E_b+c_b−d_b)]` を [0,1] に切り、`s = 2x*−1`。
- フックの終わりで範囲が空でも同じ中点を使う。
- 情報の形では、**この `s` が戦況に替わって割譲を決める**（`:2320-2321`）。

**product の形**（`ModelledOnsetProduct` だけ）：
- `h = u_a u_b`、`u = 1 − (1−X)(1−|s|)`（`winner_score`）。
- 危機のときは `u ← 1 − (1−u)(1−0.5)`。

### 10.7 条約（`_treaties`、`:2413-2557`；`_bargain`、`:2304-2372`）

`bargaining=True`（既定）のとき：

- **勝者**：`s` の符号で決まる（`outcomes` モードでは史実）。
- **割譲**：勝者は、負けた側の前線の単位を価値の高い順に、`|s|` × 前線の価値まで取る。
  - 単位ごとに `got + ½·価値 ≤ 目標` なら取る。
  - 負けた側が崩壊している（X ≥ 0.9、またはその前線をすべて勝者が持つ）なら、勝者が持つ単位はすべて取る。
  - ほかの戦争で占領中の単位は除く（同じ年に講和したほかの戦争の占領も：その講和が決める）。
- **同じ年の重なり**：二つの講和が同じ単位を割譲するなら、既定（`cession_priority="possession"`）は講和の時にそれを
  支配する受け手、次に先に始まった戦争、戦争の名、受け手の id の順で一つに決め、ほかの講和はその単位を落とす（原因
  `ceded in another peace`）。確定した移転は表 `cessions`（時、戦争、単位、前後の持ち主、条約の事象）に残る。
- **返還**：それ以外の、側をまたぐ占領は返す（`Release`）。
- **割譲の形**：`Transfer(kind="cession")` で所有者が変わる。幾何は変えない。割譲は**つながっていなくてもよい**（散らばった単位）。
- **その後**：
  - 休戦を作る（§10.9）；
  - 請求 `C` を記す（onset のとき）；
  - 最後の単位を失った国内の政体を終わらせる。
- **内戦**：反乱側が勝ったときだけ離反が立つ。親が勝てば、反乱国の単位はすべて親に戻る（`_reunited`、`:2374-2381`）。

### 10.8 結束・継承の危機・離反（`_update_cohesion`、`:1193-1268`；`_secessions`、`:1270-1384`）

外部の政体は対象外（ローマとラーシドゥーンに危機はない）。

**ストレスと結束**
```
S ← S·e^{−dt/10} + 5·loss + 0.1·X·dt,   K = e^{−S}
```
`loss` は所有する単位の人口の前年比の減り。原因は問わない：飢饉、疫病、移住、割譲など。

**危機**
- 危険率 `h = 0.02·exp(ln10·(1−K))`。
- 長さは平均 3 年の指数分布（少なくとも dt）。
- 危機の間は力 ×0.5、講和の意思が上がる（product の形）。

**離反**
- 危機の年に、所有し支配する単位ごとに `q = 0.2·(1−K)·(1−e^{−c/λ})` の確率で離反する。
  `c` は「首都」からの費用で、首都がないので**所有する単位のうち最も人口の多い単位**からの費用になる（`_capital_cost`、`:1386-1404`）。
  【§13.21】onset の系では首都の単位（`_update_capitals`）からの費用。
- 所有する単位が 2 未満なら離反しない。全部が離反する年も、離反しない。
- `one_revolt_per_crisis=True`：一つの危機に一つの反乱国。同じ危機の後の離反は同じ反乱国に加わる。
- 反乱国の作られ方：
  - `FoundPolity`（性質は親の写し、`external_strength` を除く）；
  - 親の兵力のうち、人口の割合の分を移す；
  - 親の疲れを受け継ぐ；
  - 内戦（`War`、危機の終わりまで）。
- **内戦は `model_wars` に出ないので、戦争の系の圧力（死と流出）を生まない**（`:835-847` は `_renewed` と `_onsets` だけ）。
  【§13.21】`civil_war_pressure=True`（onset の系）では内戦も `model_wars` に出て、ほかの戦争と同じ圧力を生む。

**首都**【§13.21】（`capital=True`、`_update_capitals`）
- 300 年の首都は台本 `CAPITALS`（`sasanian_borders.py`）：サーサーン朝 クテシフォン、ローマ エデッサ（アンティオキアは東経
  36.2° で領域の外）、アルメニア アルタクサタ、ラフム朝 ヒーラ、アディアベネ アルベラ。日付の来た首都は、その都市の単位を
  持っていれば取る（持たなければ `capital_skipped`）。
- 首都のない政体（反乱国、初めて単位を得た政体）は、所有し支配する単位のうち最も人口の多いもの。
- 首都の単位を持たなくなった（占領、割譲、離反）政体は、残りの最も人口の多い単位へ首都を移す（`capital` の事象）。
- 首都を失ったときのストレス `capital_loss_stress` は既定 0（文献の値なし）。

**パラメータ**：すべて【仮置、要確認】。crisis_rate 0.02 は Kokkonen & Sundell 2014、β = ln 10。

### 10.9 休戦と再開（`_truce`、`:1605-1627`；`_renewals`、`:1629-1698`）

**休戦**：政体どうしの講和（内戦でない）の後に、休戦を作る。記録するものは：
- 力の比 `π`；
- 戦況 `s`；
- 未決の割合 `U = min(1, 1−|s| + |(1+s)/2 − π|)`。

**再開**
```
h = 0.03 · exp(1·|Δlogit π| + 1·U − 年/10) · fit_{改定を望む側}
```
- 引き `draw < h·dt`。
- 再開した戦争の上限は 30 年。
- **パラメータ**：【文献：Fortna 2004、Werner 1999、要確認】。h_r 0.03 は「休戦の半分が 20 年で破れる」から置いた。
- **陸の接触が要る**（2026-12-18、所有者の決定。`docs/p6-borders.md` §13.27）：再開を引くのは、その年に二つの陣営（属国を含む。
  開戦と同じ「頭」）が陸で接する（境の長さ > 0。`_frontiers`、入口の扱いも開戦と同じ）年だけ。接しない年は引きを見送り、休戦の
  記録と時間の減衰（`年/10`）は保つ。後で接すれば、その年に引く。引きの鍵（`renewal, root, a, b, 年`）は同じなので、接する年の
  引きは直しの前と同じ数。陸の接触は**軍事的な到達可能性の暫定の近似**（`docs/evaluation-criteria.md` Z-2 の注）。
- **判定の時点の接触の記録**：開戦と再開の判定ごとに、その時の接触を記録する。`land`（二つの側の単位が直に接する。単位を持たない
  入口の政体は、その入口の単位を相手が持つ）、`vassal`（従属国を通じてだけ接する）、`none`、`same camp`（同じ頭）。出来事の原因
  `contact`、表 `war_onset` の列 `contact`、表 `war_renewal`（休戦の判定ごとに 1 行：接触、危険率、引き。接触なしは引かない）。

### 10.10 開戦（onset、§13.16；`_onset`、`:1864-2018`）

**組**：「頭」どうしで単位（支配者で見る）が接する組。無主は除く。従属国の頭は宗主（`_heads`、`:1700-1709`）。
入口の政体が単位を持たない間は、入口の単位の周のうち、持ち主のほかの単位と接しない分を境とする（`_frontiers`、`:1737-1771`）。

**危険率**（戦争中の組は除く）
```
h = h0 · min(L/L0, 3)^α · e^{−β_P|2π−1|} · e^{β_R R + β_N N} · e^{β_Δ|Δ| + β_C max(C_a,C_b) + β_O(w_a+w_b)} · e^{β_F max(F_a,F_b)} · max(fit_a, fit_b)
```
- 開戦の確率は `1 − e^{−h dt}`。
- 始める側は、同じ流れの 2 つ目の引きで、方向つきの危険率の比で決める。
- 戦争の上限は 30 年。

**各項**
- `R`：組の、減衰つきの戦争の年の割合。τ_R = 50。300 年以前の 5 戦争で初期値が入る。
- `Δ`：力の比の対数オッズと、その移動平均（τ = 20）との差。休戦中は 0。
- `C`：割譲して相手がまだ持つ単位の価値 / 前線の価値。τ_C = 100 で減衰、上限 1。
- `w = min(1, 1−fit + 1 − 1/(k+1))`（`k` はほかの戦争の数）。
- `F`：3 年平均の人口加重の飢えの不足 / 0.05。
- `N = |p_a − p_b|`：牧畜のノード（降水 < 350 mm かつ灌漑 < 0.01）の人口の割合の差。牧畜のノードは最初の年に一度だけ決める（`:1783-1797`）。

**パラメータ**

| | 値 | 分類 |
|---|---|---|
| h0 | 0.01 | 【仮置：調査の範囲の間、「全球で一度合わせる」】 |
| L0 | 1000 km | 【仮置】 |
| α | 1 | 【文献】 |
| L_cap | 3 | 【上限：文書が「一時しのぎ」と明記】 |
| β_P | 0.6 | 【文献：Bremer 1992】 |
| β_Δ | 1 | 【仮置】 |
| β_R | 2.93 = ln3/0.375 | 【導出】 |
| β_C | 1 | 【仮置】 |
| β_O | ln 2 | 【仮置】 |
| β_F | ln 1.14 | 【文献：Hsiang et al. 2013】 |
| σ_F | 0.05 | 【仮置】 |
| β_N | ln 2 | 【仮置】 |
| 350 mm、0.01 | | 【上限・閾値】 |

### 10.11 ずれ（drift）

`drift_speed = 0` なので**切**（`:3222-3298`）。ModelledOnset では、単位の幾何は分岐の後で一度も変わらない。変わるのは所有と支配だけ。

### 10.12 ModelledOnset のパラメータ（`ONSET_PARAMS`、`sasanian_borders.py:930-942`；既定 `border_model.py:230-537`）

既定と違うのは次のとおり。

| | 値 |
|---|---|
| `onset` | True |
| `onset_history` | 300 年以前の 5 戦争 |
| `field_share` | 0.2【文献：Agathias、Procopius から 0.13–0.2】 |
| `winter_quarters` | True |
| `war_weariness` | 【§13.21】False（情報の形では条件の項なしに効かない。`ModelledOnsetProduct`・`ModelledOnsetWearyTerms` だけ True） |
| `material_exhaustion` | True |
| `war_year_weariness` | 0 |
| `recovery_years` | 7 |
| `peace_hazard_form` | "information" |
| `winner_score` | 【§13.21】False（product の形だけ。情報の形で True は誤り。`ModelledOnsetProduct` だけ True） |
| `war_weariness_terms` | 【§13.21】False（所有者の決定。`ModelledOnsetWearyTerms`・`ModelledOnsetWearyStake` だけ True） |
| `weariness_stake`、`whole_polity_shares` | 【§13.23】False（`ModelledOnsetWearyStake`・`ModelledOnsetWearyFull` だけ True、`sunk_commitment` 0 と組で） |
| `fiscal_field`、`losing_weariness` | 【§13.24】False、0（`ModelledOnsetWearyFull` だけ True、1） |
| `civil_war_pressure` | 【§13.21】True |
| `capital`、`capitals` | 【§13.21】True、`CAPITALS` |

【§13.21】`ModelledOnsetWearyTerms`（`war_weariness`・`war_weariness_terms` を入）を足した（決定の前の既定）。
【§13.23】`ModelledOnsetWearyStake`（さらに `weariness_stake`・`whole_polity_shares`、`sunk_commitment` 0）を足した。
`material_exhaustion` が `war_weariness` を要るのは product の形だけ。
| `collapse_when_losing` | True |

ほかに `border_params`（`sasanian_borders.py:755-765, 967-977`）が与えるもの：
- `wars = (ARAB_CONQUEST,)`；
- `fortresses = FORTRESSES`；
- `external = (ラーシドゥーン, ローマ)`；
- `entries = ((RASHIDUN, 年表が最初に与える単位), (ROME, 300 年にローマが持つ単位))`；
- `gateways = ((ROME, 300), (RASHIDUN, 633))`。

すべてのパラメータは固定値で、`external_strength` 以外は引かれない。

### 10.13 征服地の保持【G6 の直し 3、全球のモデルモード `WorldModelled` だけ、2026-12-18 から既定】

（`BorderModel._holding`。`WORLD_HOLDING_PARAMS` = `holding_capacity`・`holding_resistance`・`holding_supply_order`・
`holding_exclude_self`。地域のシナリオと G5 は切。設計と評価は `docs/g6-expansion-diagnosis.md` §16–§19、B3′ と呼ぶ。）

**考え**：取ることと保つことは違う。国家間の講和で割譲された土地は、統合されるまで新しい持ち主の守りの兵を食う。守りが足りないと、
その土地は離れる。

**どの土地か**：講和で政体に割譲され、その政体がまだ持ち支配している単位（首都の単位は除く）。単位ごとに統合の度合い
`κ = 1 − e^{−a/25}`（`a` は続けて持った年数、`τ_I` = 25 年【仮置】。補給の源の `supply_integration` と同じ `κ`）。取り返された、
離反した、また割譲された単位は外れる。

**一年ごとに、政体ごとに**（結束・離反の後）：
```
R_u = μ_s·(P_u − H_u) + μ_h·H_u               単位 u の潜在的抵抗力（兵の当量。政体が自分の兵を取るのと同じ式）
φ_u = exp(−c_u/λ)                              u への補給の届き方（c_u は u 自身を除いた政体の補給の源からの経路の費用）
ℓ_u = (1 − κ_u)·R_u / φ_u                      u の負荷
C   = g_s·S                                    守りの能力（S は前の年の military_strength、g_s = 0.1【仮置】）
```
- 能力 `C` を、補給の費用 `c_u` の小さい単位から順に負荷 `ℓ_u` に充てる。覆いきれなかった割合 `f_u`（0〜1）の単位は、その年に
  `1 − exp(−h·(1 − κ_u)·f_u)`（`h` = 0.2/年【仮置】）の確率で離れる（キーつきの引き）。補給の届かない単位（`c_u` = ∞）は順の最後で、
  覆われない。
- 離れた単位は、割譲した政体がまだあり隣に単位を持てばそこへ戻る。そうでなければ、つながった塊ごとに新しい政体（反乱国の名、
  内戦なし）になる。出来事 `holding_loss`。政体の全部の単位が一度に離れることはない。
- `c_u` から `u` 自身を除く（`holding_exclude_self`）のは、`κ` を `(1 − κ)` と `φ` の二か所で数えないため。戦争の補給（§10.3）は
  変えない。
- 統合が進むと `(1 − κ)` が小さくなり、負荷は消える。だから保持が効くのは取得の後の数年〜一世代。

**記録**（診断、実行は同じ）：表 `holding`（政体・年：負荷、能力、単位の数、届かない単位、失った単位）と `holding_units`
（単位・年：年数、`κ`、補給の費用、人口、`R`、負荷、確率、失ったか）。

**入れていないもの**（所有者の決定、2026-12-18）：保持の費用（新しい土地の税の効率 `holding_taxation`、守りの兵を戦争の力から
引く `holding_garrison`）と、新しい土地の動員を `κ` で減らす `holding_mobilization`。どれも param としてあり、既定は切。

---

## 11. 戦争の系（`WarSystem`、`systems/polity.py:275-384`、1 年、demography と migration の前）

**有効な戦争**：シナリオのフック ＋ `model_wars`（再開と onset。【§13.21】onset の系では内戦も）。`wars_ended` にあるものは除く。
【§13.21】`WarParams.loss_table`（onset の系）：表 `war_losses` に戦争ごとの `exposure = Σ P·w`（その戦争の圧力が最大のノード）。
人口動態の戦争の死は約 `0.01 × exposure`。
側が政体でなくなった戦争は止まる（`war_stopped`、`:297-313`）。【§13.26】境界のモデルがあるときは、境界のモデルが同じ年に止めて
（`_stop_wars`、事象 `war_stopped` は境界の系から）`wars_ended` に入れる：戦争の系・交易もそこで止め、その戦争は講和・休戦・
開戦の弱さ（二つ目の前線）に数えない。その戦争の占領は持ち主に戻る。

**戦争の圧力**
```
w(x) = max_wars intensity · e^{−d(x)/width}
```
- `d` は、両側（支配者で見る）の単位が接する辺までの距離。width は 150 km。
- 両側のノードだけに掛かる（`:315-340`）。**両側が単位で接していなければ、d = ∞ で圧力は 0**。
- 戦争の圧力は人口動態（死 0.01·w/年）と移住（流出 0.05·w/年）に入る。

**ModelledOnset のフック**は `ARAB_CONQUEST` だけである（`sasanian_borders.py:962-965`）。
**Historical** では 6 つのローマ–ペルシアの戦争（`sasanian.py:337-347`）が圧力だけを生む。

---

## 12. 結合の図（一年の中）

```mermaid
flowchart TD
  subgraph 外から[境界の入力]
    CL[CHELSA 気候・水面] ; HY[HYDE 初期人口・耕地・灌漑 t0] ; CI[都市の人口・年代] ; CP[Cliopatria 年表 200–300・従属の日付]
    EX[external_strength ローマ・ラーシドゥーン] ; HK[ARAB_CONQUEST 633–652] ; PL[疫病 541–545] ; FT[要塞 9 都市]
  end
  B["1. borders (BorderModel)<br/>polity_state, wars_ended, model_wars"]
  P["2. production<br/>food, food_ratio, food_capacity, surplus"]
  W["3. war<br/>war_pressure"]
  D["4. demography<br/>population"]
  L["5. local_exchange<br/>population"]
  M["6. migration<br/>population"]
  Y["7. polity<br/>military_strength"]
  T["8. trade（5 年）<br/>trade_income, urban_pull"]
  CP --> B ; EX --> B ; HK --> B ; HK --> W ; FT --> B
  CL --> P ; HY --> P ; HY --> D ; CI --> P ; PL --> D
  B -->|polity_state（tech）| P
  B -->|polity_state, wars_ended, model_wars| W
  B -->|polity_state| Y
  B -->|polity_state| D
  B -->|polity_state| M
  P -->|food_ratio, harvest| D
  P -->|food_capacity| L
  P -->|food_capacity, food_ratio| M
  P -->|food, surplus| Y
  W -->|war_pressure| D
  W -->|war_pressure| M
  D --> L --> M --> Y
  M --> T
  T -. "urban_pull（≤5 年遅れ）" .-> M
  T -. "trade_income（コイン、兵にならない）" .-> Y
  Y -. "military_strength（翌年）" .-> B
  P -. "surplus, food_ratio（翌年）" .-> B
  M -. "population（翌年）" .-> B
  M -. "population（翌年）" .-> P
```

実線は同じ年の中、点線は遅れ。境界のモデルへの帰還は、すべて一年遅れである。
**経路グラフ**（環境）は生産、局所交換、移住、交易、境界のモデル（費用・軍の道）が読む。

---

## 13. この領域で起きうること（内生に生まれる現象）と、構造上起きないこと

### 13.1 内生に起きうること

| 現象 | 仕組み | file:line |
|---|---|---|
| 二つの政体の間で戦争が始まる | onset の危険率（接する頭の組）、休戦の破れ | `border_model.py:1864-2018`、`:1629-1698` |
| 戦争が終わる：交渉 | 信念と費用で範囲が開く（情報の形） | `:199-208`、`:1467-1540` |
| 戦争が終わる：崩壊 | X ≥ 0.9 かつ戦況が負 | `:1480-1496` |
| 戦争が終わる：上限 | onset・再開の戦争は 30 年、フックは台本の終わり | `:2419-2421`、`:1672`、`:1986` |
| 単位が持ち主を変える：占領 | 野戦軍の行軍と争い | `:2913-3093` |
| 単位が持ち主を変える：割譲 | 条約で、価値の順に `|s|` まで | `:2304-2372`、`:2413-2557` |
| 会戦・会戦の回避・攻囲 | 見込み ≥ 0.6、退避、要塞 | `:3095-3220` |
| 継承の危機 | 結束 K からの危険率 | `:1193-1268` |
| 離反と新しい政体（反乱国）、内戦 | 危機の年の単位ごとの離反 | `:1270-1384` |
| 反乱の鎮圧（再統合） | 内戦で親が勝てば反乱国の単位が戻る | `:2374-2381` |
| 政体が消える | 条約で最後の単位を失った国内の政体に `EndPolity`。【§13.26】最後の占領地を返した・奪還や離反で最後の支配を失った政体も（持ち主・支配者のどちらでもなくなった政体） | `_ended`、`_losses` |
| 従属国の単位が取られる・従属国が戦う | 側に従属国を含む（日付は台本） | `:960-972` |
| 休戦と再開、競合の記憶、領土の請求 | `R`、`C`、`Δ` | `:1605-1627`、`:1841-1859`、`:1882-1901` |
| 戦争の疲れと回復 | W の増えと減衰 | `:1116-1191` |
| 占領による税の減り（占領側は半分） | `occupation_efficiency` | `polity.py:210-220` |
| 兵力の増減 | 余りと人口から毎年 | `polity.py:244-272` |
| 飢饉と飢饉による死 | φ < 0.8 | `demography.py:212-213` |
| 人口の増減（マルサス的） | φ に依る出生と死亡 | `demography.py:135-145, 226-227` |
| 移住（飢えと戦争から） | 出る割合と引力 | `movement.py:545-590` |
| 局所の人口の均し | 拡散 | `movement.py:225-313` |
| 生計の移り変わり | 労働の配分の移行 | `production.py:712-834` |
| 収穫の年ごとの揺れ | 対数正規の因子 | `production.py:1761-1777` |
| 交易の流れの変化 | 都市の質量（後背地の人口）と経路 | `trade.py:211-230, 359-362` |
| 経路の費用の変化 | 水面と気候による作り直し | `simulation.py:547-569` |

### 13.2 構造上起きないこと（この領域の性質）

- **単位の幾何は変わらない**（drift は切）。単位の分割・合併は起きない。動くのは所有と支配だけ。
- **無主の単位（`polity:none`）は永久に無主**。占領も割譲も「戦争の二つの側が所有する単位」だけが対象（`_front`、`:2593-2616`；
  `_pool`、`:2220-2244`）。離反は所有する単位だけ（`:1295-1297`）。砂漠や外縁の無主の地を政体が得る道はない。
- **新しい国内の政体は離反からだけ生まれる**。300 年以降、年表にある政体の誕生（エフタル、キダーラ、西突厥、ガッサーン朝、
  ダーブーイ朝、ウマイヤ朝など）はすべて捨てられる。
- **領域の外から入る政体**は `external` と `gateways`（台本）の二つ、ローマとラーシドゥーンだけ（§15）。
- **政体の合併・統合（自発的な併合）、同盟**：`Relation` に "alliance" はあるが、境界のモデルは "client" しか読まない。
  新しい従属・同盟の関係は生まれない。300 年以降、関係は日付で終わるだけ。
- **三つ以上の側の戦争**：戦争はいつも二つの側。従属国は宗主の側に加わるだけ。
- **陸で接しない二つの陣営の戦争**（2026-12-18 から再開にも）：開戦も再開も、属国を含む陣営どうしが陸で接する年だけ（§10.9、
  §10.10）。陸の接触は軍事的な到達可能性の暫定の近似で、海軍・渡海・通行権・係争地の仕組みは無い。だから、まだ国境を接しない
  相手への介入で始まる戦争は起きない。例：第一次ポエニ戦争（前 264 年。Polybius 1.10–11：カルタゴがシチリア全島を取ればイタリア
  への脅威になる、という段階でのローマの介入）。モデルの範囲の外として記す（`docs/evaluation-criteria.md` Z-2 の注）。
- **外部の政体（ローマ、ラーシドゥーン）は終わらない**（`:2572`）。危機も離反もない（`:1202-1203`）。
- **領域の外との人口・穀物の出入り**：移住も交換も領域の中で閉じている。政体の余った穀物は「輸出」され、どこにも届かない（吸い込み）。
- **技術・制度の変化**：`tech` は定数。軍の質も定数。
- **伝染病の内生の発生**：疫病は台本の打撃だけ。
- **土地利用の変化**：耕地と灌漑は t0 で固定。灌漑の建設・荒廃はない。

---

## 14. 考慮していること／していないこと

| 主題 | 考慮していること（どうやって、どこで） | 考慮していないこと（どこかに吸収されているか） |
|---|---|---|
| 人口動態 | マルサス的な出生・死亡（`demography.py:135-145`）、飢饉の死（`:212-213`）、戦争の死（`:214`）、立ち上げ 20 年（`sasanian.py:358`） | 年齢構造、都市の死亡の上乗せ、性別。初期人口は HYDE（外から） |
| 経済と食料 | 9 つの生計の生産関数（`production.py:1412-1656`）、地代と配給と穀倉（`:1882-1919`）、国の余りから兵（`polity.py:244-253`） | 貨幣・価格・市場の均衡、穀物の長距離の取引（交易は指標だけ、`trade.py`）。余った穀物は領域の外へ消える |
| 気候 | CHELSA の世紀補間の気温・降水（§3.3）、カスピ海の水位、`Drought` の上書き（`sasanian.py:554-577`） | 年ごとの気候の変動（収穫の因子 `harvest_sd` が独立な揺れとして吸収、`production.py:1761-1777`） |
| 病と疫病 | 台本の打撃：ユスティニアヌスの疫病（`sasanian.py:350-356`）、シェーローエ（`ModelledSheroe` だけ） | 伝染、風土病、密度依存。人口動態の死亡率に吸収 |
| 技術 | 政体の `tech` を収量に掛ける（`production.py:1522`）。すべて 1.0 | 技術の変化、普及。軍の技術・質（`military_quality` 1.0 の定数） |
| 軍と兵站 | 兵 = min(穀物/1500, 0.01·人口)（`polity.py:249-252`）、経路の費用での減衰 λ = 500 km（`border_model.py:974-1009`）、野戦軍・行軍 1.5e6 m/年・冬営・投射 0.2（§10.4）、消耗と会戦の損失 | 兵種（騎兵・歩兵）、補給の蓄え、季節より細かい時間、軍の数の細かい配置。投射は `field_share` の一つの係数に吸収 |
| 要塞 | 9 都市を要塞と置き（`sasanian_borders.py:661-674`）、攻囲の平均 3 年、守り ×2（`border_model.py:570-588`） | 要塞の建設・破壊（台本の固定の一覧）、長城（デルベント、ゴルガーン：`examples/walls.py` はあるがシナリオで使わない） |
| 海軍 | なし。海と湖は経路グラフの船の費用として移動にだけ入る（`space/cost.py`） | 海戦、海上の補給、海からの攻撃。海は移動の費用に吸収 |
| 外交・条約・貢納 | 講和の交渉（戦況・信念・費用、§10.6–10.7）、休戦と再開（§10.9） | 貢納・賠償金（ローマのサーサーン朝への支払いなど）、人質、条約の条件（割譲以外）。割譲の価値に吸収 |
| 同盟と多国間の戦争 | 従属国が宗主の側で戦う（`border_model.py:960-972`）。複数の戦争に同時にあれば兵を分ける（`min(c,1/k)`、`:2818`） | 同盟、三つ以上の側、連合。従属の関係は台本の日付だけ（`sasanian_borders.py:188-193`） |
| 宗教とイデオロギー | なし | 宗教、正統性、改宗。危機の危険率の定数、外部の兵力の仮定に暗に吸収 |
| 国内政治・継承・エリート | 結束 K とストレス、継承の危機、離反、内戦（§10.8） | 貴族の家、軍閥、簒奪者の個人、宮廷の政治。危機の確率過程に吸収 |
| 遊牧と草原 | 生産の牧畜・移牧の生計（`production.py:1193-1220, 1617-1642`）、onset の草原の項 `N`（`border_model.py:1785-1797`） | 遊牧の政体（エフタル、突厥）は 300 年以降生まれない。襲撃、草原からの侵入。北東の境は空 |
| 交易路 | 都市間の重力の流れ（`trade.py`）、ホラーサーン街道の費用（`sasanian.py:366-381`）、川の舟 | 交易の税は兵を買わない。交易が戦争の目的になることはない。【§13.21】onset の系では境と戦争が交易の量を減らすが、量はどこにも帰らない。絹の道の遠い端はない |
| 都市 | 手で選んだ都市の人口と年代（`sasanian_cities.py`）、配給、交易の質量、攻撃の起点（`border_model.py:849-901`） | 内生の都市化、都市の成長・建設（年代は台本）。首都の役割（`capital` は空、§17。【§13.21】onset の系では §10.8 の首都） |
| 情報 | 戦争ごとの信念と、会戦・攻囲の信号（§10.6） | 平時の情報、偵察、相手の意図の見積もり。開戦（onset）は信念を使わない |
| 地図の外の勢力 | ローマとラーシドゥーンの `external_strength`（§15）、入口と gateway | ほかの前線（ドナウ、バルカン）、ゴート・アヴァール、中央アジアの勢力。ローマの `field_share` に暗に吸収。【§13.21】ローマの軍は首都（エデッサ）でなく地図の外の入口から来る：境界の入力として変えない。【§13.23】`whole_polity_shares`（`ModelledOnsetWearyStake`）では、疲れの占領・財政の割合と費用の換算の余りを、外部の兵力から見積もった国の全体で測る（境界の入力） |
| 交易の帰り | 【§13.21】onset の系で、境と戦争が交易の量と収入を減らす | 交易の収入と量はどこにも帰らない：軍の費用を払わず、穀物を動かさない。後回し、予定なし |

---

## 15. 境界（領域と外との結合）

### 15.1 境界の入力の一覧

| 入力 | 種類 | どこ | ModelledOnset で効く期間 |
|---|---|---|---|
| Cliopatria の年表＋`CURATED` | 台本（境界の状態） | `sasanian_borders.py:246-392, 558-602` | 200–300（分岐まで）。300 年の所有と、政体の一覧を決める |
| 従属の関係（日付つき） | 台本 | `sasanian_borders.py:188-193` | アルメニア→ローマ 〜363、ラフム朝→サーサーン朝 〜602 |
| `rome_external_strength` | 外部の兵力 ~ U(10,000, 40,000) | `sasanian_borders.py:175-178, 411-413` | 300–700（ローマの全期間） |
| `rashidun_external_strength` | 外部の兵力 ~ U(10,000, 40,000) | 同上 `:414-416` | 633–700 |
| `gateways` | 入る時：ローマ 300、ラーシドゥーン 633 | `sasanian_borders.py:976` | 同上 |
| `entries` | 外の軍の入口の単位 | `sasanian_borders.py:713-720, 764, 975` | 同上 |
| `ARAB_CONQUEST` | 台本の戦争（フック）：633 に始まり、652 が上限 | `sasanian_borders.py:681-689` | 633–652 |
| `ROME_PERSIA_BEFORE` | 台本の記憶（競合 `R` の初期値） | `sasanian_borders.py:895-904` | 300 年以降の onset の危険率（τ_R = 50 で減衰） |
| `FORTRESSES` | 台本の地物 | `sasanian_borders.py:661-674` | 全期間 |
| 疫病 | 台本の打撃 | `sasanian.py:350-356` | 541–545 |
| 気候・水面・HYDE・都市 | 外のデータ | §3.3 | 全期間（ゆっくり） |
| 地図の縁 | 人と穀物に対しては閉じている。外部の兵力は縁から入る（`e_m(x)` の源、`border_model.py:931-939`） | | |

### 15.2 ラーシドゥーンの表し方

**何であるか**
- `PolityRecord(external=True)`（`sasanian_borders.py:402-418`）で、`external_strength` を持つ。性質はサーサーン朝の写し。
- 分岐の後の年表の `FoundPolity` は捨てられる。そのため、ラーシドゥーンは `_found`（`border_model.py:2383-2411`）が
  633 年に（`ARAB_CONQUEST` の側として、また gateway として）**単位なし**で生む。
- 戦争は台本のフック `ARAB_CONQUEST`（633–652）。境界のモデルと戦争の系の両方に入る（`sasanian_borders.py:962-976`）。

**力はどこから来るか**
- 国内の兵力 `military_strength` は、政体の系が支配する単位の余りから計算する。単位がない間は **0**。
- 力のすべては `E = external_strength × fitness` で、源は外の費用 `e(x)` である。
  - 入口の単位の領域の縁のノードから（入口 22 単位のうち 11 が縁に触れる）；
  - 縁に触れる単位がなければ代表点から（`border_model.py:931-939`）。
- 国内の疲れの帰還はある：死傷を「兵」で割る分母は `(S+E)/quality`（`:1133`）。
- 危機と離反はない。終わることもない。

**入口の単位**（`entry_units`、`sasanian_borders.py:713-720`）は、修正した年表がラーシドゥーンに最初に与える単位である。
年表データで確かめた結果（§15.4）：
- 633 年の 22 単位。北緯 25.2–28.8°、東経 38.2–56.3°。
- 300 年の所有者は、無主 13、サーサーン朝 9。

**単位なしの政体が単位を得る道**

コードの上では二つある。

1. **占領**（`_march`、`:2913-3093`）
   - 軍は `_home` = **入口の最初の単位**（`entries[0]`）に置かれる。首都はなく、支配する単位もないから（`:2761-2778`）。
   - 道は「両側が所有する単位」と軍のいる単位だけを通る（`open_`、`:2983-2992`）。
   - 目標に道がなければ、その年は何もしない（`:2992-2993`）。
   - 道があれば、道の上のサーサーン朝の単位ごとに `π` で占領を試みる。
     攻め：`A = cond·0.2·E·fit·e^{−e(x)/λ}`。守り：`B = S_sas(x)·0.2·(0.5 か 1)`。
   - 占領した単位の余りの半分（`e_occ`）が、翌年ラーシドゥーンの国内の兵力になる。
2. **割譲**（`_bargain`、`:2304-2372`）
   - 講和の `s > 0`（ラーシドゥーンが勝つ側）なら、サーサーン朝の前線の単位が割譲される。前線は「入口の単位の中か隣で、
     サーサーン朝が所有する単位」を含む（`_pool`、`:2220-2244`）。
   - 占領が一つもなくても割譲は起きうる。
   - `s` は情報の形の合意 `2x*−1` で、`x*` は両側の信念の中点と費用で決まる。

**どちらの道も構造上は開いている**（コードから読める条件。結果の評価ではない）

- **入口の最初の単位** `unit:170` は、300 年にサーサーン朝が所有する（§15.4）。モデルの 633 年の状態でもサーサーン朝が持って
  いれば、ラーシドゥーンの軍は**サーサーン朝の単位の中で生まれる**。
  - `_march` の最初の段（`i = 0`、軍のいる単位）で、その単位の占領を試みる（`:3047-3060`）。
  - 隣のサーサーン朝の単位へも道が通る。
  - 「単位なしの政体は単位を得られない」という構造の壁は、**ない**。
- **会戦と信号**：ラーシドゥーンの軍がサーサーン朝の所有する単位にいると、サーサーン朝の軍は「自分の土地にいる敵の軍」を
  目標にできる（`held_by(them.unit, mine)`、`:2968-2971`）。見込み ≥ 0.6 なら会戦する。
  - 会戦の結果は両側の信念に入る。
  - 信念の事前 `π_0` は `(E·fit)` 対 `(S_sas + 従属国)·fit` の争いの確率。
- **得られるかどうかを決めるのは、争いの確率の大きさ**である。
  - 攻め：`0.2 · cond · E · fit · e^{−e(x)/λ}`。`e(x)` は入口の単位の縁（北緯 25° の南の縁）からの費用。
  - 守り：`S_sas(x) · 0.2 · (0.5 か 1)`。
  - 交渉では、合意 `x* > 0.5` が要る。
  - これらは `E` の引き（10k–40k）とサーサーン朝の兵力・疲れに依る。どれだけの頻度で起きるかは、実行の結果であり、この文書では調べていない。
- **単位を得た後の帰還**：占領した単位の余りの半分が、翌年ラーシドゥーンの国内の兵力 `S` になる。単位を得ると力が増す。
- **戦争の圧力が 0**：戦争の系の圧力は、両側の単位が**接する辺**からの距離で決まる。ラーシドゥーンが単位を持たない間は
  `frontier_edges` が空で、d = ∞ なので、`ARAB_CONQUEST` は**人口に死も流出も生まない**（`polity.py:323-338`；`state/borders.py:275-294`）。
- **終わり方**：戦争が 652 年まで続くと、その年に条約になる（`t ≥ w.end`、`:2419-2421`）。
- **その後**：休戦。再開と、入口の周を境とする onset は、700 年まで同じ形で続きうる（`_frontiers` の gateway の分、`:1760-1770`）。
  ラーシドゥーンは外部の政体なので終わらない。

**シナリオが期待することと仕組みが出せること**
- `ModelledOnset` の docstring（`sasanian_borders.py:952-958`）は、アラブの征服を「フックのまま：ラーシドゥーンの興隆はモデルの外」とする。
- `Modelled` の docstring（`:724-729`）は「アラブの征服も戦争の圧力をもたらす」とするが、上のとおり、単位を持たない間は圧力 0。
- 仕組みが出せるのは：
  - 外部の兵力 U(10k–40k) を、入口の単位の近くで、20 % の投射で当てること；
  - サーサーン朝の前線の、入口の近くの単位を、占領か交渉で得ること。
  史実のような広い征服（ササーン朝の全土）は、この二つを毎年繰り返すことでしか起きない。
- 年表の後の征服の記録（637 年のクテシフォン、642 年のニハーヴァンド：`CURATED`）は分岐の後なので、モデルには入らない。

### 15.3 ローマの表し方

**何であるか**：`external=True` の政体（`sasanian_borders.py:411-413`）。ほかの政体と違う点：
- 200 年から状態にあり、単位を持つ。300 年に 37 単位、そのうち 11 が領域の縁に触れる（年表データ、§15.4）。
- `gateways` の (ROME, 300) と `entries` の「300 年のローマの単位」を持つ（`sasanian_borders.py:967-977`）。

**力**：
- 国内の兵力は、支配する単位の余りと人口から計算する（`tax_rate` 1、動員 0.01）。
- 外部の兵力 `E` ~ U(10k, 40k) を足す。源は、支配する単位と入口の単位の縁のノード。
- `E` は fitness を掛けて会戦・占領・`_balance`（開戦の比、信念の事前）に入る。

**単位をすべて失っても**
- 外部の政体なので終わらない。
- 入口の単位（300 年の単位、いまはほかの政体のもの）の縁から `E` が届き続ける。
- 軍は `entries[0]` に置かれる（`_home`）。
- onset の組は、入口の単位の周を境とする（`_frontiers`、`:1760-1770`）。
- 入口の単位がサーサーン朝のものなら「両側が所有する」単位なので、軍の道が通り、取り返しを試みることができる。

**危機・離反・疲れの回復**：危機も離反もない。疲れ（物の疲弊）は国内の政体と同じに増え、減る。
【§13.23】`whole_polity_shares`（`ModelledOnsetWearyStake`・`ModelledOnsetWearyFull`）では、占領と財政の割合を外部の兵力から
見積もった国の全体で測る（§10.5）。

**既知の境界の入力の不確かさ**【§13.23、§13.24】：二者の結末（ローマが地図からほぼ消えるか、サーサーン朝が残部に縮むか）は、
外部の兵力の事前 `E` ~ U(10k, 40k)（`EXTERNAL_PARAMS`、§15.1）に強く依る。ローマの疲れを国の全体で測ると（§13.23）、
630 年にローマが 5 単位以下のメンバーは 0.44–0.58 から 0.25 に下がり、サーサーン朝が 15 単位以下のメンバーは 0.08–0.17 から
0.42 に上がった：全体のローマの力は `E` の大きさで決まる。この事前そのものの根拠が弱い（台本の仮定）ので、結末の割合は
境界の入力の不確かさとして読む。`E` を結末に合わせて動かすことはしない（合わせ込み）。感度の分析もしない（所有者の判断：
与えた境界の入力の妥当性そのものが不確かなので、動かしても意味が薄い）。

### 15.4 年表データで確かめたこと（シミュレーションは回していない）

`history_data` を作り、修正した年表を読んだ（単位を作るために `Baseline` を 1 年回す。`units`、`sasanian_borders.py:465`）。

- 300 年の政体：サーサーン朝、ローマ、アルメニア、ラフム朝、アディアベネ、無主。
- ラーシドゥーンの入口：633 年の区切りの 22 単位。300 年の所有者は無主 13・サーサーン朝 9（632 年の直前は無主 14・サーサーン朝 8）。
  南の帯（北緯 25.2–28.8°）。
- ラーシドゥーンの `entries[0]`（軍の出発点）は `unit:170`。300 年の所有者はサーサーン朝で、隣は サーサーン朝と無主。
- ローマの `entries[0]` は `unit:106`。300 年の所有者はローマで、隣は ローマとサーサーン朝。
- ローマの入口：300 年のローマの単位 37、そのうち領域の縁に触れるもの 11。

### 15.5 境界の入力に支配される期間と出来事（200–700）

| 期間・出来事 | 何が支配するか |
|---|---|
| 200–300 年の境界のすべて | 台本（年表）。人口・生産・兵力は計算するが、境界に効かない |
| 300 年の初期条件 | 年表が決める（誰がどの単位を持つか、従属の関係）。その後の onset の `R` も、300 年以前の 5 戦争が初期値を決める（300 年に約 0.20） |
| ローマのすべての戦争（300–700） | 内生（onset・再開・講和）だが、ローマの力の大きな部分が引いた `E`（10k–40k）である。300 年のローマの単位の人口は約 140 万（`docs/p6-borders.md` §12.7）で、国内の兵は多くて約 1.4 万（動員 0.01） |
| 363 年まで・602 年までの従属 | 台本の日付。602 年の後、ラフム朝は独立した頭として組になる |
| 541–545 年 | 台本の疫病（年 5 %） |
| **633–652 年、アラブの征服** | **境界の入力がすべてを決める**。戦争の始まり、組、上限の終わり、ラーシドゥーンの力（`E` だけ）、入る場所（入口） |
| 652–700 年 | ラーシドゥーンの再開・onset の戦争。その力は引き続き `E` だけ（単位を得なければ） |

---

## 16. 縛りうる上限・下限・閾値・代替の規則

### 境界のモデル

| 規則 | 場所 |
|---|---|
| 崩壊 `x_collapse` 0.9：fitness の下限 0.1。負けている側はその年に講和 | `border_model.py:1458-1465, 1480-1496` |
| 危機のとき fitness ×0.5 | `:1463-1464` |
| `_balance` を [0.01, 0.99] に切る | `:1601` |
| 合意 `x*` を [0,1] に切る | `:2185` |
| 戦況を [−1,1] に切る（休戦） | `:1623` |
| 前線に価値がない（`v ≤ 0`）なら費用 (1,1,0,0) で、範囲はほぼ必ず開く（その年に講和） | `:2086-2087` |
| `Y ≤ 0`（外部の政体）なら `Y = V` | `:2099-2100` |
| `fit` の下限 1e-9（費用の分母） | `:2101` |
| 情報の形の `h_peace = 1`、`dt = 1`：範囲が開けば確率 1 | `:199-208, 1528-1531` |
| 野戦軍：一つの戦争で年に会戦は一回まで | `:2809, 3013` |
| 見込み < 0.6 なら会戦しない（にらみ合い） | `:3015` |
| 引きが外れる、要塞、会戦の後：年の残りを使う | `:3093` |
| 本拠（首都がないので入口か最も人口の多い単位）からは退かない。【§13.21】onset の系では首都の単位からも | `:3110` |
| 【§13.21】効かない設定は誤り（`BorderModelParams.inert`：情報の形の `winner_score` など）。交易の摩擦は境界の状態が要る | `__post_init__` |
| 軍の状態の上限 1、損失の後 `max(0, 1−ll−ld)` | `:2849, 3191` |
| `reach` 1.5e6 m/年を超える道はそこで止まる | `:3009` |
| 第三者の単位は軍に閉じている | `:2942-2952, 2983` |
| 前線は二つの側が所有する単位だけ | `:2593-2616` |
| ほかの戦争で占領中の単位は割譲しない | `:2338` |
| 割譲を受けられるのは有効な政体だけ。終わった政体の分は返す | `:2346, 2493` |
| 持つ単位が 2 未満なら離反しない。全部の単位が離反するなら、その年は離反なし | `:1298, 1311` |
| 一つの危機に一つの反乱（`one_revolt_per_crisis`） | `:1289-1293` |
| 危機の長さは少なくとも dt | `:1234` |
| onset：境の長さの因子 `min(L/L0, 3)` | `:1917` |
| onset・再開の戦争の上限 30 年 | `:1986, 1672` |
| `R ≤ 1`、`C ≤ 1`、`w ≤ 1` | `:1881, 1858, 1924` |
| 戦争中の組は onset を引かない。休戦中の組は `Δ` を 0 に | `:1912-1915` |
| 牧畜の閾値 350 mm・灌漑 0.01。牧畜のノードは最初の年に一度だけ決める | `:1783-1797` |
| 費用のキャッシュは 256 で消す（結果は同じ） | `:941` |
| `max_occupations` 2（単位ごとの争いのモードだけ） | `:2664` |

### 政体・戦争の系

| 規則 | 場所 |
|---|---|
| 兵 = min(穀物/費用, 動員·人口)：どちらかが縛る | `polity.py:249-252` |
| 占領の効率 0.5 | `polity.py:216` |
| 戦争の圧力は max（足さない）、0..1 | `polity.py:359-361` |
| 接していない側の圧力は 0 | `polity.py:336` |

### 人口・移住・生産

| 規則 | 場所 |
|---|---|
| 飢饉の閾値 0.8（人口動態、移住、穀倉の引き出しで共通） | `common.py:74` |
| 立ち上げ 20 年：飢饉なし、出生 = 死亡 | `demography.py:211-226` |
| φ の飽和 1.5、下限 0.2 | `demography.py:141-144` |
| P = 0 のノードでは φ = 1e9 | `production.py:1918` |
| 局所交換は K < 1 のノードを除く | `movement.py:255-259` |
| 移住：出る人 50 人以上、源は最大 4000、3λ で打ち切る。行き先がなければ誰も出ない | `movement.py:566-588` |
| 生産：Λ を計算し直すのは気候のずれ 0.02 を超えたときだけ | `production.py:1476-1492` |
| 生産：耕地と灌漑は t0 で固定 | `production.py:466, 1300-1303` |
| 生産：配給は 8λ_g で打ち切る | `production.py:1706-1757` |
| 生産：種と飼料は収穫の残りまで | `production.py:1878-1879` |
| 生産：ニュートン法の段を ±20、指数の上限 700 | `production.py:600-602, 894-903` |
| 生産：K\* の括り [−30, 40] | `production.py:967-975` |
| 交易：`H_c(t0) = 0` なら `M_c = pop_c` | `trade.py:359-362` |

### エンジン

| 規則 | 場所 |
|---|---|
| 経路グラフの作り直しの閾値 20 %（99 % 分位） | `simulation.py:162-163` |
| 時刻の許容差 1e-9 | `scheduler.py:37` |
| 単位の持ち分は 64 回の増分ごとに切り直す | `state/polity.py:158-161` |

---

## 17. 文書とコードの食い違い（コードを正とした）

1. 【§13.21 で docstring を直した】**`EXTERNAL_PARAMS` の docstring**（`sasanian_borders.py:179-184`）は、外部の兵力を「`polity` の表に記すだけ、まだ使わない（P6d）」と書く。
   **コードでは、境界のモデルが使う**：ポテンシャル（`border_model.py:974-1009`）、`_balance`（`:1590-1596`）、疲れの分母（`:1133`）。
2. **首都**：設計（`p6-borders.md` §3.3、§4.2、§13.3、§13.4）とコードの docstring は、首都を補給の起点・軍の初めの位置・
   離反の費用の起点・退かない単位としている。しかし `records`（`sasanian_borders.py:402-418`）は `capital` を与えない。そのため次のようになる。
   - 支配するすべての都市が費用 0 の源になる（`garrison_cost` が 0 なので、既定でも同じ）；
   - 軍は入口の最初の単位か、最も人口の多い単位から出る；
   - 離反の費用は最も人口の多い単位から測る；
   - 「首都から退かない」は、その単位について効く。
   【§13.21】onset の系では解消（§10.8 の首都）。旧いモードは同じ。
3. **`Modelled` の docstring**（`:724-729`）は「アラブの征服も戦争の圧力をもたらす」と書く。ラーシドゥーンが単位を持たない間は、
   接する辺がないので圧力は 0（§15.2）。
4. **`p6-borders.md` §13.16 と §13.15** は、onset・再開の戦争が「交易の閉鎖」を通ると書く。`TradeParams.war_closure` も
   `border_cost` も既定 0 で、シナリオは変えない。**交易は戦争にも境界にも反応しない**。【§13.21】onset の系で入れた（§6）。
5. 【§13.21 で解消：情報の形での `winner_score` は誤りにし、`ONSET_PARAMS` から外した】**`winner_score=True`**（`ONSET_PARAMS`）は product の形でしか読まれない。情報の形の ModelledOnset では効かない
   （docstring は「product の形のため」と断っている）。
6. 【§13.21 で解消：`war_weariness_terms` を足し、決定で既定は切。ModelledOnset では `war_weariness` も切で、効かない計算はない】**戦争ごとの疲れ**（`war_weariness=True`、`p6-borders.md` §13.17「講和の意思はこの戦争の疲弊だけで数える」）は、
   ModelledOnset では講和に効かない。読むのは product の形の `u` だけ（`border_model.py:1498-1506`）。
   情報の形の費用 `c`・`d` は、国の（物の）疲れ `_gain`・`_weariness` を使う（`:2096-2104`）。
7. 【§13.21 で docstring を直した】**モジュールの docstring**（`border_model.py:84-90`）は、情報の形について「払った費用は数えない（sunk costs do not count）」と書く。
   コードでは `sunk_commitment` κ = 0.25 で、払った費用が要求を上げる（`:2104`、`information_hazard` の `sunk`）。
   docstring の後半と `p6-borders.md` §13.12 はこれを書いており、冒頭の記述だけが古い。
8. **`p6-borders.md` §13.8** は「範囲があればその年に `h_peace`（1）の危険率で講和」と書く。`dt = 1` では**確率 1**で講和する
   （危険率でなく決定的な規則として働く）。
9. 【§13.21 で解消：`civil_war_pressure`】**内戦**：`systems/polity.py` の docstring は、モデルが始めた戦争は「フックのように圧力をもたらす」と書く。しかし内戦は
   `model_wars` に出ず、圧力を生まない（`p6-borders.md` の 1129 行目は偏差として認めている）。
10. **ModelledOnset の docstring**（`sasanian_borders.py:952-958`）は「ローマは分岐の年に持つ単位から入る」と書く。
    ローマは 200 年から状態にあり、`_found` は何もしない（既にいるから）。gateway は onset の境（単位を失ったとき）にだけ効く。
11. **単位ごとの争いの docstring**（`border_model.py:28-45`）の `max_occupations` は、野戦軍のモード（既定）では使われない。
12. **人口動態の `spin_up` の docstring**（`demography.py:124`）は「出生・死亡・飢饉なし」と書く。戦争と疫病の死は立ち上げの間も効く（`:214-219`）。
13. **`common.py:54-57`** は `food_capacity` を「ニュートン法 1 段」と書く。コードは 3 段（`production.py:851`）。
14. **疫病の detail**（`sasanian.py:355`）は「4 年で約 20 %」と書く。年 5 % を 4 年で 1 − 0.95⁴ ≈ 18.5 %。
15. **`polity.py` のモジュール docstring** は `tech` が収量に掛かると書く（正しい）。`sasanian_borders.py` の
    「すべての政体に P4 の帝国の性質」は、サーサーン朝の性質の写しを意味する（ローマ以外）。

---

## 18. 未解決の問い（コードの動きがあいまい、または docstring と合わないように見える所）

1. **入口の最初の単位**：`_home` は `entries[0]`（文字列の順で最初の単位）を軍の出発点にする。どの入口の単位が最初になるかは
   ID の綴りの順で決まり、地理とは関係がない（§15.4）。
2. **冬営は「所有する」単位へ戻る**（`:2851-2856`）。占領した単位（支配しているが所有していない）では冬を越さない。
   docstring は「その側が持つ最も近い単位」と書く。
3. **守りの `c_y`**：占領の争いでは、守る側の力に `self._field[y]`（`c`）を掛ける。`army_share`（`min(c, 1/k)`）ではない（`:3049`）。
   攻める側は `army_share` を使う。複数の戦争にある守り手は、攻め手より相対的に強く数えられる。
4. **ローマの死傷の分母**は `(S + E)/quality`（`:1133`）。外部の兵が死傷の割合を薄める。一方、費用の `Y` は領域の中の余りだけである。
5. **割譲はつながっていなくてもよい**：境の長さが膨らむ。`onset_length_cap` 3 で抑えている（文書が「一時しのぎ」と明記）。
6. **`_war_costs` の `v ≤ 0` の代替**：（1,1,0,0）では範囲がほぼ必ず開く。前線に余りのない戦争（砂漠の単位どうし）は、
   最初の年に講和になる。
7. **戦争ごとの疲れ**は計算するが、ModelledOnset ではどこにも出ない（表もない）。死んだ計算に見える。【§13.21 で解消：ModelledOnset では
   `war_weariness` を切り、計算しない。`ModelledOnsetWearyTerms` では条件に効く。なぜ速く積もるかは `p6-borders.md` §13.22、その直し（賭け金の単位、払った費用を一度、国の全体の割合）は §13.23】
8. **`_onset_shares` の牧畜のノード**は、最初の年の降水で一度だけ決まり、気候の変化を追わない（`:1783-1797`）。
9. **ストレスの `loss`** は所有する単位の人口の減りで、割譲による減りも含む。割譲した側は割譲の翌年にストレスが跳ねる。
   移住で人が出ても同じである。
10. **交易の `city_reference`** は出力に宣言されるが、`run` は返さない（`initialize` だけ）。後に生まれる都市の `H_c(t0)` も開始時に固定される。
11. **生産の耕地・灌漑の固定**：層は世紀ごとに変わるが、`land_use_year=None` で t0 に固定される。HYDE の 300 年以降の耕地の変化は効かない。
12. **疫病の打撃も「人口の減り」としてストレスに入る**（541–545 年に、すべての国内の政体の結束が下がる）。
    意図したものか、副作用かはコードからは分からない。
