# P5 分析：アンサンブル、対の比較、「なぜ」、ノートブックの例

要件 F6（不確実性をアンサンブルで扱い、平均と分位点を集計する）と F7（決定論的な乱数、シナリオ間の差分と地図、
「何が・なぜ」のイベントログ）の実装。コードは `src/eranshahr/analysis/`（`ensemble.py`・`compare.py`・`why.py`）と
`engine/events.py` の追加（すべて MIT、gmsh を import しない）。サーサーン朝のメンバーの作り方は
`scenarios/sasanian.py`（`Members`、`EnvelopeDrought`、`region_of_nodes`）、ノートブックの例は `examples/notebook_*.py`、
実データのデモは `scripts/p5_run.py`。

## 1. 使い方

```python
from eranshahr.analysis import attribution, compare, ensemble_directory, run_ensemble
from scenarios.sasanian import SAWAD, Baseline, Drought, Members, region_of_nodes

runs = "data/cache/runs"
base_f = Members(Baseline, snapshot_times=(530.0,))
drought_f = Members(Drought, snapshot_times=(530.0,))
base = run_ensemble(base_f, range(16), ensemble_directory(runs, base_f), workers=6)
drought = run_ensemble(drought_f, range(16), ensemble_directory(runs, drought_f), workers=6)

base.series("production", "population").rows()  # 年ごとの平均・q05・q50・q95・n
cmp = compare(base, drought)  # 同じシードの対（共通乱数）
cmp.series(
    "polity", "population", keys=("t", "polity")
).rows()  # 政体ごとの差の分位点と P(<0)・P(>0)
area = base_f.area()
cmp.by_region("population", 530.0, region_of_nodes(area))  # 地域ごと
cmp.field("population", 530.0)["p_neg"]  # 節点ごとの P(drought < baseline)（地図に）

sawad = (region_of_nodes(area) == SAWAD).nonzero()[0]
att = attribution(drought, "mesopotamian_drought", kind="famine", t0=500, t1=531, nodes=sawad)
att.share, att.member_share  # 因果の連鎖に干ばつの上書きを含む飢饉の割合
log = drought.events(0)  # メンバーのイベントログ（出所つき）
e = max(log.query(kind="famine", t0=500, t1=531, nodes=sawad), key=lambda e: e.magnitude)
log.explain(e).assumptions()  # その飢饉の背後にある仮定と介入
print(log.why(e))
```

```sh
uv run python scripts/p5_run.py                     # 実データのデモ（N = 16、6 プロセス）。§7
uv run python examples/notebook_b_ensembles.py      # ノートブックの例をスクリプトとして。§6
uv run pytest -m data tests/examples/test_notebooks.py   # 例を小さい N と短い期間で通す（約 3 分）
```

## 2. アンサンブル（`analysis.ensemble`）

### 2.1 メンバーと乱数

メンバーは 1 つのシードで走らせる 1 回の実行。シードから次が決まる（P1 の `core.rng` の鍵つきストリーム）：

- シナリオの不確実なパラメータ（`Scenario.params`、ストリーム `("param", 名前)`）；
- 系の不確実なパラメータ（パラメータのデータクラスの `Uncertain` な欄、`("param", "<系>.<欄>")`）；
- 系の乱数（`("system", 名前)`）。

そのため、メンバーは不確かさの標本になる（F6）。2 つのアンサンブルを同じシードで走らせると、メンバーごとに同じ乱数を引く。
これが共通乱数（§3）。名前で鍵をつけるので、片方にしかないパラメータ（干ばつの `drought_factor`）があっても、
もう片方と共有するパラメータ（`hyde_q`）の値はずれない。

### 2.2 走らせ方

`run_ensemble(factory, seeds, directory, *, workers=1, threads=1, aggregate=True, progress=None) -> Ensemble`。

- `factory` は `MemberFactory`：`factory(seed)` が走らせる前の `Simulation` を返す。`describe()` はシナリオと設定を
  JSON にできるデータで返す（少なくとも `"scenario"`。`"fingerprint"` があれば各実行の指紋と照合する）。
  ワーカーに渡すので pickle できること（モジュールの最上位のクラス）。任意で `inputs()` を持てる。これは読むデータの
  身元（データの場所、キャッシュの鍵など）で、再開のときに照合する（§2.4）。
  サーサーン朝では `scenarios.sasanian.Members(scenario, t0, t1, snapshot_times, snapshot_variables, data)`。
  研究領域と地名辞典はプロセスごとに 1 回だけキャッシュから組み立てる。
- `workers=1` はこのプロセスで順に走らせる。`workers > 1` は `ProcessPoolExecutor`（`spawn`）で走らせる。
  `multiprocessing` の決まりどおり、スクリプトからは `if __name__ == "__main__":` の下で呼ぶ。
  ファクトリとシナリオはモジュールかそのスクリプトで定義する（ノートブックのセルで定義したものはワーカーが読めない。
  `workers=1` なら使える）。ワーカーが死んだときの `RuntimeError` には、この注意を添える。
- `threads`：ワーカー 1 つあたりの BLAS／OpenMP のスレッド数（既定 1）。ワーカーは起動時の環境を受け継ぐので、
  プールのあいだだけ `OMP_NUM_THREADS`・`OPENBLAS_NUM_THREADS`・`MKL_NUM_THREADS`・`VECLIB_MAXIMUM_THREADS`・
  `NUMEXPR_NUM_THREADS` を設定する（利用者がすでに設定した変数はそのまま。`None` なら触らない）。親の環境は元に戻す。
  ワーカー数 × BLAS のスレッド数でコアを取り合わないようにするため。この Mac では効果がなかった（§7）。
- **決定性**：メンバーの出力はシードだけで決まり、ワーカーの数にも、メンバーが終わる順にもよらない。集計は常にシードの順に
  メンバーを読む。テストでは、1 プロセスと 3 プロセス（シードの順も入れ替えて）で、全メンバーの表・イベント・スナップショット・
  `run.json`（時間の計測を除く）と、集計のファイルのバイト列が一致することを確かめた。
- 失敗したメンバーがあっても他のメンバーは最後まで走らせる。そのうえで `RuntimeError` にまとめて報告する。
  完了したメンバーは残るので、再開できる。

### 2.3 置き場所とマニフェスト

```
<runs>/<シナリオ>/<アンサンブル ID>/       ensemble_directory(runs, factory[, name])
  manifest.json                           description、code、sources、inputs（§2.4）、seeds、members
  members/seed-<s>/                       Simulation.write：<表>.parquet、events.parquet、events.json、
                                          snapshots.npz、run.json（シナリオ、指紋、シード、引いたパラメータ、時間）
  aggregate/<表>.parquet                   表の仕様の鍵の列、column（値の列の名前）、mean・q05・q50・q95・n
  aggregate/snapshots.npz                 "<変数>@<t>:<統計>"（節点ごと）
```

- `<シナリオ>` は `describe()["scenario"]` の最後の部分の小文字。アンサンブル ID の既定は `describe()` の SHA-256 の先頭
  12 桁。シナリオ・期間・スナップショットが変われば別の場所になる。
- `manifest.json` の内容：
  - `description`；
  - `code`：パッケージの版、`eranshahr` の全 `.py` のハッシュ `source`、git のコミット（追跡しているファイルに変更が
    あれば `+dirty`）；
  - `sources`：シナリオとファクトリのプロジェクトのモジュールごとのハッシュ（§2.4）；
  - `inputs`：`factory.inputs()`；
  - `seeds`：これまでに頼まれたシード；
  - `members`：完了したメンバーごとのシード・指紋・引いたパラメータ・系ごとの時間。

### 2.4 再開

- メンバーは一時ディレクトリ（`seed-<s>.tmp-<pid>`）に書き、完了してから名前を変えて置く。中断したアンサンブルには
  完了したメンバーしか残らない。
- 同じファクトリで `run_ensemble` を呼び直すと、欠けているメンバーだけを走らせる（シードを増やす場合も同じ）。
  残った一時ディレクトリは消す。
- 再開できるのは、実行の身元（`identity(factory)`）がマニフェストに記録したものと一致するときだけ。違えば
  `ValueError` になり、何が変わったかを名前で示す。比べるもの：
  - `description`；
  - `eranshahr` のソースのハッシュ；
  - git の状態（コミットと `+dirty`）；
  - `sources`：プロジェクトのモジュールのソースのハッシュ（`source_modules`）。ファクトリとそれが持つクラス（シナリオ）の
    MRO の各クラスのモジュールから、それらが import するモジュールを推移的にたどる。標準ライブラリ、site-packages、
    `eranshahr`（`code` で数える）の外にある `.py` が対象。スクリプトの `__main__` はそのファイルで数える。サーサーン朝では
    `scenarios.sasanian`・`scenarios.sasanian_cities`・`scenarios` が入る；
  - `inputs`：データの身元。サーサーン朝の `Members.inputs()` は、データの場所（raw と cache の絶対パス）、研究領域の
    層ごとの製品のキャッシュの鍵、メッシュのファイル名（ハッシュを含む）、地名辞典の製品の鍵を返す。

  これで次の変更が混ざらなくなる：シナリオのクラスの外の定義（`WARS`・`PLAGUE`・`polities()`・`roads()`・`CITIES`、
  ファクトリ）、データの場所、キャッシュの中身。以前は `Scenario.fingerprint` がクラスのソースしか数えず、モジュールの
  定数を変えても黙って再開して、古いメンバーと混ざっていた（レビューの指摘）。
- 厳しい規則で、`src/eranshahr` やシナリオのモジュールを少しでも直したり、コミットしたりすると再開できない。そのときは
  新しい場所を使う。読むだけなら `Ensemble.open` でできる。デモのスクリプトは `--analyse-only` で、保存した
  メンバーを照合なしに集計し直して分析する。

### 2.5 集計

- **表の仕様**（`engine.output.TableSpec(keys, values=None, zero=())`）は、表を書く系が `System.tables` で宣言する。
  中身：
  - 鍵の列（`t` が先頭）；
  - 値の列（`None` なら鍵でない数値の列すべて）；
  - 0 で埋める列：行がないことが 0 を意味する疎な表の値。

  エンジンはこれを Parquet のスキーマのメタデータ（`eranshahr.table`）に書く。`Ensemble.spec(table)` の読み方：
  1. メンバーのファイルの仕様；
  2. なければ組み込みの系の宣言（`builtin_table_specs`。仕様を書く前に保存した実行のため）；
  3. どちらもなければ未宣言の表の既定（`t` と文字列の列が鍵、数値の列が値、0 埋めなし）。

  組み込みの系の宣言：

  | 表 | 鍵 | 値 | 0 で埋める |
  |---|---|---|---|
  | `production`、`local_exchange`、`migration`、`diffusion` | `t` | 数値の列 | なし |
  | `demography` | `t, region` | 数値の列 | なし |
  | `polity` | `t, polity` | 数値の列 | なし |
  | `provisioning` | `t, city` | 数値の列 | なし |
  | `cities` | `t, city` | `mass, volume` | なし |
  | `trade` | `t, origin, destination` | `flow, cost` | `flow`（正の流れだけを書く） |
  | `routes` | `t, x0, y0, x1, y1, label` | `flow, length` | `flow` |

  `routes` は区間の幾何で鍵をつける（P4 のスクリプトと同じ）。経路グラフを作り直すと弧の番号が変わるため。
  弧・端点の番号（`arc`・`tail`・`head`）は値にも鍵にもしない。以前は、これらを値として平均し（弧の平均が約 2.7e9）、
  座標を鍵から落としていた。また、疎な表で行のないメンバーを欠測として落としていた（4 メンバー中 3 で閉じた経路が
  n = 1、p_pos = 1 になった）。どちらもレビューの指摘。
- `Ensemble.series(table, value, *, keys=("t",), where=None) -> Series`：メンバーごと・鍵ごとの値 `values[m, r]`。
  同じ鍵の行は足す（`keys=("t",)` なら全地域の合計、`keys=("t", "polity")` なら政体ごと）。`where` は列の値で行を絞る。
  ある鍵の行がないメンバーの扱い：
  - 値が 0 で埋める列なら 0。メンバーに表そのものがない場合も 0；
  - そうでなければ NaN で、その行の統計から外す（`n` に数が出る）。

  鍵は全メンバーの和集合。集計は pyarrow の group-by と結合で行う。経路の表はメンバーあたり約 110 万行で、
  16 メンバーの集計にアンサンブルあたり約 20 秒かかる。
- `Series.stats()`／`rows()` の内容：`mean`、`q05`・`q50`・`q95`（`numpy.quantile` の線形補間。分位点は引数で変えられる）、
  `n`。
- `Ensemble.field(var, t)` はメンバーごとのスナップショット `(メンバー, 節点)`。`field_stats` は同じ統計を節点ごとに出す。
- `Ensemble.aggregate()` は `aggregate/` を書く（`run_ensemble` が最後に呼ぶ）。表ごとに、仕様の鍵の列、`column`、
  統計を持つ。ファイルには仕様も書く。
- 鍵の並びは列ごとで、数は数として、文字列は文字列として整列する。

## 3. 対の比較（`analysis.compare`）

`compare(base, other) -> Comparison` は、両方にあるシードで対を作る（ない場合、またはメッシュが違う場合は
`ValueError`）。場は節点ごとに比べるので、メッシュは同じでなければならない：2026-12-17 の実装レビューの修正から、`run.json` の
`mesh.fingerprint`（`Mesh.fingerprint`：幾何・半径・座標系、節点の座標をその順に、三角形）を**すべての対**で照合する
（以前は先頭のシードの節点数だけで、節点の順だけが違うメッシュを黙って比べていた）。対応付けはしない（拒む）。fingerprint の
ない古い実行は、節点数と三角形の数だけで照合する。対ごとの差 `other − base` は、雑音を揃えたうえでのシナリオの違いの効果になる。そのため、独立な 2 組の
差よりずっとばらつきが小さい（テストでは、片側だけに効く仮定で、効かない側の差が対ごとにちょうど 0 になる。効く側の差の
ばらつきは、対を崩した場合の 1/5 未満）。

- `Comparison.series(table, value, keys=, where=) -> PairedSeries`：`base`・`other`・`diff`（対ごと）。鍵は両方の
  アンサンブルの和集合。疎な表で行がない側は 0（§2.5）なので、片側にしかない流れ（交易路が閉じたメンバー）も、
  全部の対で差に入る。`rows()` の各行には
  鍵、`base_q50`・`other_q50`、`diff_mean`・`diff_q05`・`diff_q50`・`diff_q95`、`n`、`p_neg`・`p_pos` が入る。
- `Comparison.field(var, t)`：節点ごとの同じ統計。差の中央値の地図と、差が負・正である確率の地図に使う。
- `Comparison.by_region(var, t, labels)`：節点のラベル（地域名など）ごとにスナップショットを足してから対の差をとる。
- 政体ごとの表は `series("polity", "population", keys=("t", "polity"))`。
- `p_neg`・`p_pos` は、差が負・正だった対の割合（経験的な確率。ちょうど 0 はどちらにも数えない）。

## 4. 「なぜ」（`engine.events`、`analysis.why`）

### 4.1 1 回の実行

- `EventLog.query(kind, system, t0, t1, region, node, nodes, because)`：
  - `t0 <= t < t1`；
  - `region` は事象の地域 ID（飢饉なら政体の地域）；
  - `nodes` は節点の集合で、事象の節点と 1 つでも重なれば当たる。経緯度の箱や `region_of_nodes` の地域に使う；
  - `because` は、因果の連鎖にその仮定（名前・種類・`Source`）を含む事象に絞る（`because_of`：直接の原因の出所か、
    `caused_by` をたどった先）。
- `EventLog.explain(e, depth=4) -> Explanation`（`depth` は何世代さかのぼるか。0 なら事象だけ）：
  - 事象 `event`；
  - 原因 `causes`（`Cause`：名前、値、単位、説明、入力の出所の履歴 `provenance`）；
  - 原因になった事象の説明 `parents`。

  `Explanation.chain()` は連鎖の事象を返す。`assumptions()` は連鎖のどこかの原因の出所に現れるシナリオの仮定
  （`override`）と介入（`intervention`）を、最初に現れた順に返す。`str(explanation)` と `why(e, depth=4)` は、
  これまでの字下げした文。
- **`why` の `depth` の意味を変えた**：
  - P4 では字下げの段の数だった（1 世代で 2 段、既定 8。4 世代まで）；
  - いまは世代の数で、既定は 4。既定の出力は以前と同じ；
  - 明示した値は意味が変わる。以前の `depth=d` は、いまの `depth=ceil(d/2)` と同じ。リポジトリの呼び出し（P4 の
    スクリプトは既定、デモは 0、例 (c) は 1）はどちらでも同じ出力になる。
- `EventLog.to_records()`／`from_records()`：出所の履歴ごと往復する JSON の記録。`Simulation.write` は `events.json` に
  書き（`events.parquet` は平らな行のまま）、`Ensemble.events(seed)` がそこから読み戻す。

### 4.2 アンサンブル全体

`attribution(ensemble, what, *, kind, t0, t1, region, nodes) -> Attribution`。各メンバーで、絞り込みに当たる事象の数と、
そのうち因果の連鎖に `what` を含む事象の数を数え、両方の大きさ（飢饉なら死者）を足す。

- `share`：当たった事象のうち `what` を含むものの割合（全メンバーをまとめて）；
- `magnitude_share`：大きさの割合；
- `member_share`：`what` を含む事象が 1 つでもあったメンバーの割合；
- `rows()`：メンバーごとの値。

**帰属は反実仮想の因果ではない。** 「連鎖に干ばつを含む」とは、その飢饉の原因の値（食料の比、降水、灌漑の供給）が
干ばつの上書きを通った入力から計算された、という意味にとどまる。干ばつの範囲と期間の飢饉は、ほぼすべてがそうなる
（デモでは 100 %）。基準のシナリオでも同じ場所・期間に飢饉は起きる。干ばつが「増やした」飢饉は、対の比較で測る：
同じシードの干ばつのメンバーと基準のメンバーとで事象の数の差（超過）をとる（`notebook_c_why.py`、§7）。
飢饉の事象は政体ごとの 1 件で、節点はその年に飢えた全節点。`nodes` で絞ると「サワードに触れる飢饉」になり、
その大きさは事象全体の死者である。

## 5. サーサーン朝のメンバー（`scenarios/sasanian.py`）

- `Members`：上記のファクトリ。`describe()` に入れるもの：
  - シナリオの完全名と指紋；
  - 期間；
  - スナップショットの時刻と変数。
- `EnvelopeDrought(Drought, PopulationEnvelope)`：HYDE の人口の不確かさ（`hyde_q ~ U(0, 1)` で下限と上限を混ぜる）の上に
  干ばつを置く。`Baseline` と `Drought` には不確実なパラメータがない（メンバーは系の乱数だけで違う）。デモでは基準を
  `PopulationEnvelope`、干ばつを `EnvelopeDrought` にして、メンバーが HYDE の幅も引くようにした。対の両側で
  `hyde_q` は同じ値になる（名前で鍵をつけたストリーム）。
- `REGIONS`・`region_of_nodes(area)`・`SAWAD`・`ALBORZ*`：診断用の地域（経緯度と標高の判定）。`scripts/p4_run.py` から移し、
  P4 のスクリプト・デモ・例で共有する。
- `Scenario.fingerprint` と `realize` は、`spawn` のワーカーがスクリプトの `__main__` を `__mp_main__` として読み込んでも、
  同じ名前（`__main__.X`）で数える。こうしないと、マニフェストとメンバーで指紋が食い違う。

## 6. ノートブックの例（`examples/notebook_*.py`）

`# %%` のセルに分けた `.py`（VS Code・PyCharm・jupytext でノートブックとして開ける。重い依存は足していない）。リポジトリの
根から `uv run python examples/notebook_<x>.py` でも走る。公開 API だけを使う（`tests/examples/test_public_api.py` が
検査する）。

| 例 | 内容 |
|---|---|
| (a) `notebook_a_area.py` | 研究領域を組み立て、層とその出所を並べる。標高・降水・HYDE の人口密度の地図。地域ごとの節点数と人口 |
| (b) `notebook_b_ensembles.py` | 基準と干ばつのアンサンブルを走らせる（再開できる）。人口の扇形の図と HYDE の幅。対の差を年・地域・政体ごとに。差の中央値の地図と P(<0) の地図 |
| (c) `notebook_c_why.py` | サワードの飢饉（500〜530 年）を問い合わせ、最大のものを説明する。アンサンブルでの帰属と、対ごとの超過の飢饉 |
| (d) `notebook_d_counterfactual.py` | 自分の反実仮想を書く：ナフラワーン運河を初めからあったことにする（P2c の運河の種類と作用で船の輸送を足し、自前の上書きで運河の両側 15 km の灌漑率を耕地の 0.8 以上に上げる）。基準と同じシードで比べる |

設定は環境変数で与える：

- `ERANSHAHR_EXAMPLE_N`（メンバー数。既定 4）；
- `ERANSHAHR_EXAMPLE_T0`・`_T1`（期間。既定 450〜600 年）；
- `ERANSHAHR_WORKERS`（既定 1。スクリプトとして走らせるときは 1 のままにするか、`__main__` の下で呼ぶ。§2.2）；
- `ERANSHAHR_RUNS_DIR`；
- `ERANSHAHR_EXAMPLE_OUT`（図の置き場所）。

(c) と (d) は (b) のアンサンブルを再利用する（同じ設定なら走らせ直さない）。

`P2c` の運河の作用の灌漑（`crop_yield` の層を上げる）は、いまの生産の系が読まない層なので (d) では 0 にした。その代わりに
シナリオの `layers` で `irrigated_fraction` を上書きした。反実仮想を自分で書く例として、こちらのほうが分かりやすい。

## 7. 実データのデモ（`scripts/p5_run.py`）

基準 `PopulationEnvelope` と干ばつ `EnvelopeDrought`。各 16 メンバー（シード 0〜15）、200〜700 年、スナップショットは
300・500・530・600・700 年。`uv run python scripts/p5_run.py --n 16 --workers 6`（2026-12-13）。

**時間**（10 コア（性能コア 6）、16 GB の Mac）：

- ワーカー 6 つで、各アンサンブル約 680 秒、合わせて 1359 秒（実時間 1366 秒）。
- 順に走らせると 1 メンバー約 83 秒なので、32 メンバーで約 2660 秒の見積もりになる。並列にして約 2.0 倍速くなった。
- ワーカー内の 1 メンバーは中央値 148 秒（122〜204 秒）で、単独で走らせたとき（約 83 秒）より遅い。
  1 ワーカーの最大の常駐メモリは約 1 GB。
- **スレッドの測定**（レビュー後、2026-12-14）：450〜500 年の 50 年、`PopulationEnvelope` の 6 メンバー。

  | 実行 | 実時間 | 1 メンバーの実行時間（中央値） |
  |---|---|---|
  | このプロセスで 1 メンバー | 33 秒 | 31 秒 |
  | ワーカー 6 つ、スレッドの環境変数なし | 56 秒 | 47 秒 |
  | ワーカー 6 つ、`threads=1` | 55 秒 | 46 秒 |

  遅れの原因は BLAS のスレッドの取り合いではない。どの系も同じ割合（約 1.5 倍）で遅くなり、GEOS の単一スレッドの
  処理（`environment`、18.7 → 28.4 秒）も同じだった。6 つのプロセスで性能コア 6 つとメモリ帯域を分け合うためと考えられる。
  それでも 6 メンバーは単独の約 3.4 倍の速さで終わる（短い実行は起動の固定費が大きい）。`threads=1` は既定に残した。
  BLAS が多スレッドの環境（Linux の OpenBLAS など）での取り合いを防ぎ、害はない。
- 集計と図は 5 秒。表の仕様を入れた後の集計し直し（`--analyse-only`、保存したメンバーから）は 2 つのアンサンブルで
  41 秒。経路の集計は約 220 万行になり、鍵は区間の幾何、値は `flow` と `length`。0 で埋める流れはすべての行で n = 16。
  分析の出力と図は変わらなかった（図はバイト単位で一致）。

**引いたパラメータ**：`hyde_q` = 0.559, 0.165, 0.219, 0.861, …（両側で同じ）。

**人口**（`data/cache/figures/p5_fan_population.png`）：

- 開始時の HYDE の幅（`hyde_q` による）は、300 年に 8.09〜10.23 M（5〜95 %）、500 年には 9.33〜9.43 M まで縮む。
  モデルは環境収容力へ戻るので、初期人口の不確かさは約 150 年で消える。人口の不確かさの多くは初期値ではなく
  パラメータにある、ということになる。
- HYDE の下限〜上限（約 3.3〜13.5 M）の内側にある。
- 500 年までは両側のメンバーが同じ（共通乱数）。541 年の疫病の落ち込みも両側で同じ形。

**干ばつ − 基準**（対の差。中央値と、5〜95 %。P(<0) はすべて 1.00）：

| 年 | 全体（M） |
|---|---|
| 515 | −0.631 [−0.700, −0.583] |
| 530 | −0.825 [−0.880, −0.806] |
| 600 | −0.211 [−0.230, −0.197] |
| 650 | −0.080 |
| 700 | −0.036 |

530 年の地域と政体（人）：

| 地域・政体 | 基準の中央値 | 差の中央値 [5〜95 %] | P(<0) |
|---|---|---|---|
| サワード（中央） | 560,172 | −202,173 [−218,158, −182,348] | 1.00 |
| メソポタミア（残り） | 534,376 | −129,075 | 1.00 |
| ジャズィーラ | 1,063,005 | −315,442 | 1.00 |
| ザグロス | 990,847 | −75,312 | 1.00 |
| アルメニア・アゼルバイジャン | 1,499,065 | −45,235 | 1.00 |
| フーゼスターン | 511,690 | +13,712 [+7,823, +20,434] | 0.00 |
| ローマ | 1,970,488 | −272,720 | 1.00 |
| サーサーン朝 | 6,682,843 | −470,651 [−514,634, −448,067] | 1.00 |

- フーゼスターンや湾岸が少し増えるのは、干ばつの地域から人が移ってくるため（局所交換と移住）。
- 600 年にはサワードの差は −48,572 まで戻る。

**地図**（`data/cache/figures/p5_difference_map.png`）：

- 530 年の差の中央値は、干ばつの経緯度の箱 `MESOPOTAMIA` の内側で負。箱の外の縁では正（移ってきた人）。
- 確率の地図で P(<0) ≥ 0.95 の節点は 17,886 のうち 6,084。
- P(<0) は差の符号だけを見る。東部のように差がごく小さい（数人）のに 1 になる場所もあるので、中央値の地図と並べて読む。

**飢饉と「なぜ」**（サワードに触れる飢饉、500〜530 年、16 メンバー）：

- 干ばつ側は 570 件で、すべて（100 %、全メンバー）の連鎖に `mesopotamian_drought` を含む。基準側は 89 件。
- 対ごとの超過は中央値 +29.5 件 [+26.0, +34.2]（P(>0) = 1.00）。
- 超過の死者（事象全体の大きさの和の差）は中央値 +327,091 人 [+277,091, +405,575]。
- メンバー 0 の最大の飢饉（501 年、サーサーン朝の 2,294 節点、37,140 人）の原因：食料の比 0.65、雨に頼る耕地の水の係数 0.13
  （降水 184.6 mm、出所は CHELSA → `override:mesopotamian_drought (x0.7)`）、灌漑の供給 0.72（同じ上書き）、
  人口／収容力 1.75。

## 8. テスト（`make check`、実データは `-m data`）

| ファイル | 確かめること |
|---|---|
| `tests/engine/test_events.py` | `why`・`explain` の `depth` は世代の数（既定 4 は以前の既定と同じ出力）。`query` の `nodes`・`because`、`to_records`／`from_records` の往復 |
| `tests/engine/test_ensemble.py` | レビューの指摘の回帰：シナリオのモジュールの定数を変えると再開を拒む（モジュール名を示す。推移的な import も記録）。`inputs` が違えば拒む。git とコードの比較。ワーカーは BLAS のスレッド 1 で走り、親の環境は戻る。疎な表は行のないメンバーを 0 で埋める（4 メンバー中 3 で閉じた経路で n = 4、p_neg = 0.75。0 埋めでない値は欠測のまま。表のないメンバーも 0）。経路は幾何で鍵をつけ、番号の列を集計しない。仕様のない古い出力は組み込みの宣言で読む。実行は仕様をファイルに書く。そのほか、ワーカー数（1 と 3、シードの順も変える）によらずメンバーの出力と集計のバイト列が一致。不確実なパラメータ（シナリオと系）がメンバーごとに引かれる。マニフェスト。再開（欠けたメンバーだけ走る、一時ディレクトリの掃除、新しく走らせたものと一致、別の設定の拒否、失敗したメンバーがあっても他は完了して残る）。分位点（`numpy.quantile` と一致、`where`、鍵ごとの和、集計ファイル）。共通乱数の対（仮定の効かない側の差が対ごとに 0、効く側は P(<0) = 1、対のばらつき < 対を崩したばらつきの 1/5、地域ごとの表、共有するシードがないときのエラー）。「なぜ」（帰属の数・割合、時間と節点の絞り込み、`query(because=, nodes=)`、`explain` の原因と仮定、`events.json` の出所） |
| `tests/examples/test_notebooks.py`（`data`） | 4 つの例が N = 2、498〜532 年でキャッシュから最後まで走り、図ができ、干ばつはサワードを減らし（P(<0) = 1）、飢饉の帰属が 100 %、運河はサワードを増やす |
| `tests/examples/test_public_api.py` | 例・シナリオ・スクリプトは公開 API だけを使う（新しい例とデモも対象） |

テストのおもちゃのシナリオ（`tests/engine/ensemble_support.py`）は 8 × 4 の格子に作る。1 つの系が、不確実なパラメータの
雑音とともに人口を増やし、西半分の雨が 400 mm 未満なら奇数年に飢饉を記録する。`DrySpell` は西半分の雨を 0.6 倍にする
（仮定 `dry_spell`）。

## 9. 決定・逸脱・未決

- **プロセス並列は `spawn`**：
  - macOS の既定と同じで、`fork` のスレッドの問題を避ける。
  - メンバーの出力をワーカー内でディスクに書き、親は集計のときに読む。大きな結果を pickle で戻さない。
  - ワーカーは研究領域をプロセスごとに 1 回組み立てる（約 2 秒）。川の横断の幾何（約 20 秒。`features.river` のプロセス内
    メモ）も、ワーカーごとに最初のメンバーだけが払う。プロセスの使い回しで償却されるので、P5 では直していない。
    `_water_stretches` の `shapely.intersection` を準備済みの形にすれば縮むかもしれない。
- **コードのハッシュで再開を拒む**：厳しいが安全側にした（§2.4）。緩める（例：git のコミットだけを見る）かは所有者が判断する。
- **事象の構造化した保存**（`events.json`）：Parquet の平らな行では原因の出所の履歴を戻せないため、JSON を足した。
  `events.parquet` は従来どおり書く。
- **帰属の意味**（§4.2）：連鎖に含まれるかどうかを数える。反実仮想の効果は対の比較で測る。両方をデモとノートブックで並べる。
- **扇形の図の幅**：メンバーのあいだの 5〜95 % で、HYDE の下限〜上限の幅（研究領域の積分）を重ねる。
- **レビュー後の決定**（2026-12-14）：再開の身元にプロジェクトのモジュール・データ・git を加えた（§2.4）。表の仕様は
  系が宣言してファイルに書く（§2.5）。`why` の `depth` は世代の数に揃えた（§4.1）。ワーカーのスレッドは 1（§2.2、§7）。
- **集計の分位点**：メンバー数が少ないと 5 %・95 % は端のメンバーの線形補間にすぎない（N = 16 なら下から 1.75 番目）。
  確率の地図（`p_neg`）は 1/N 刻み。
