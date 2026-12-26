# P7 trig：主の世界の勾配の層、参入の判定の引き金、試験地の層の既定

段 `p7-trig`（worktree `eranshahr-trig`、main ac1cc1c から）。[p7-layer.md](p7-layer.md) §12 の推奨に対する所有者の決定
（2026-12-27）：

1. **P7 の勾配の層**：選べる設定（既定は切）として、P7 の世界に勾配の割合の層（0.15 と 0.05）を渡し、小川
   （`stream_slope`）・カナート（`qanat_slope`）・水田（`paddy_flat`）をそれに向ける。陸棚を含む扱いは p7-crop と同じにする。
   一つの実行で切と入の差を地域ごと・帯に対して測って報告する。既定にはしない（数を見て所有者が決める）。
2. 本当に無い層：今はパラメータを足さない。
3. **参入の判定の引き金**：候補 A の引き金を、最初の年と知識・道具が変わったときだけにする（土地の計算し直しを外す）。
   参入を入れた窓で、1 ノード・1 窓の実の費用を測り（短い窓でよい）、全体の費用を見積もる。代表集落を一つの網にまとめる
   のが安くできれば試すが、測らないものは未検証として報告する。
4. 判定の単位 100 人（S5 の外れ）：変えない。外れと未解決の課題として残す。
5. 試験地の計算は、これから `--layers data` を主にする（器具の既定を変える。`none` は再現できるまま）。

凡例は [p7-layer.md](p7-layer.md) と同じ：**観測事実**・**実装から直接導かれる性質**・**検証済みの因果関係**・**未検証の仮説**、
値の区分は 裏付けあり・範囲だけ・【仮置】。この段は新しい値（文献の値）を入れない。

**この文書の §1–§4 は計算の前に書いてコミットする**（§2 の層の値は入力のデータで、結果ではない）。§5 以降が結果。

## 1. 実装（既定は全て切。既定の経路は変えない）

### 1.1 勾配の層（決定 1）

- **どちらの層か**：所有者の文は `land_slope_fraction_below` の名を挙げつつ「p7-crop と同じ陸棚を含む扱い」とした。p7-crop
  §1.2 が耕せる土地に選んだのは `slope_fraction_below[0.15]`（ノードの全面積。海面の低い時代に出た陸棚も数える）で、
  `land_slope_fraction_below` は 0 m 以上だけを数える（陸棚と海岸で 0 に近い。p7-layer §1）。p7-layer §12 の 1 の推奨も
  `slope_fraction_below` だった。そこで**主は `slope_fraction_below[0.15]`・`[0.05]`（`"node"`）**、名どおりの
  `land_slope_fraction_below[0.15]`・`[0.05]`（`"land"`）を代わりの案として同じ条件で測る。
- `scenarios/p7.py`：
  - `P7Options.slopes`（既定 `None`）。`None` は今のまま（P7 の世界にこの層が無く、全球の規則は 1 と読む）。
  - `"node"` / `"land"` は、`WorldLandParams.stream_slope` を 0.15 の層に、`qanat_slope`・`paddy_flat` を 0.05 の層に向ける
    （`world_land_params`、`SLOPE_LAYERS`）。既存のパラメータで、新しい式・値は無い。閾値は `data/terrain.py` の
    `SLOPE_THRESHOLDS`（生産の系の `stream_max_slope`・`qanat_max_slope`）のまま。
  - `with_gentle_slopes(inputs, paths, slopes=None)`：`slopes` があれば、その二つの層も P7 のメッシュの静的な層に足す
    （ETOPO 60″ の区画の統計 `subgrid_terrain`、G4–G6 の全球の実行と同じ製品）。`None` なら前と同じ（層も `inputs.keys` も）。
  - **無い層は許さない**：`slopes` を入れて層が世界に無ければ止まる（`require_slope_layers`、`KeyError`）。1 と読まない。
- `scripts/p7_burn.py`：変種 `acct-h-slope`（`acct-h` + `slopes="node"`）、`acct-h-slope-land`（`"land"`）。`scripts/p7_win.py`
  の窓は変種の `slopes` を `with_gentle_slopes` に渡す。

### 1.2 参入の判定の引き金（決定 3）

- `EntryParams.trigger`（`src/eranshahr/systems/entry.py`）：`"knowledge"`（新しい既定）は、最初の年と、そのノードの作物の
  知識か道具（`known`）が変わった年だけ判定する。`"land"` は前の仕組み（p7-entry §6.2：土地を計算し直した年は候補の全ノード）。
  判定の規則は関数 `triggered` に出した（値は前と同じ。`"land"` で前の結果を再現する）。
- 参入そのもの（`BudgetParams.entry`）は既定で `None`（切）なので、既定の経路は変わらない。
- 記録：`ProductionSystem.entry_log`（年ごとの候補の数・判定した数・参入した数・土地の計算し直しの有無・判定の時間）。状態は
  増やしていない。窓（`p7_win.py`）は記録があれば `entry_log.json` に書く。
- 費用を測るための変種 `acct-h-entry`：`acct-h` に、試験地と同じ予算（`BudgetParams(land_share=LAND_SHARE)`、休閑の
  `transfer`、焼畑の `split_vegetation`：`p7_ret.production_params` と同じ）と参入（`trigger="knowledge"`）を入れたもの。
  `land_split` の初期値 `initial` = (0.1, 0.1)【仮置】（試験地の `run_sites` の始めの値。窓の始めに作物の人日を持つノードは
  無いので、参入したノードは参入の比で上書きされる）。**予算モードの全球の窓は評価したことがなく、この変種の人口などの
  値はモデルの結果として読まない**（費用だけを読む）。

### 1.3 試験地の層の既定（決定 5）

- `scripts/p7_ret.py`：`sites`・`sites-entry` の `--layers` の既定を `none` から `data` へ。関数 `site_settlement`・
  `run_sites`・`run_sites_entry` の既定も `data`（`entry-decomposition` は前から `data`）。`--layers none` で p7-ret §7.2 の
  器具をそのまま再現できる。

### 1.4 試験（`tests/scenarios/test_p7_trig.py`）

- `test_slopes_off_by_default`、`test_slopes_point_the_rules_at_the_layers`、`test_absent_slope_layers_raise`、
  `test_slope_variants_are_acct_h_with_the_slopes`、`test_entry_variant_is_acct_h_with_the_budget_and_entry`
- `test_entry_trigger_default_is_knowledge`、`test_triggered_nodes`、`test_entry_judges_again_only_on_its_trigger`（近東の
  集落でトウモロコシ（参入しない）を 2 年。2 年目は `"knowledge"` では判定せず、`"land"` では土地を計算し直した年だけ判定）
- `test_sites_default_to_the_data_layers`

## 2. 入力のデータ：P7 のメッシュの勾配の層（陸のノード、−7,000 年の海岸で 19,151 ノード。NaN は 0）

| 層 | 10 % / 50 % / 90 % 点 | 0.9 未満 | 0.5 未満 |
|---|---|---|---|
| `slope_fraction_below[0.15]`（`"node"` の小川。主の世界に既にある、耕せる土地の層） | 0.898 / 1.0 / 1.0 | 10.2 % | 0.6 % |
| `slope_fraction_below[0.05]`（`"node"` のカナート・水田） | 0.486 / 0.971 / 1.0 | 38.9 % | 10.5 % |
| `land_slope_fraction_below[0.15]`（`"land"` の小川） | 0.092 / 0.994 / 1.0 | 33.9 % | 20.6 % |
| `land_slope_fraction_below[0.05]`（`"land"` のカナート・水田） | 0.065 / 0.883 / 1.0 | 51.3 % | 30.3 % |

−200 年の海岸（18,759 ノード）でもほぼ同じ（`land_slope_*` の 10 % 点が 0.146・0.094 に上がるだけ）。地域の陸のノードの
平均（−7,000 年）：

| 地域 | `slope_[0.15]` | `slope_[0.05]` | `land_slope_[0.15]` | `land_slope_[0.05]` |
|---|---|---|---|---|
| africa | 0.995 | 0.948 | 0.926 | 0.888 |
| europe | 0.971 | 0.872 | 0.747 | 0.665 |
| anatolia | 0.927 | 0.558 | 0.764 | 0.434 |
| levant | 0.985 | 0.877 | 0.876 | 0.782 |
| arabia | 0.991 | 0.934 | 0.830 | 0.790 |
| south_asia | 0.925 | 0.800 | 0.831 | 0.714 |
| east_asia | 0.955 | 0.744 | 0.838 | 0.632 |
| japan | 0.966 | 0.712 | 0.443 | 0.264 |
| sunda | 0.976 | 0.807 | 0.559 | 0.432 |
| wallacea | 0.912 | 0.570 | 0.199 | 0.113 |
| sahul | 0.987 | 0.934 | 0.767 | 0.734 |
| north_asia | 0.981 | 0.823 | 0.881 | 0.724 |
| beringia | 0.943 | 0.716 | 0.626 | 0.421 |
| americas | 0.967 | 0.852 | 0.828 | 0.734 |

**計算の前に読めること**（実装から直接導かれる性質）：

- 天水の水田の潜在 `v_paddy_rain` は `paddy_flat` の割合を**そのまま掛ける**（`livelihoods_world.py`）。小川の重みは水を引く
  効率に掛かり、流出が需要より十分大きい所では効かない（p7-layer §5）。カナートの重みも同じ形。
- `acct-h` の主の実行（`p7fix1-modal-acct-h`）では `qanat` の鍵を知るノードは −7,200 → 0 の全てで 0（`series.json` の
  `known_nodes`）。だからカナートの層は結果を変えないはず。稲（rice）を知るノードは −6,000 年 0、−200 年 1,419。

## 3. 計算の前に決めた条件（この節をコミットしてから回す）

**新しい合否の基準は作らない**。既存の帯は参照として並べるだけ（下の 1.4）なので `prereg_check.py` は使わない。出力は全て
新しい場所（`data/cache/runs/p7trig-logs/`、run は `p7trig-*`）。`PYTHONHASHSEED=0`。手元の P7 の窓は一度に一つ。

### 3.1 勾配の層：切と入（決定 1）

1. **実行**：この節のコミットから Modal `staging`（1 コア、6 GiB、種 0、−7,200 → 0、`p7_burn.py window`）で三本。
   - `p7trig-modal-acct-h`（切。同じコミットの対照）
   - `p7trig-modal-acct-h-slope`（`"node"`、主）
   - `p7trig-modal-acct-h-slope-land`（`"land"`、代わりの案）
   費用の見積もりは前の実績（`acct-h` 1 本 約 4.7 時間・約 $0.5）から合計約 $1.5（$20 未満）。全体の窓を選ぶ理由：水田は
   稲を知るノードが現れる −6,000 年より後にしか効かず、短い窓では差が測れない。
2. **再現の確かめ**：`p7trig-modal-acct-h` は `p7fix1-modal-acct-h`（同じ選択肢、Modal、前のコード）と `trace.npz`・
   `series.json` が一致するはず（`acct-h` の経路は変えていない。同じ backend は決定的、p7-modal §4）。違えば報告する。
3. **指標**：`uv run python scripts/p7_trig.py compare p7trig-logs/compare.json p7trig-modal-acct-h p7trig-modal-acct-h-slope
   p7trig-modal-acct-h-slope-land`。
   - 世界と 15 の地域（`region_nodes`）の人口・作物の人・耕地：−6,000、−4,000、−2,200、−200、0 年（`series.json`）。
     入／切 − 1 の相対差。
   - 生計ごと・地域ごとの作物の人（−2,200 年・−200 年の snapshot。特に `stream`・`qanat`・`paddy`）。
4. **帯（参照）**：
   - p7-fix1 の F1–F5 と、p7-swidA §6 の帯のうち `acct-h` の実行が記録する指標のもの（S6・S7・E1–E3・H1・N1・V1・C1・
     NE1–NE3）。帯の値は変えない。これらは**別の比較のために置いた帯**（F は acct に対する acct-h、S/E/H/N/V/C/NE は swidA の
     変種の予想）なので、勾配の層の合否には使わず、帯の中か外かを切・入で並べるだけ。
   - P7-R2（`docs/evaluation-criteria.md` §9：0 年の世界人口 1.0–4.0 億）：1 シードは探索で判定しない規則なので、値を帯と並べて
     記録する。
   - P7-R4（ヨーロッパの農耕の前線 0.6–1.3 km/年）：参照の代理として、冬作の知識の到来の年（`final_knowledge.npz`）と最初に
     知ったノードからの距離の回帰の傾き（`front_speed`）を並べる。到来は知識で、農耕の開始ではない（診断）。
5. **計算の前の予想（未検証の仮説）**：
   - `"node"`：小川の重みは湿った所では効かない（p7-layer §5）ので、変わるのは主に水田（`slope_[0.05]` の平均が東アジア
     0.74、日本 0.71、スンダ 0.81、南アジア 0.80）。−200 年の水田の作物の人は東アジア・スンダ・南アジア・日本で 10–30 % 減る。
     地域の人口の減りはそれより小さい（雑穀などへ移る）：10 % 未満。世界の人口（0 年）の差は 3 % 未満。水田のない地域
     （アフリカ・アメリカ・ヨーロッパ・サフル）は 1 % 未満。カナートは効かない（知るノードが無い）。
   - `"land"`：陸棚と海岸で 0 に近いので `"node"` より大きく変わる。水田は日本・スンダ・ウォーレシアで 30–60 % 減り、海岸の
     ノードでは小川の重みが 0（小川なし）になる。
   - どちらでも、帯（参照）の中・外は切と同じ（世界・熱帯南アメリカ・ヨーロッパの差が数 % 以下のため）。近東の離陸の年
     （F4、NE1・NE2）は変わらない（近東の箱（34–48°E、30–38°N）の陸の 137 ノードで、小川の重み `slope_[0.15]` は平均 0.975・10 % 点 0.905、
     `land_slope_[0.15]` は平均 0.933・10 % 点 0.81 と 1 に近い。入力のデータ、−7,000 年）。

### 3.2 参入の判定の費用（決定 3）

1. **実行**（手元、一つだけ）：`p7_burn.py window p7trig-entry-win --variant acct-h-entry --t0 -7200 --t1 -6900`。
   この窓には知識の始まり（`acct-h` では −7,000 年の記録で冬作 103・根菜 172 ノード）が入る。
2. **指標**：`p7_trig.py entry-cost p7trig-logs/entry-cost.json p7trig-entry-win --ref p7fix1-modal-acct-h`。
   - 年ごとの判定の数、判定の時間、1 ノードの判定の時間（判定のある年の時間の和 ÷ 判定の数）、参入の数。
   - **前の引き金なら判定した数**：候補の数（土地を毎年計算し直すので、前の仕組みは候補を毎年全て判定する。
     `land_recomputed` が毎年であることも記録で確かめる）× 1 ノードの時間。
   - **全体（−7,200 → 0）の見積もり**：1 ノードの時間 × `p7fix1-modal-acct-h` で知識か道具が初めて届いたノード・年の数
     （47,458。`final_knowledge.npz` の `*_since` から。失って学び直すのは含まない。届いたノードが全て候補なら、の上限）。
     予算と参入の世界では作物の広がりが `acct-h` と違うので、これは見積もりで、測った値ではない。
3. **予想（未検証の仮説）**：知識の始まりの年に 200–300 ノードを判定し、1 ノード 1–2 秒（器具の 1.1–1.8 秒と同じ桁）、その年
   だけで数分。他の年はほとんど 0。窓の判定の時間の合計は 30 分未満。全体の見積もりは p7-layer §8 の「約 16 時間」と同じ桁
   （1 ノード 1.5 秒 × 47,458 ≈ 20 時間、手元）。
4. 全体の窓を参入つきで Modal で回すことはこの段ではしない（予算モードの全球の窓は評価されておらず、費用だけのために約 30 時間
   かかる。所有者に問う）。
5. **代表集落を一つの網にまとめる**：安く作れるなら試す。ただし、生産の系は小川の流出を網の上で流す
   （`groundwater_extraction`）ので、集落をつないだ網では集落の間で水が動きうる。正しさを確かめない限り、測った速さも
   「未検証」として報告する。

### 3.3 試験地の層の既定（決定 5）の確かめ

- `sites-entry --herds model`（既定 = `data`）が `p7layer-logs/se-model-data.json` と全ての $G$ で一致し、`--layers none` が
  `p7layer-logs/se-model-none.json` と一致すること（器具は既定の名だけを変えた）。

### 3.4 同一性（新しいパラメータは切）

regional 4（`p7trig-id-regional`）vs `p7m-id-merged`、world 種 0（`p7trig-id-world`）vs `p7fix-id2-world`、acct-h の窓
−7,200 → −6,900（`p7trig-id-win`）vs `p7ret-base-win`。全て IDENTICAL のはず（`PYTHONHASHSEED=0`、P7 の窓は一度に一つ）。
`make check` を通す。

## 4. 結果 1：勾配の層の切と入（Modal、`p7trig-modal-*`）

（Modal の実行の後に書く。）

## 5. 結果 2：参入の判定の費用（`p7trig-entry-win`、`p7trig-logs/entry-cost.json`、コミット baba8cd）

手元（M2 Pro）、一つの窓だけ、`acct-h-entry`、−7,200 → −6,900（299 年の記録）。

**観測事実**

| 量 | 値 |
|---|---|
| 判定した数（窓の合計） | 201（判定のあった年 34） |
| 一年の最大 | −7,049 年に 148 ノード（知識の始まりの年。242 秒） |
| その後の年 | 1–4 ノード／年（−6,991 → −6,902、33 年） |
| 参入した数 | 195（「参入なし」6） |
| 判定の時間の合計 | 310 秒 |
| **1 ノードの判定の時間** | **1.54 秒**（年ごとに 1.15–1.64 秒。器具の 1.1–1.8 秒と同じ） |
| 窓の全体 | 739 秒（生産 626 秒）。同じコードの `acct-h` の窓（`p7trig-id-win`）は 306 秒（生産 211 秒） |
| 予算モードそのものの上乗せ | 生産 626 − 211 − 310 ≈ 105 秒（300 年で）。判定以外の予算モードの計算 |
| 最大 RSS | 2.47 GB |
| 土地の計算し直し | 299 / 299 年（毎年。p7-layer §8 と同じ） |
| 候補（作物の事業が 0 で、潜在のある作物を知り、農の人と耕せる土地がある）の数 | 知識の始まりの前は 0、その年 148、その後は 8–11 で推移（参入しないノードが候補に残る）。窓の合計 1,177 ノード・年 |

- **前の引き金（`"land"`）なら**：土地を毎年計算し直すので候補を毎年全て判定し、この窓で 1,177 回 × 1.54 秒 ≈ 1,815 秒
  （新しい引き金の 5.9 倍）。p7-layer §8 の上限（作物を知る全ノードを毎年）は、参入したノードが候補から外れるので、この窓では
  大きすぎる見積もりだった（窓の候補は最大 148、その後 8–11）。
- **全体（−7,200 → 0）の見積もり**（新しい引き金）：`p7fix1-modal-acct-h` で知識か道具が初めて届いたノード・年は 47,458
  （作物だけで 37,823。千年ごとに 3,217・3,830・6,247・2,902・4,148・17,411・9,382・321）。全てが候補なら判定の時間は
  47,458 × 1.54 秒 ≈ **20 時間（手元）**、Modal の 1 コア（手元の約 1.7 倍遅い、p7-modal §5）で約 35 時間。これに窓そのもの
  （Modal で約 4.7 時間、予算モードの上乗せで約 1.3 倍）が加わり、Modal で約 40 時間・約 $4（6 GiB、1 コア）。上限の
  見積もりで、測っていない：予算と参入の世界では作物の広がりが `acct-h` と違い、候補でないノード（作物を作っている）は
  判定されない。
- 前の引き金の全体の費用は、候補の数の長期の推移（参入しないノードがどれだけ溜まるか）が分からないので見積もれない。
  窓の後半のように候補が 10 前後なら 7,200 年 × 10 × 1.54 秒 ≈ 31 時間（手元）、候補が作物を知るノードの 1 割まで溜まれば
  p7-layer §8 の「約 1,500 時間」の桁。

**代表集落を一つの網にまとめる（未検証）**：`p7_trig.py batch-bench`（`p7trig-logs/batch-bench.json`）で、近東の集落
（`p7_ret.ne_settlement`、作物の事業 0）の生産の 1 年を、同じ集落を並べた網で測った（時間だけ）。

| 網のノード | 1 年の時間（中央値、7 回） | 集落 1 つ・1 年あたり |
|---|---|---|
| 6（器具と代表集落の網、1 集落） | 7.7 ms | 7.7 ms（ノードあたり 1.28 ms） |
| 18 | 8.8 ms | 0.49 ms／ノード |
| 66 | 13.8 ms | 0.21 ms／ノード |
| 258 | 37.0 ms | 0.14 ms／ノード |

1 年の費用の大半は網の大きさによらない固定の部分（系の組み立てと 1 年の段取り）で、集落を 1 ノードずつ 258 並べると
1 集落・1 年あたり 7.7 ms → 0.14 ms（約 50 分の 1）になりうる。**ただし未検証**：生産の系は小川の流出を網の上で流す
（`groundwater_extraction`）ので、別々の集落を一つの網に置くと集落の間で水が動きうる。各集落が自分の網と同じ値を得ることは
確かめていない（作物・比ごとに経路の移し方が違うので、まとめ方の実装も要る）。実装はしていない。

## 6. 結果 3：試験地の層の既定（決定 5）の確かめ

- `sites-entry --herds model`（既定 = `data`、`p7trig-logs/se-model-default.json`）は `p7layer-logs/se-model-data.json` と
  322 の数の全てで差 0（時間の鍵を除く）。
- `--layers none`（`se-model-none.json`）は `p7layer-logs/se-model-none.json` と 322 の数の全てで差 0。`none` は再現できる。

## 7. 同一性と検査（`p7trig-logs/batch1.sh`、`batch1.log`、コミット baba8cd、`PYTHONHASHSEED=0`）

| 比較 | 結果 |
|---|---|
| regional 4（`p7trig-id-regional`）vs `p7m-id-merged` | IDENTICAL |
| world 種 0（`p7trig-id-world`）vs `p7fix-id2-world` | IDENTICAL |
| acct-h の窓 −7,200 → −6,900（`p7trig-id-win`）vs `p7ret-base-win` | IDENTICAL（trace・series・mass・final_knowledge のバイトも同一） |

P7 の窓は一度に一つ（参入の窓の後に同一性の窓）。
