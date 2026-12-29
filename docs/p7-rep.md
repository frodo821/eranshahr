# P7 rep：代表集落の土地をノードに揃える（R2）、牧畜の入口を作物と揃える（R3）、開けた土地を森林の値で払う欠陥

段 `p7-rep`（worktree `eranshahr-rep`、main 88ca794 から）。所有者の決定（2026-12-30、「一旦推奨でためそう」、
[p7-budget.md](p7-budget.md) §5 の推奨の順）：

1. **R2**：判定の代表集落の土地を、ノードの 1 集落あたりの土地にする（パラメータ、既定は切）。判定とノードが合うことを
   近東の診断の窓で確かめる（判定の $MP/\bar w$ とノードで実現した $MP/\bar w$）。
2. **R3**：牧畜の入口を作物と対称にする（参入直後の $\bar w$ が膨らまないように）。R2 と合わせて評価する：R2 だけと
   R2+R3 の二本。
3. **開けた土地を森林の値で払う**：直す（既定の道に触れるならパラメータで既定は切。既定の道が変わるなら止めて報告）。
   swA・swA-burnt・swA-snap が影響を受けていたかを調べ、受けていれば直して参照を回し直し、差を報告する（新しい dir）。
4. R2（+R3）でも穀物が始まらない・近東が離陸しないなら、そこで止めて報告する（参入の仕組みそのものを所有者が考え直す）。
   新しい参入の仕組みは作らない。

参入の run は `batch=True`。凡例は [p7-layer.md](p7-layer.md) と同じ：**観測事実**・**実装から直接導かれる性質**・
**検証済みの因果関係**・**未検証の仮説**。値の区分は 裏付けあり・範囲だけ・【仮置】。

比べる run（全て seed 0、−7,200 → 0、Modal `staging`）：

| 略 | run | 中身 |
|---|---|---|
| A | `p7trig-modal-acct-h` | acct-h（予算なし・参入なし） |
| B | `p7budget-modal-budget` | acct-h ＋ 人日の予算（参入なし） |
| E | `p7alloc-modal-entry`（`out/runs/acct-h-entry-batch`） | acct-h ＋ 予算 ＋ 参入（候補 A、引き金 `"knowledge"`、batch） |
| R1 | `p7budget-modal-open-m12`（`out/runs/p7budget-modal-open`） | E ＋ 開けた土地の伐採 0（`acct-h-entry-batch-open`） |
| R2 | `p7rep-modal-rep`（この段） | R1 ＋ 代表集落の土地＝ノードの 1 集落あたり（`acct-h-entry-batch-open-rep`） |
| R2+R3 | `p7rep-modal-rep-herd`（この段） | R2 ＋ 牧畜の入口を作物と同じに（`acct-h-entry-batch-open-rep-herd`） |

**§1–§4 は R2・R2+R3・swA の run と診断の窓を回す前に書いてコミットする。**

## 1. 実装（全て既定で切。既定の道は変わらない）

### 1.1 R2：代表集落の土地（`EntryParams.land`）

- `EntryParams.land`：`"disc"`（既定。今までどおり $\min(\pi d^2, L/\max(N_f/m,1))$）と `"node"`（R2：
  $L/\max(N_f/m,1)$、円盤で頭打ちにしない）。$L$ はノードの陸の面積（`land_fraction` × 質量）、$m=100$・$d=5$ km は
  モデルの値。**新しい値なし**。
- 代表集落の網（2×1 の矩形、100 km の格子）のノード 0 の質量は 3,333 km²。R2 の土地がこれを超えるときは、網の 6 ノードの
  質量を同じ比で大きくし（`World.mass` の上書き。`Batch` が各ブロックの質量を置くのと同じ）、`land_fraction`=1 とする。網の
  形（距離・移牧の届く範囲・流れ）は変えない。ノード 0 の土地は $L/\max(N_f/m,1)$ に一致する（試験
  `test_r2_settlement_land_is_the_node_land_per_settlement`）。`_area` の層は今までどおり集落の分（土地の比）を持つ。
- `Batch` は各ブロックに自分の代表集落の質量を置く（今までは最初の集落の質量。既定では全て同じ網の同じ値なので同一）。
- 作物の内畑の円盤 $\pi d^2$ はモデルの式のまま（R2 は狩り・牧畜・畑の外の土地を変える）。

**実装から直接導かれる性質**：$N_f<m$ のノード（1 集落に満たない）では、代表集落はノードの全ての土地に $m$ 人の農の人を置く
（ノードの人は $N_f$）。この所では代表集落の人の密度はノードより高い（R2 の定義どおり。$\max(\cdot,1)$ は p7-budget の R2 の
式のまま）。

### 1.2 R3：牧畜の入口（`BudgetParams.herd_entry`）

p7-budget §4.4・T5(a)：牧畜は労働なしで $H^\circ>0$ を持ち、$\varepsilon m_k$ の入口で始まる（作物は予算モードでは人日が
0 なら $H^\circ=0$ で始まらない）。R3 の案（p7-budget §5）は「労働のない土地の $H^\circ$ による入口を使わない、**または**牧畜も
合同の参入で判定する」。作物と対称にするには両方が要る（入口を消すだけでは牧畜は始まらない）ので、両方を入れた：

- **入口の項**：ノードの牧畜の生業（`pastoral`・`transhumant`：知識の鍵があり労働の日のない生業）の割合の和が 0 なら、
  労働の移りの入口の項 $\varepsilon(m_k-s_k)$ の $m$ から牧畜を外す（残りで正規化。全てが 0 のノードは今までの $m$）。
  `labour_transition(entry_weights=…)`。牧畜の割合が正のノードは今までどおり。作物で「作物の事業に人日があれば事業の
  中の他の作物は入口で入れる」のと同じく、事業（牧畜の二つ）単位で決める。
- **判定**：参入がある変種では、牧畜の割合が 0・家畜を知る・その年の牧畜の $\Lambda>0$・農の人と耕地があるノードを、
  作物と同じ引き金（知識・道具が変わった年、最初の年）で判定する。代表集落・$T=29$・$\beta$・規則 A・$\Delta=D$（一人年）は
  作物と同じ。移しは $\Delta$ を牧畜の生業へ、牧畜以外の生業から割合に比例して取る（伐採・維持はなく、土地の分けは
  変えない）。牧畜の二つのうち $G$ の大きい一つを確定し、割合 $1/m$。
- **作物とは別に決める**（実装の選択。所有者の決定にない細部）：牧畜の判定は作物の判定と別の組で、同じ年に作物一つと
  牧畜一つが入りうる。作物の「$G$ 最大の一つ」（p7-entry 決定 7）は作物の中だけ。同じ組にすると、近東のように家畜と冬作が
  同じ年に届く所では牧畜の $G$ が大きく作物が入らず、引き金が知識の変化なので作物は次の変化まで判定されない。今までの
  牧畜の入口は作物と独立だったので、別の組にした。
- 代表集落の中（判定の経路）でも入口の項の扱いは同じ（`herd_entry` は内側の設定に残る）。そのため作物の判定の経路では、
  ノードに牧畜が無ければ牧畜は 0 のまま。同じ年にノードで牧畜が確定すると、作物の判定はそれを知らない（未解決の問い）。

**実装から直接導かれる性質**（試験の 8 試験地で見た値）：牧畜の判定の $G$ は、家畜があり牧地のある所で非常に大きい
（一人年を牧畜に移すと数百–数千 kg/人日。$H^\circ$ の大きい牧畜の産出は少ない労働でも大きい）。したがって R3 は
「牧畜が始まらない」ではなく「判定を通って割合 $1/m$ で始まる」に変える。

### 1.3 開けた土地を森林の値で払う欠陥（`ClearingParams.open_required`、swidA の `open_layers`）

- **原因**（p7-budget §4.3）：`ClearingParams.open_layer` は層の名だけで、世界にその層が無いと
  `production._clear_burn`（と swidA の定常の伐採）は黙って $s_o=0$（全て森林）として数える。層は `p7_swida.swida_layers()` で
  足すが、`p7_swida.needs_layers` は `non_farm` か `easy` のときだけ真。
- **影響を受けた変種**：予算の変種 `acct-h-entry`・`acct-h-entry-batch`・`acct-h-budget`（`open_layer` も無い）と、
  swidA の `swA`・`swA-burnt`・`swA-snap`（`open_layer` はあるが層が無い）。`swAB*`・`swN` 系は `easy`/`non_farm` で層が入る。
  予算の変種は R1（`acct-h-entry-batch-open`、p7-budget §6）が既に直した形。
- **既定の道**：既定（`ProductionParams()`・世界の既定・acct-h）は伐採（`clearing`）も予算も持たない。`open_layer` を読む
  二か所は伐採のあるときだけ通る。**既定の道は影響を受けない**（同一性の確かめは §5）。
- **直し**（既定で切）：`ClearingParams.open_required`（既定 `False`）：真なら層の無い世界は誤り（黙って森林にしない）。
  swidA の変種に `open_layers`（層を読み込み、`open_required`）を足した新しい変種 `swA-open`・`swA-burnt-open`・
  `swA-snap-open`。既存の変種（`swA` など）は変えない（既存の結果はそのまま）。R2・R2+R3 の変種も `open_required`。

## 2. R2・R2+R3 の全期間の run（計算の前に決めた条件）

### 2.1 run

- `p7rep-modal-rep`：変種 `acct-h-entry-batch-open-rep`。`p7rep-modal-rep-herd`：変種 `acct-h-entry-batch-open-rep-herd`。
  seed 0、−7,200 → 0、Modal（環境 `staging`、1 コア、**12 GiB**：p7-budget §6.4 の R1 の窓の RSS 6.13 GB と 6 GiB の
  FAILURE を受けて、最初から 12 GiB にする。メモリは結果に効かない）、`--timeout` 86,400 秒、出力 `out/runs/<名>`。
  `watch --cap-hours 30`。call が猶予を超えて FAILURE なら新しい dir（`-b` を付けた名）に出し直す。
- 既定の道を通らない変種なので、R1 との差は `EntryParams.land`（と R3 の `herd_entry`）・`open_required` だけ（試験
  `test_rep_variants_are_the_open_variant_with_r2_and_r3`）。

### 2.2 指標

- `p7_trig.py compare <out> p7trig-modal-acct-h p7budget-modal-budget <E> <R1> p7rep-modal-rep p7rep-modal-rep-herd`
  （p7-trig §4.4・p7-budget §2.3 と同じ表：F1–F5、S6・S7、E1–E3、H1、N1、V1、C1、NE1–NE3、P7-R2、P7-R4 の代理）、
  `p7_budget.py saved <out> --entry <run> --ref p7trig-modal-acct-h --budget p7budget-modal-budget`（作物の知識の
  広がり：冬作・稲・雑穀・根菜・トウモロコシのノードの数、§1 の表）、`p7_trig.py entry-cost`（判定・参入の数）。
- R2+R3 では牧畜の判定の数を `entry_log.json` の `herd_*` で読む。

### 2.3 観測との照合（既存の帯。新しい合否の基準は作らない）

帯は全て既存の値のまま参照として読む（`p7_rep.PREREG` の `@rep`・`@herd` は `p7_trig.band_table` をそのまま当てたもの）。
「観測との照合」として中・外を報告するのは：

- **P7-R2**：0 年の世界人口 [1.0e8, 4.0e8]。
- **P7-R4 の代理**：ヨーロッパの冬作の知識の前線 [0.6, 1.3] km/年。
- **近東の離陸**：F4・NE1・NE2（近東の作物の人の離陸の年）。`None`（0 年まで離陸なし）は「離陸しない」。
- **冬作の広がり**：冬作を知るノードの数（−5,000・0 年。E・R1 は全期間 103＝中心のまま、A は 1,309・1,605）。

**止める条件（所有者の決定 4、計算の前に固定）**：R2 と R2+R3 の両方で「近東が離陸しない（F4/NE1/NE2 が `None`）」かつ
「冬作の知識が中心の 103 ノードから広がらない（0 年に 103 以下）」なら、穀物は始まらなかったとして、この段で止めて
報告する（参入の仕組みの考え直しは所有者）。

### 2.4 計算の前の予想（未検証の仮説）

- R2 の判定（R1 との比べ）：近東の代表集落の土地は 78.5 → 約 8,000 km² になり、狩り・牧畜の限界生産と $\bar w$ はノードと
  同じ桁に上がるので、穀物の判定の $G$ は大きく下がり、近東の中心の参入は R1（`ne` で 90）より大きく減る（0 に近い）。
  根菜（土地 1/7）は $G$ が下がるが多くは参入する。全期間の判定・参入は R1（4,567・3,736）より少ない。
- R2 の全期間：世界は 0 年で R1 の 91.0 M 以下（75–95 M）。**P7-R2 は外**。近東の離陸なし（`None`）、冬作の知識は 103 のまま、
  P7-R4 は届かない。熱帯南米（−200）は R1 の 15.3 M から ±20 %。
- R2+R3：牧畜の判定の $G$ は家畜のある牧地で大きく正（§1.2）なので、牧畜は判定を通って $1/m$ で始まり、複製子で育つ。
  近東の参入直後の $\bar w/MP_{\rm hunter}$ は大きいまま（5 以上）で、作物は R2 と同じく育たない。牧畜は引き金（知識・道具の
  変化）の年にしか判定されないので、家畜を知った年に $\Lambda=0$ だった所では始まらず、牧畜の広がりは R2 より遅い・狭い
  かもしれない（確信は弱い）。世界は R2 から ±10 %。P7-R2 外、近東の離陸なし、冬作 103。
- したがって**止める条件（§2.3）に当たる**と予想する。
- 費用：R2 の判定は代表集落の網は同じ大きさなので判定一回の費用はほぼ同じ。R2+R3 は牧畜の判定の分だけ多い。どちらも
  Modal で 24 時間以内。

## 3. 診断の窓：判定とノードが合うか（計算の前に決めた条件）

### 3.1 run（手元、一度に一つ）

- `p7_budget.py diag-window p7rep-diag-rep --variant acct-h-entry-batch-open-rep --t0 -7200 --t1 -6900`（R2）、
  続けて `p7rep-diag-herd --variant acct-h-entry-batch-open-rep-herd`（R2+R3）。`PYTHONHASHSEED=0`、seed 0。ノードの組は
  p7-budget §3 と同じ（`nodes-from` は E の `final_knowledge.npz`：`ne`＝冬作の中心、`roots`＝根菜）。フックは読むだけ
  （p7-budget §4.1 でビット同一を確かめた。今回は別の変種なので保存済みの窓との同一性は比べない）。
- `p7_budget.py diag-analyze`（`--ref` なし）で T1–T5 を出し、`p7_rep.py agree` で §3.2 の判定をする。比べの基準として
  E の窓（`p7budget-logs/diag.json`）と R1 の窓（`diag-open.json`）にも同じ判定をかけた（§3.4）。

### 3.2 合うかの判定（`p7_rep.agreement`、閾は計算の前に固定）

組（`ne`・`roots`）ごとに、窓の中で最初に参入した 6 ノード（反実仮想、p7-budget §3.1）について：

- **限界の比**：$\rho$ = 代表集落の 0 年目（(iii) の経路：参入して後は複製子）の作物の $MP_k/\bar w$ ÷ ノードの参入後 1 年目の
  $MP_k/\bar w$。$0.5\le\rho\le2$ のノードが 4 以上。
- **向き**：参入後 10 年目（ノードは 11 年目の記録）の作物の割合が $1/m$ より上か下かが、代表集落 (iii) とノードで同じノードが
  4 以上。
- 両方を満たせば「合う」。参入したノードが 4 未満なら「測れない」（判定の数・参入の数と、判定が参入を出さなかったことを
  報告する。参入が出ないのはそれ自体が「判定がノードの不利を読んだ」ことと合うが、この判定では数えない）。

### 3.3 計算の前の予想（未検証の仮説）

- R2：`roots` は合う（土地の差 7 倍が $\rho\approx5$ の主な元と読む）。`ne` は参入が大きく減り「測れない」か、参入したなら
  $\rho$ は 1,000 前後から 2 以内に下がる（土地の差 100 倍が主な元と読む）。
- R2+R3：`ne` の T5(a)（参入後 1–10 年の $\bar w/MP_{\rm hunter}$）は 5 以上のまま（牧畜は判定を通って入る）。

### 3.4 基準（E・R1 の窓に同じ判定をかけた値。計算の前に出した。`p7rep-logs/agree-base.json`）

| 窓 | 組 | $\rho$（6 ノード、log10 の中央値） | 帯の中 | 向きが同じ | 判定 |
|---|---|---|---|---|---|
| E（`p7budget-diag-win`） | `ne` | 1,325–2,118（3.19） | 0 | 6 | 合わない |
| E | `roots` | 5.1–5.5（0.72） | 0 | 0 | 合わない |
| R1（`p7budget-diag-open`） | `ne` | 992–1,127（3.02） | 0 | 0 | 合わない |
| R1 | `roots` | 4.3–5.5（0.69） | 0 | 5 | 合わない |

## 4. swA の参照（計算の前に決めた条件）

### 4.1 影響を受けたか（実装から直接導かれる性質）

`swA`・`swA-burnt`・`swA-snap` は `ClearingParams(open_layer="swida_open_share")` を持つが層を読み込まない（§1.3）。したがって
保存済みの `p7swida-modal-swA`・`-swA-burnt`・`-swA-snap`（4e17eb4・08fa23f）の伐採は、開けた土地も森林の値で払っていた。
**影響を受けた**。

### 4.2 run

保存済みの swA の run は 4e17eb4（swA・swA-burnt）・08fa23f（swA-snap）の code で、その後に伐採の欠陥の直し（p7-entry §1.4、
「swA の参照は変わる」）などが入った。開けた土地の効果だけを分けるため、この段の commit で**対照と直したものの両方**を回す：

| run | 変種 | 中身 |
|---|---|---|
| `p7rep-modal-swA` | `swA` | 対照（今の code、層なし） |
| `p7rep-modal-swA-burnt` | `swA-burnt` | 対照 |
| `p7rep-modal-swA-snap` | `swA-snap` | 対照（W3 の snapshot） |
| `p7rep-modal-swA-open` | `swA-open` | 層あり（$v(1-s_o)$） |
| `p7rep-modal-swA-burnt-open` | `swA-burnt-open` | 層あり |
| `p7rep-modal-swA-snap-open` | `swA-snap-open` | 層あり |

全て seed 0、−7,200 → 0、Modal `staging`、1 コア、12 GiB、`--timeout` 86,400 秒、`watch --cap-hours 30`、失敗なら新しい dir。

### 4.3 指標と帯（参照。新しい基準なし）

`p7_rep.py swa`：`p7_swida.run_metrics` の世界（−200）、熱帯南米（−200）、ヨーロッパ（−2,200）、冬作のノードの人口
（−2,200）、熱帯南米の焼畑の系の土地の割合（−200）、根菜だけのノードの $a$（−200、`-snap`）、近東の離陸と作物の人
（−2,200）。保存済みの値（`p7swida-modal-logs/metrics-all.json`）、対照、層ありを並べ、**層の効果＝層あり − 対照**（同じ
commit）を出す。帯は `p7_swida.PREREG` の S1・E1（swA 系）、E2・E3（swA-burnt 系）、W3（swA-snap 系）を値のまま当てる
（`p7_rep.PREREG` の `@swA…`）。

### 4.4 計算の前の予想（未検証の仮説）

- 対照と保存済みの差：伐採の欠陥の直し（p7-entry §1.4）などで変わる。向き・大きさは予想しない（記述だけ）。
- 層の効果（層あり − 対照）：開けた割合の大きい所（近東・草原・サバンナ・雑穀の中心）で伐採の人日が減り、作物の土地が
  増える。熱帯南米（森林）とヨーロッパ（森林が主）はほぼ変わらない（±5 %）。S1・E1・E2・W3 の中・外は対照と同じ。
  E3（冬作のノードの人口、swA-burnt で 0）は 0 のまま（swidA では近東の冬作の農が 0 で、伐採の値は効かない：p7-swidA §10 の 4）。
  近東の離陸は対照・層ありとも無い。世界（−200）は層ありが対照より 0–5 % 多い。

## 5. 同一性と検査（最後に）

- regional 4（`p7rep-id-regional`）vs `p7m-id-merged`、world 種 0（`p7rep-id-world`）vs `p7fix-id2-world`、acct-h の窓
  −7,200 → −6,900（`p7rep-id-win`）vs `p7ret-base-win`。`PYTHONHASHSEED=0`。`p7rep-logs/identity.sh`。
- 参入の既定（`land="disc"`、`herd_entry=False`）の判定は、一つずつとまとめてでビット一致（`test_entry_batch.py` の既存の試験）。
  R2・R3 でも一つずつとまとめてでビット一致（`test_batched_judgements_are_bit_identical_with_r2_r3`）。
- `make check`。

## 6. 観測できるかの事前確認

`prereg_check.py p7_rep p7rep-pre --t0 -400 --years 3`（`p7rep-logs/precheck.json`、短い窓 `p7rep-pre-<変種>` の 8 本、
コミット前の作業木、416 秒、最大 RSS 3.73 GB）：`@rep` 17 帯・`@herd` 17 帯・swA 系の 10 帯、計 44 帯が全て `ok`
（`not ok: none`）。P7-R2（`series.json` の 0 年）と P7-R4（`final_knowledge.npz`）は `prereg_check` の対象の外だが、全期間の
窓は必ず両方を書く（p7-budget で確かめた）。
