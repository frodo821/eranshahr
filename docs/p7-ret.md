# P7 ret 第1段：一つの人日予算と一集落の実入り

[p7-returns-review.md](p7-returns-review.md) §2 の一集落の仕組みを、既定で切った新しい
パラメータとして実装し、§4 の 1–3 を試験にした。$\beta,T,\pi$ は固定せず格子で試した。
事前登録（§4 の 4–5）はまだ行わない。

- 実装：[`clearing.BudgetParams`](../src/eranshahr/systems/clearing.py)、
  `IntensityParams.budget`（既定 `None`）、`ProductionParams.season_days`（既定 `"full"`）、
  [`production.py`](../src/eranshahr/systems/production.py) の `_budget_setup`・
  `_clear_burn`・`_ledger`。
- 一集落の器具と格子：[`scripts/p7_ret.py`](../scripts/p7_ret.py)。
- 試験：[`tests/systems/test_p7_ret.py`](../tests/systems/test_p7_ret.py)（22件）と
  `tests/systems/test_p7_swida.py` の `test_unfunded_fallow_return_is_neither_cleared_nor_burned`。
- 格子の出力（コミットしない）：`data/cache/runs/p7ret-logs/grid-2.json`（種の畑は有償）。
  初版の `grid-1.json`（種の畑は免除が既定）は残してある。

**所有者の決定（2026-12-25）と反映**

1. $\pi$：保留。三つの変種（§1.5）を残し、固定しない。
2. $T=29$（休閑の一巡）を主、$T=10$ と $T=60$ を感度とする。$\beta$ を決める前に、$T$ と
   $\beta$ で符号が割れたときにどちらを「参入あり」とするかを事前登録に書く（§5 に案だけ）。
3. 種の畑は人日で払う。予算モードは常に有償で、労働のない土地も火も出ない。免除の経路は、
   既存のモード（swidA）の同一性のためにだけ残す。
4. swidA の欠陥（資金のない休閑の復帰）は swidA でも直した（§2 の 10、
   [p7-swidA.md](p7-swidA.md) §2.2 の訂正）。
5. 二期作の季節の人日を確かめ、直した（§2 の 5）。

## 1. 実装した定式化

記号は [p7-notation.md](p7-notation.md) と review §2 に従う。$N_f$ は農の人口。
$D=100$ 日/人/年は既存の `ProductionParams.work_days`（「扶養家族を含め一人が年に土地で働く
日数、約 0.4 人の働き手 × 250 日」、[model-description.md](model-description.md) で【導出】）。

### 1.1 配分と状態（§2.1, §2.2）

- 作物の生業の労働割合は「作物の事業」全体（伐採・維持・耕作）の人数とする。新しい状態
  `land_split` $(f_c,f_m)$ が、その中の伐採と維持の割合を持つ。年の配分は次のとおり。
  - $H_{\rm clear}=f_c H_{\rm crop}D$
  - $H_{\rm maint}=f_m H_{\rm crop}D$
  - $H_{{\rm cult},i}=(1-f_c-f_m)H_iD$
  - $H_{{\rm other},j}=H_jD$
  - 合計はちょうど $DN_f$。二期作のノードでも同じ一つの予算（§2 の 5）。
- 集落数 $M=N_f/m$ と領分 $\min(\pi d^2,\Omega/M)$ は acct-h のまま、農の人口全体から
  決める。中心の耕作度は、既存の集落ごとの式の $m$ に $H_{\rm maint}/(DN_f)$ を掛ける。
  100人の補いはない。
- 伐採の予算は $H_{\rm clear}$ だけ。$\ell_nC_n+\ell_rC_r+\ell_TC_T\le H_{\rm clear}$ を、
  既存の `fund`（復帰→受け取った休閑→新規の順）で満たす。
  - 費用 $\ell$ は既存の `clearing_days` の値：成熟林で石器 435 人日/ha、鉄器 58 人日/ha。
    開けた土地では 0。
  - 同じ面積は一つの項にだけ入る。作付中の転作は無償。
  - 季節の上限は $s_cDN_f$（既定で有効）。
  - 使わなかった伐採の人日は `clear_idle` に記録し、年内には戻さない。
- 種の畑（1 ha）は他の新規地と同じく $H_{\rm clear}$ で払う。優先はなく、払えた新規地の
  按分で台帳の `seed_paid_ha` に入る。
- 作物の事業の人日がゼロのノードでは作付の目標をゼロにする。土地も火も出ない。開けた
  土地でも同じ。
- 資金のない休閑の復帰は、全部が休閑に残り、焼かない。
- 予算モードでは、土地のない生業に配った人日を他へ配り直さない（`dt=0` での配り直しをしない）。
  その人日は遊休として記録する。

### 1.2 栽培の基準労働（§2.2）

- 耕作の基準労働は $H^\circ_{\rm cult}=(1-s_{\rm land})\ell P$。$s_{\rm land}$ は
  [p7-swidA.md](p7-swidA.md) の値をそのまま使う（新しい値はない）。
- 作物 $i$ の可能産出には $(1-f_c-f_m)^{1-\alpha_i}$ を掛ける。これで
  $Y_i=\Lambda_i\,((1-f_c-f_m)H_i/H^\circ_{\rm cult})^{1-\alpha_i}$ になる。
- 検査：$f_c+f_m=s_{\rm land}$ のとき、同じ土地での従来の $\Lambda(H/\ell P)^{1-\alpha}$ に
  一致する（試験 `test_reference_allocation_reproduces_the_reference_output`、相対
  $10^{-9}$）。
- $s_{\rm land}$ は配分の下限ではない。$f_c,f_m$ は任意の非負値をとれる。

### 1.3 状態の更新（§2.3）

- $\theta_t$ は前年に実際に焼いた量から来る。当年の配分を変えても $A_0$ は変わらない
  （試験で一致を確認）。
- 当年の面積は、伐採の人日で払った分だけが実現する（種の畑を含む）。
- 狩りの土地は陸から作付を引く。牧草地は陸から系の土地 $P+F$ を引く。
  - 復帰を止めると、狩場は作付の減少と同じだけ増える。
  - 牧草地は新規開墾が減った分だけ増える。
  - 損失を二度引かない（試験で一致）。
- $\theta_{t+1}=\varepsilon\Gamma/\sum(P+F)$、$\Gamma=V_nC_n+V_rC_r+x_FC_T$（swV の植生区分）。
- 台帳は $\Gamma$ を二つに分けて残す。予算モードでは `fire_seed` は常に 0（検査用に残す）。
  - `fire_seed`：人日なしで開いた土地の分。
  - `fire_paid`：人日で伐った分。

### 1.4 台帳 `budget_ledger`

ノードごと、年ごとの列。

- 人日：`available`、`clear_chosen`、`clear_spent`、`clear_idle`、`maint`、`cult`、
  `cult_idle`、`other`、`other_idle`
- 季節別に実現した人日：`days_winter_rows`、`days_summer_rows`、`days_year_rows`
  （通年の行は一度だけ数える）
- `over`：$DN_f$ を超えた日数（予算モードでは 0）
- 土地：`seed_free_ha`（0）、`seed_paid_ha`
- 火：`fire_seed`（0）、`fire_paid`
- `infield_stock`：集落円盤の耕作度の量

`land_split` は当年に選んだ値として出力する。`labour_shares` には、当年に実現した配分と翌年の
選択の両方が既存の状態として残る。

### 1.5 実入り（§2.4）

- $Q_T=\sum_{k<T}\beta^kY_k$（終端価値ゼロ）。
- $G_{i\leftarrow j}(\Delta)=(Q_T(u+\Delta(e_i-e_j))-Q_T(u))/\Delta$。単位は kg/人日。
  - $Y$ は全生業の産出の和。
  - 天候は一定。人口・知識・道具は固定。
- 対照として、永続の終端 $\beta^TY_T/(1-\beta)$ も出す。
- 当年だけ配分を変え、翌年からは次の三つの $\pi$ のどれかに従う（所有者の決定 1 で保留）。
  - `replicator`：既存の労働移行。$(f_c,f_m)$ は基準状態の値 $\bar f$ に戻す。
  - `replicator-held`：既存の労働移行。分岐した年の $(f_c,f_m)$ を保つ。
  - `hold`：分岐した年の配分全体を保つ。
- ゼロからの参入は、外の生業から合計 $\Delta$ を伐採・維持・耕作に同時に移す
  （`joint(1/3)` と、$s_{\rm land}$ の比で分ける `joint(s_land)`）。
  対数微分も仮想の村も使わない。

## 2. 設計が開いていた実装上の選択

どれも既定では切ってある（`budget=None`、`season_days="full"`）。

1. **$\pi$ での土地割合**：既存の複製子には $(f_c,f_m)$ の規則がない。三変種を残す（保留）。
2. **未使用の伐採人日**：年内に他へ戻さず、遊休として記録する（§2.2 の「記録」の側）。
3. **季節の上限**：$H_{\rm clear}\le s_cDN_f$。$s_c$ は既存の `ClearingParams.season_share` の
   値で、新しい値ではない。`season_cap=False` で外せる。
4. **種の畑**（決定 3）：予算モードでは常に有償で、選択肢は消した。
   - 払えた新規地の中で種の畑に優先はない。
   - 作物の事業の人日がゼロなら作付の目標もゼロ。
   - 開けた土地では伐採の費用が 0 なので、耕作の人日が少しでもあれば 1 ha が開く。
5. **二期作の季節の人日**（決定 5）。
   - **確かめた結果（直す前）**：既存の `_seasonal`（[p7-cap.md](p7-cap.md) §2k）は、冬と夏の
     両方の作物があるノードで、季節ごとに農の人の全員が働くとしていた。
     - 基準労働は各季節とも $\ell P/D$ で、$\ell$ は作物の年間の実際の耕作日数（人日/ha）。
     - つまり、各季節が実際の耕作日数と関係なく $D$ を丸ごと持つ。
     - 季節の長さの値は文書にない。季節の割り当ての出典（Sacks et al. 2010、Portmann et al.
       2010）は播種の時期だけで、「範囲だけ」。
     - 例：acct-h（予算なし）で冬穀物・雑穀・牧畜のノードでは、実現した人日が $DN_f$ の
       1.10 倍（1年目）、1.20 倍（10年目）、1.33 倍（30年目）。
     - acct-h の実行では二季のノードは 0（[p7-acct.md](p7-acct.md)）なので、既存の結果では
       この差は現れていなかった。
   - **直した**：`ProductionParams.season_days="annual"` を追加した。予算モードは常にこれ。
     - 冬・夏・通年の行が一つの年の予算 $DN_f$ を分け合う。各作物の人日は実際の耕作日数
       $\ell P$ に対して数える。二季の経済は使わない。
     - 新しい値（季節の長さ）は置いていない。
     - 同じノードで、実現した人日はちょうど $DN_f$ になった（1・10・30年目）。
   - **残る選択（所有者へ）**：季節ごとの作業の上限（農繁期の長さ）は入れていない。入れるには
     季節の長さの値が必要で、出典が無いので【仮置】になる。決めてもらうまで置かない。
6. **`dt=0` の配り直し**：予算モードではしない。土地のない生業の人日は遊休になる。
7. **`land_split` の初期値**：既定値を置かない。状態か `BudgetParams.initial` が必要。
8. **集落の縁**：縁は目標の耕作度で選ぶ（既存）。伐採の人日を全部維持に回すと、伐採の
   要求は残るのに系の土地は増えない（試験）。耕作度が既存の基盤を新しい土地に複製しない。
9. **試験の条件【仮置】**：モデルの値ではなく、試験だけの設定。
   - 気候：近東 18 °C・550 mm、根菜 25 °C・2000 mm。
   - 近東の陸は $\pi\cdot 25$ km²（acct-h の領分の半径 5 km）。
   - 森林か開けた土地か（`swida_open_share` = 0 / 1）は上下の境界として置いた。
   - $\Delta\in\{10,100,1000\}$ 人日。
   - 作物以外の生業の配分は、モデルの初年の配分に比例させた。
10. **swidA の欠陥**（決定 4、直した）。
    - `_clear_burn` は資金のない復帰を「その年の作付の残り」で上限していた。上限を超えた分は
      伐採したとされ、焼かれた。
    - 作物の無くなったノードでも、伐採の人日なしで毎年焼かれていた（試験の集落で
      θ ≈ 0.003/年）。
    - 先に欠陥を再現する試験を書いて失敗を確かめ、その後に直した。
    - 変わるのは伐採（`clearing`）を入れた変種、つまり swA の系統だけ。既定の結果は同一（§6）。

新しい数値は導入していない。使った値（$D$、$\ell$、$s_{\rm land}$、$s_c$、$V$、$\varepsilon$）は
既存の文書の出典ラベルのままである。

## 3. 試験（§4 の 1–3 ほか）

`tests/systems/test_p7_ret.py` 22件と swidA の欠陥の試験 1件、すべて通過。

- **既定で切れている**：`IntensityParams().budget is None`。`BudgetParams` に種の畑の選択肢は
  ない。検証エラー（初期値の和、`all_crops`）。`land_split` がないと止まる。
- **一つの予算**：`available = clear_chosen + maint + cult + cult_idle + other + other_idle`
  （相対 $10^{-12}$）。$0\le$ `clear_spent` $\le\min(H_{\rm clear},s_cDN_f)$。季節の上限が
  効く。
- **§4.1**：根菜（30年後）で、耕作の人日を根菜と狩りの間で $\Delta=1, 0.1$ 移す。
  - 当年の作付・狩場は同一。
  - $G$ は解析的な $\mathrm{MP}_{\rm roots}-\mathrm{MP}_{\rm hunter}$ と一致する
    （許容 $2\times10^{-3}\Delta$）。
  - 移す向きを入れ替えると符号だけが変わり、総人日は $DN_f$ のまま。
- **§4.2**：近東の冬作、作物配分 0 / 0.0115 / 0.0893、森林と開けた土地。維持 10 人日の出所
  を変える。
  - 台帳で、伐採・維持・耕作・他生業がそれぞれ出所の分だけ動く。集落と領分は不変。
  - 種の畑は誰が払ったかが台帳に残る。
    - 作物配分 0 では払われず、土地も出ない。
    - 開けた土地では人日 0 で有償の 1 ha。
    - 森林では $\min(H_{\rm clear}/\ell_n,1)$ ha。
  - 作物配分 0・森林で、耕作だけや維持だけを足しても土地も収穫も出ない。三作業を同時に始めると、
    伐採の人日 $/\ell_n$ ha が開く。
- **§4.3**：根菜 100 人・28 km²、伐採の人日を狩りへ全部移す（30年後の一年）。

  | | 基準 | 伐採ゼロ |
  |---|---|---|
  | 伐採の人日（選択/支出） | 657 / 657 | 0 / 0 |
  | 新規開墾 / 休閑復帰 (ha) | 0.873 / 0.803 | 0 / 0 |
  | 当年の $\theta$ / `fire_paid` | 0.0473 / $4.3\times10^{-4}$ | 0 / 0 |
  | $A_0$（前年までの肥沃度） | 1.863 | 1.863 |
  | 作付 / 休閑 (ha) | 3.25 / 22.00 | 1.76 / 22.62 |
  | 根菜 / 狩り (kg) | 6,495 / 1,697 | 4,230 / 1,810 |

  - 狩場の増分は作付の減少に一致する。牧草地の増分は開かれなかった新規地に一致する。
  - 新たな火はゼロ。
- **土地と火は人日から**：
  - 処女地で伐採ゼロ（$(f_c,f_m)=(0,0.15)$）では、3年間なにも開かず焼かない。耕作の人日は
    遊休になる。
  - 伐採が種の畑に足りない場合は、払えた分だけが開く（$\approx$ 人日 $/\ell_n$）。火は全部
    `fire_paid`。
- **縁**：伐採の人日を全部維持に回すと、伐採の要求は残るが、3年間系の土地は1年目のまま。
- **二期作**：
  - 予算モードでは、季節別の行の和が実現人日に一致し、ちょうど $DN_f$（`over` = 0）。
  - 予算なしでは、`season_days="full"` で実現人日が $DN_f$ を超える（直す前の性質の再現）。
    `"annual"` ではちょうど $DN_f$。
- **swidA**：伐採の季節をほぼ 0 にした swA の集落で、作物が無くなった後に休閑の復帰を開かず、
  θ が 0 になる。直す前は失敗した。
- **方策**：`hold` は配分を保つ。`replicator` は $\bar f$ に戻す。分岐が自身の配分のままなら
  基準経路を再現する。

## 4. 格子の結果（種の畑は有償）

$T\in\{1,10,29,60\}$、$\beta\in\{1,0.97,0.95\}$、終端ゼロ、$\pi$ は三通り。主は $T=29$
（決定 2）。約 5 分、一集落のみ。表の値は $G$（kg/人日）。

### 4.1 根菜：30年後の集落（$f_c=f_m=0.075$、作物の事業 88%）

$\Delta=10$、$\beta=1$ を示す。
- $\Delta=100$ との差は多くが数%以内。小さい値では最大 12% 程度（耕作←狩り、`hold`、
  $T=10$：+0.71 と +0.63）。符号は $\Delta$ で変わらない。
- $\beta=0.97,0.95$ では大きさだけが縮み、符号は変わらない（0.97 は JSON のみ）。
- 初版（種の畑の免除）との差は数%で、符号はすべて同じ。

| 移動 | $\pi$ | T=1 | T=10 | **T=29** | T=60 |
|---|---|---|---|---|---|
| 伐採←狩り | replicator | +2.33 | +8.73 | +12.5 | +17.2 |
| | held | +2.33 | +53.5 | +201 | +515 |
| | hold | +2.33 | +53.7 | +199 | +506 |
| 維持←狩り | replicator | −0.21 | **+1.20** | +2.03 | +2.91 |
| | held | −0.21 | −4.86 | −21.9 | −58.7 |
| | hold | −0.21 | −2.07 | −6.01 | −12.5 |
| 耕作（根菜）←狩り | replicator | +0.06 | +1.48 | +2.33 | +3.23 |
| | held | +0.06 | **−1.95** | −12.2 | −35.3 |
| | hold | +0.06 | +0.71 | +2.91 | +8.59 |
| 維持←根菜 | 全 $\pi$ | −0.26 | −0.29〜−2.9 | 負 | 負 |
| 伐採←根菜 | 全 $\pi$ | +2.27 | 正 | 正 | 正 |

- 逆向きの移動は、ほぼ符号だけが反対になる。
- 永続の終端（$\beta=0.95$、`replicator`）を入れると、維持←狩りは $T=1$ でも +2.61 になる。
  終端ゼロでの $T=1$ の符号は、終端価値に依存する。

### 4.2 近東の冬作（牧畜から移す。他の生業は狩り・牧畜）

**基準経路**
- 作物配分 0 では森林でも開けた土地でも作物は始まらない（0 のまま）。
- 0.0115・0.0893 では、開けた土地で約 0.009 に収束する。森林では 0.0893 が 0.009 に、
  0.0115 が 0.0025 に向かう。
- 牧畜の産出（約 33 t）が全体を占める。

**主の $T=29$ での正の移動**（`replicator`。値は $T=1$ / $T=29,\beta=1$ / $T=29,\beta=0.95$）：

| 条件 | 移動 | $G$ |
|---|---|---|
| 森林・0 | joint(1/3)←牧畜 $\Delta$=100 | −0.47 / **+0.63** / **−0.59** |
| 森林・0.0115 | 伐採←牧畜 $\Delta$=10 | −0.27 / +5.80 / +2.13 |
| 森林・0.0115 | joint(1/3)←牧畜 $\Delta$=10 | −0.42 / **+1.71** / **−0.00** |
| 森林・0.0115 | joint(s_land)←牧畜 $\Delta$=10 | −0.47 / **+0.27** / **−0.76** |
| 開けた・0 | 耕作←牧畜 $\Delta$=10 | +2.04 / +186 / +91 |
| 開けた・0 | joint(1/3)←牧畜 $\Delta$=10 | +1.22 / +184 / +90 |
| 開けた・0 | joint(s_land)←牧畜 $\Delta$=10 | +1.85 / +185 / +91 |

- 他は、$T=29$ でどの $\beta$ でも負（森林・0.0893 と開けた・0.0115・0.0893 は全移動が負）。
- 森林・0 の $\Delta=10$ の参入は全 $T$ で負（例：joint(1/3) は $T=1$ で −0.79、$T=29,\beta=1$ で −8.60、$T=60,\beta=0.95$ で −5.96）。
  3人日の伐採が開く 0.008 ha では、翌年以降の作物が続かない。
- $\Delta=1000$ の同時参入（森林・0）は、$T=60,\beta=1$ でだけ正（+1.99）。
- 開けた・0 の $\Delta=1000$ は $T=60,\beta=1$ でだけ正。$\Delta=10$ より不利。
- `held` と `hold` の符号の変化：`grid-2.json`。主なものは森林・0.0115 の伐採←牧畜（held：
  −0.27 → +25.5）と、開けた・0.0115 の耕作←牧畜（held：−0.33 → +0.65）。

### 4.3 四つの区分

**観測事実**

- 根菜では伐採の実入りが全条件で正。$T=1$ で既に +2.3 kg/人日。伐採ゼロにすると、同じ年の
  作付が 3.25→1.76 ha に減る。
- 根菜の維持←狩りの符号は $\pi$ で決まる。`replicator` では $T\ge10$ で正、`held`・`hold`
  では全 $T$ で負。耕作←狩りは `held` でだけ $T\ge10$ で負に変わる。
- 近東の冬作の参入（森林）は、主の $T=29$ で $\beta=1$ なら正、$\beta=0.95$ なら負（または 0）
  になるものがある。符号が $\beta$ で割れる。
- 近東の開けた土地で作物配分 0 のノードでは、10人日の耕作で始めると $T=1$ から正で、作物が
  約 0.009 に育つ。基準経路は 0 のままなので、作物配分 0 は既存の配分則の下で動かない点である。
- 種の畑を有償にしても、根菜の符号はすべて初版と同じ。

**実装から直接導かれる性質**

- 維持の人日は目標の耕作度（$A_0$ と伐採の要求）だけを上げる。収量は伐採で払った作付面積を
  通してしか増えない。そのため伐採がなければ、維持単独の当年の実入りは移動元の損失だけになる。
- 作物の事業の人日がゼロなら、作付も火もない。開けた土地では伐採の費用が 0 なので、耕作の
  人日だけで 1 ha が開く。森林では伐採の人日が要る。
- `replicator` では、維持に人日を移すと作物の事業の労働割合が上がる。翌年からは $\bar f$ の
  割合で配り直される。つまり $T\ge10$ の値は、主に「作物の事業の人数を一年増やしたことの
  持続」を測っている。
- `held` と `hold` は分岐の配分を永久に保つ。$T$ が長いほど恒久的な方策の差になる。
- 予算モードの二期作は、一つの年の予算を分け合う。季節ごとの上限は無い（§2 の 5）。

**検証済みの因果関係**（同じ状態・天候で、配分だけを変えた比較）

- 伐採の人日をゼロにすると、同年の新規開墾・休閑復帰・その火がゼロになる。作付が減り、
  狩場がその分増える（§3 の §4.3）。
- 伐採がなければ、維持を増やしても系の土地は増えない（試験、3年）。
- 森林で種の畑を払うと、同時参入が開く面積は伐採の人日 $/\ell_n$（試験）。
- swidA の欠陥は、資金のない復帰を作付の残りで上限していたことが原因。上限を外すと、伐採の
  人日のない火が消える（試験）。
- 二季の経済が実現人日を $DN_f$ より大きくしていた（1.10〜1.33 倍）。`annual` ではちょうど
  $DN_f$（試験）。

**未検証の仮説**

- 森林での符号の $\beta$ 依存は、作付の増加が休閑一巡の後半に来るためと推測する（経路は保存
  したが、分解していない）。
- 近東で牧畜に対して冬作が不利なのは、一集落・固定人口・終端ゼロの比較のためかもしれない
  （人口増や定住の便益を入れていない）。
- 根菜で維持の符号が $\pi$ で変わる主因は「作物の事業の人数の持続」と推測する。
  $(f_c,f_m)$ と作物の人数を分けて動かす試験で確かめられる。

## 5. 第2段（§4 の 4–5）への提案。事前登録はまだしない

**「参入あり」の符号の規則（案、決定 2 による）**

- 主：$T=29$。感度：$T=10,60$。$\beta\in\{1,0.97,0.95\}$ は固定しないまま並べる。
- 案 A（推奨）：$T=29$ で、試した全ての $\beta$ について $G>0$ のときだけ「参入あり」とする。
  - $\beta$ で割れたら「未決」とし、参入ありに数えない。
  - 理由：森林・0 の joint（+0.63 / −0.59）のように、割れる例は大きさが小さい。符号を
    $\beta$ の選択に委ねないため。
- 案 B：$\beta=1$ で $G>0$ なら参入ありとし、$\beta<1$ は感度として報告する。
- いずれの案でも、次も報告する。
  - $T=10,60$ との不一致
  - $\Delta$（10/100/1000）での不一致
  - 永続の終端での符号
- 森林と開けた土地は両方残す。結論が両方で同じときだけ伐採制約の効果とする。
- $\pi$ は保留中なので、規則は三つの $\pi$ それぞれで書き、どれを主にするかは $\pi$ の決定後に
  埋める。

**その他**

1. swA の系統の参照は、直した実装で回し直す（§4.4 の比較の前に。p7-swidA.md の訂正）。
2. 季節ごとの上限（農繁期の長さ）は、値の出典が無い。入れるかどうかは所有者に決めてもらう。
   入れる場合は値を探し、なければ【仮置】とする。
3. 短い窓（§4.5）では台帳の人日と `over` を観測量に含める。

## 6. 同一性と検査

`PYTHONHASHSEED=0`、新しいパラメータを切った状態。

| 比較 | ef4c06e（初版） | bb06991（決定の反映、main 34ba206 を merge） |
|---|---|---|
| regional 4 vs `p7m-id-merged` | IDENTICAL | IDENTICAL |
| world seed 0 vs `p7fix-id2-world` | IDENTICAL | IDENTICAL |
| acct-h 窓 −7,200→−6,900 vs `p7ret-base-win`（main aba28d9、新規） | IDENTICAL | IDENTICAL（trace・series・mass・final_knowledge のバイトも同一） |
| `make check` | lint で停止（main の付録。34ba206 で解消） | 通過（1,724 passed） |

- acct-h のこの区間には既存の参照がないため、main の窓を新しいディレクトリで走らせて比べた。
  aba28d9 から 34ba206 までの main に `src` の変更はない。
- 手順：`data/cache/runs/p7ret-logs/identity.sh`、`identity2.sh`。

## 7. 参入の符号規則 A・B の比較：一集落の試験地（計算する前に記録、2026-12-25）

所有者の決定（2026-12-25）による。この節は $G$ を計算する前に書いてコミットする。合わせ込みは
しない：試験地・条件・期待・採点は以下で固定し、結果を見て変えない。

### 7.1 試験地と文献に基づく期待

DOI はすべて Crossref で書誌（題・第一著者・年・誌）を確かめた。引用は読んだ本文または要旨の
原文。ラベル：**支持**（文が述べる）、**範囲だけ**（範囲・定性的な限界だけ、または「may」）、
**除外**（期待が試験の仕組みの外にある、または支持できない）。座標で出典の無いものは
【推定】（0.5° のセルを選ぶためだけに使う）。

| # | 試験地 | 時期（暦年） | 作物 | 植生 | 期待 | ラベル |
|---|---|---|---|---|---|---|
| S1 | Kuk、ニューギニア高地（標高約 1,550 m、【推定】5.8°S 144.3°E） | 前 8000 年 | 根菜 | 森林（下部山地雨林） | 参入あり | 支持 |
| S2 | Chiriquí、パナマ西部（標高 750 m、【推定】8.5°N 82.5°W） | 前 5000 年 | 根菜（感度：トウモロコシ） | 森林（前山地湿潤林） | 参入あり | 支持 |
| S3 | Jerf el Ahmar、ユーフラテス中流（【推定】36.4°N 38.2°E） | 前 9000 年 | 冬の穀物 | 開けた林・ステップ | 参入あり | 支持 |
| S4 | シリアの乾燥地（年降水がおよそ 200 mm 未満の 0.5° セル、§7.2 で選ぶ） | 前 7000 年 | 冬の穀物 | 開けた土地（ステップ） | 参入なし | 範囲だけ（閾値は現代の農学の区分） |
| S5 | フィンランド南部の北方林（【推定】62°N 26°E） | 前 3000 年 | 冬の穀物 | 森林 | 参入なし（または限界的） | 範囲だけ（「may」） |
| S6 | エルテベレ、デンマーク（【推定】55.5°N 10°E） | 前 5000 年 | 冬の穀物 | — | 長く参入なし | 除外（下記） |

出典と引用：

- **S1**：Denham et al. 2003, *Science*, 10.1126/science.1085255（"Origins of Agriculture at Kuk
  Swamp in the Highlands of New Guinea"）。要旨："Plant exploitation and some cultivation occurred
  on the wetland margin at 10,220 to 9910 cal yr B.P. (phase 1), mounding cultivation began by
  6950 to 6440 cal yr B.P. … Clearance of lower montane rainforests began in the early Holocene
  … Taro (Colocasia esculenta) was utilized in the early Holocene, and bananas (Musa spp.) were
  intensively cultivated by at least 6950 to 6440 cal yr B.P." 位置：Golson 2017（ANU 叢書の章）,
  10.22459/ta46.07.2017.01："Kuk Swamp is situated at an altitude of about 1550 m some 12–13 km
  northeast of Mount Hagen town in the upper Wahgi Valley"。座標は【推定】。山地であって低地の
  湿潤熱帯ではない。
- **S2**：Dickau, Ranere & Cooke 2007, *PNAS*, 10.1073/pnas.0611605104。要旨："Starch evidence from
  preceramic sites in the less seasonal, humid premontane forests of Chiriquí province, western
  Panama, shows that maize and root crops were present by 7400-5600 cal BP"。本文："located … at
  750 m above mean sea level"、"This area receives 3,000–3,500 mm of rainfall annually (16) and lies
  within the premontane humid forest zone (17)"、"cultivation shifted to swidden agriculture"。
  降水は現代の範囲。座標は【推定】。
- **S3**：Douché & Willcox 2023, *Veg. Hist. Archaeobot.*, 10.1007/s00334-023-00906-4："during the
  early Holocene an open woodland steppe-forest with Pistacia atlantica, Amygdalus sp. and possibly
  Quercus sp. was present in the area"（現代の年降水 150–200 mm とも書く）。Arranz-Otaegui et al.
  2016, *PNAS*, 10.1073/pnas.1612797113："during Pre-Pottery Neolithic A (PPNA) cultivation of wild
  cereal species was common in regions such as the southern-central Levant and the Upper Euphrates
  area"。Willcox 2009, *The Holocene*, 10.1177/0959683608098961（要旨）："combined with an increase
  in rainfall, we suggest cultivation developed into a sustainable economy"。座標は【推定】。
- **S4**：FAO 2003「Fertilizer use by crop in the Syrian Arab Republic」（DOI なし、
  https://www.fao.org/4/Y4732E/y4732e06.htm）："Zone 4 A marginal zone … with an annual rainfall
  between 200 and 250 mm … suitable only for barley or for permanent grazing"、"Zone 5 Desert and
  steppe zone… not suitable for rainfed cropping"（表 1 の Zone 5 の平均 136 mm）。Kaniewski et al.
  2012, *PNAS*, 10.1073/pnas.1116304109："rain-fed (> 250 mm/y−1) agriculture has been practiced
  since the earliest domestication of plants"、"barley (MAP 200–300 mm/y−1)"。どれも現代の値
  なので範囲だけ。
- **S5**：Lahtinen & Rowley-Conwy 2013, *Eur. J. Archaeol.*, 10.1179/1461957113y.000000000040
  （要旨）："Cultivation of cereals in Finland may have started as late as the start of the Iron Age
  in c. 500 BC"。Hakonen 2021, *Arctic Anthropology*, 10.3368/aa.58.1.34（要旨）："a split of the
  north and south into what is commonly interpreted as forager and agricultural subsistence
  contexts"。「may」なので範囲だけ。
- **S6**：Allentoft et al. 2024, *Nature*, 10.1038/s41586-023-06862-3（要旨）："Although the
  Neolithic transition was delayed by more than a millennium relative to Central Europe, it was
  very abrupt"。Meadows et al. 2024, *Quat. Sci. Rev.*, 10.1016/j.quascirev.2024.108745（要旨は
  bioRxiv 版 10.1101/2024.05.06.592700 で読んだ）："the overwhelming importance of the eelgrass
  biotope … may be key to understanding the much-discussed delay in the transition to farming"。
  文献が遅れの理由とする水産資源（と後から来た農耕民）は、一集落の試験の器具に無い（漁の生業の
  層を置いていない）。**採点から除外**する。

どの文献も、当時の降水・気温の値は与えない（現代の値だけ）。

### 7.2 試験の条件（固定）

- 気候：Beyer et al. 2020（既存の生データ `LateQuaternary_Environment.nc`、CC BY 4.0、新しい
  取得なし）の、試験地の 0.5° セルの、時期に最も近い時間断面。
  - 年平均気温 = 月平均気温の平均、年降水 = 月降水の和。
  - 夏の雨の割合 $r = P_{wq}/(P_{wq}+P_{cq})$ は、月の値の最暖・最寒の 3 か月から求める。
  - 全球の実行の気候は CHELSA-TraCE21k だが、月の値を持つのは Beyer だけなので Beyer で
    そろえる（逸脱として記録する）。
  - S4 のセル：36°N–33°N、37°E–40°E の中で、前 7000 年の断面の年降水が 200 mm 未満で最も
    北東の陸のセル（計算の前に決める規則）。
- 集落：農の人 100 人、陸 $\pi\cdot 25$ km²、石器、知っている作物は表の作物だけ。牧畜は置かない
  （家畜の有無は試験地ごとに支持できないため【仮置】でそろえる）。標高は全試験地で 200 m
  （既存の器具の既定値）。
- 出発点：作物の配分 0。作物以外の配分は器具の既定（`base_shares`）。$(f_c,f_m)=(0.1,0.1)$。
- 参入の移動：`joint(1/3)`（伐採・維持・耕作に 1/3 ずつ）。移す元は基準の配分で最大の
  作物以外の生業。$\Delta=100$ 人日（一人の一年 $D$）を主、$\Delta=10, 1000$ を感度とする。
- $\pi$：主は `open-loop`、感度は `closed-loop-base`（§1.5）。
- 季節の上限：主は無し。感度として、§2 の 11 の LGP の上限を入れた場合も出す。

### 7.3 採点（固定）

- 規則 A：$T=29$ で、$\beta\in\{1,0.97,0.95\}$ の全てで $G>0$ なら「参入あり」、全てで
  $G\le0$ なら「参入なし」、割れたら「未決」。
- 規則 B：$T=29,\beta=1$ で $G>0$ なら「参入あり」、そうでなければ「参入なし」。
- 当たり：期待と判定が一致。外れ：不一致。未決は当たりにも外れにも数えず、別に数える。
- 主の採点は「支持」の試験地（S1–S3）だけ。「範囲だけ」（S4, S5）は副の採点として別に示す。
  S6 は除外する。
- 主の条件（`open-loop`、$\Delta=100$、上限なし）の表を主とし、他の条件は感度として並べる。
