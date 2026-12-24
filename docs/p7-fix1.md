# P7 fix1：狩りの土地を主の設定へ・Modal の集め役の直し・観測できるかの事前確認・swidA §10.2 の訂正

段 `p7-fix1`（ブランチ `p7-fix1`、main 59b95f9 から）。`docs/p7-swidA.md` §12 の所有者の決定（2026-12-24、調整役から）。
§1–§4 は Modal で回す前に commit する（登録）。§5 以後は回した後に書く。

- **凡例**（`docs/p7-acct.md` と同じ）：**観測事実**・**実装から直接導かれる性質**・**検証済みの因果関係**・**未検証の仮説**・
  【仮置】・**要所有者確認**。
- **既定は切**：この段はシミュレーションの code を変えない（`forage_fallow` は p7-swidA で入った、既定は切）。足したのは
  `scripts/p7_burn.py` の変種 `acct-h` と窓の `--snap-at`（既定は今までどおり）、Modal のプラグインの集め役、
  `scripts/prereg_check.py`・`scripts/p7_fix1.py`。今までの結果はビット単位で同じ（§6）。
- 新しい文献の値は使わない（w_F = 1 は p7-swidA §2.4 の値とラベル「範囲だけ」のまま）。

## 1. 所有者の決定（2026-12-24）

1. 狩りの土地 w_F = 1（`forage_fallow`）を P7 の主の設定に入れる。非農用地・労働の分け方・伐採の予算・伐りやすい土地・
   鉄の R1 + R2 は入れない。新しい主の設定の名は `acct-h`（`acct` は再現できるまま残す）。
2. Modal の集め役（323aa2d）がプリエンプトを失敗と読むのを直す。
3. 観測できるかの事前確認を作り、以後の段の必須の手順にする（`docs/p7-procedure.md`）。
4. `docs/p7-swidA.md` §10.2 の 1 と §3 の 10 の導出（h_{t+1} ∝ h_t^{1/α}）を訂正する（H° も作付けに比例する）。
5. 新しい主の設定を Modal `staging` で 1 本（−7,200 → 0）、次の段の参照として回す。

## 2. `acct-h`：狩りの土地だけを入れる（決定 1）

**実装から直接導かれる性質**（`ProductionSystem._other_land`、`src/eranshahr/systems/production.py`）：

- 狩りの土地 = lf_net − ν_s − P − (1 − w_F) F。lf_net と ν_s は `CroplandParams.non_farm` が入のときだけ作られる：
  `non_farm` が `None` なら lf_net = lf（水面を引かない）、ν_s = 0（`settle` は 0 のまま）。
- `forage_fallow` は `non_farm` と独立に読まれ（`_swida_land` はどちらか一方で真）、`_swida_setup`（分け方・伐採・非農用地・
  伐りやすい土地の準備）は通らない。要るのは休閑（`acct` は入）だけ。
- よって `non_farm` 無しで w_F = 1 を入れると、狩りの土地 = **lf − P**（休閑は全て狩りの土地に数える）。指示の「最小の忠実な
  形」そのもので、別の実装は要らない。
- swidA の `swH` は `{**acct, "hunt": 1.0}` で、まさにこの形だった（非農用地の層も読まない：`needs_layers` は偽）。
  `acct-h` = `{**acct, "hunt": 1.0}` = `swH` と同じ選択肢（`tests/scenarios/test_p7_width_variants.py` の
  `test_acct_h_is_acct_with_the_hunters_on_the_fallow`）。

比べ：`acct` は狩りの土地 = lf − c（c = 作付け + 休閑 + 種の畑 の使う土地）。違いは休閑 F（と種の畑の扱い）だけ。

## 3. Modal の集め役の直し（決定 2、`plugins/eranshahr-modal`）

**観測事実**（2026-12-24 に call graph を読んだ。読むだけ）：p7-swidA の swV・swA（`failed.json` が書かれた）と acct の呼び出しは
今 `SUCCESS` で `get` は結果を返す。p7-sea の `L-100-m04`（プリエンプトで 3 回止まり、回し直されなかった）は今も `FAILURE`
で `get` は時間切れ。つまり一度の `FAILURE` の観察では、回し直される入力と回し直されない入力を分けられない。

直し（`backend.poll_call`、詳細は `docs/p7-modal.md` §6.1 の訂正）：

- 終わりの失敗（`failed.json`、終了コード 3）は (a) `get` 自身が例外を出したとき、(b) `FAILURE` 等が猶予
  `RESTART_GRACE_S` = 6 時間（`--grace`）続いたときだけ。それまでは `preempt.json` を開いて待ち、戻れば `resumed.json`。
- 古い `failed.json` があっても `get` が結果を返せば集める（`recollect.py` の役）。`meta.json` があれば触らない。落とす
  ファイルは上書きしない。
- 自己終了の集め役 `watch`（10 分ごと、上限 16 時間）。
- 試験（`plugins/eranshahr-modal/tests/test_modal_plugin.py`）：回し直される入力を待つ、graph が `FAILURE` のまま `get` が結果を
  返す（swV の型）、猶予の後の失敗（L-100-m04 の型）、`get` の例外は即失敗、`failed-2.json` へ番号、graph が読めなければ待つ、
  `watch` の done・failed・上限、`_finish` は上書きしない。

## 4. 事前登録（回す前に決めた。`scripts/p7_fix1.py` の `PREREG`）

### 4.1 実行

- `acct-h` を 1 本：Modal `staging`、1 コア、6 GiB、12 時間、プリエンプト可、種 0、−7,200 → 0。名 `p7fix1-modal-acct-h`
  （新しい名）。イメージの commit はこの登録の commit。他は回し直さない（参照は p7-swidA の `p7swida-modal-acct`・
  `p7swida-modal-swH`）。
- 集め役は `watch`（10 分ごと、上限 16 時間、自己終了）。終われば `p7_fix1.py metrics`・`judge`。
- 費用の見積もり：swH は 4.18 時間・$0.40（AVX2）。$1 未満（プリエンプトの回し直しで最大約 $0.8）。

### 4.2 予想と帯

参照の数は p7-swidA の Modal の run（`p7swida-modal-logs/metrics-all.json`）。指標は `p7_swida.run_metrics`（swidA の判定と同じ
code）。

| 名 | 指標（−200 年。記のないもの） | 参照 | 帯 | 読み |
|---|---|---|---|---|
| F1 | 世界の人口 | acct 1.71582e8 | [1.68150e8, 1.75014e8]（±2 %） | swH は +0.4 % だった |
| F2 | 世界の人口 | swH 1.72280e8 | [1.72263e8, 1.72297e8]（±1e-4） | 同じ選択肢・同じ code の道。差は backend の雑音（swidA の ISA の違いで 6.2e-5）だけ |
| F3 | 熱帯南アメリカの人口 | acct 3.5979e7 | [3.5979e7, 3.7778e7]（0 – +5 %） | 休閑が狩りに戻るので減らない（swidA の H1 と同じ向き） |
| F4 | 近東の箱の作物の人が 1 万人を越える年 | acct −6,725 | [−6,775, −6,675] | 狩りの土地は近東の離陸を変えない |
| F5 | ヨーロッパの人口（−2,200 年） | acct 8.9620e6 | [8.7828e6, 9.1412e6]（±2 %） | |

- 結果を見た後で帯は変えない。外れたら外れたと報告する。
- `acct-h` は次の段の参照（主の設定）。この 1 本で主の設定を判定し直すことはしない（`docs/evaluation-criteria.md` の判定は
  次の段で）。

### 4.3 観測できるかの事前確認（`docs/p7-procedure.md`、この段から必須）

登録の commit の前に回した（`scripts/prereg_check.py p7_fix1 p7fix1-pre --t0 -400 --years 3`、手元、記録
`data/cache/runs/p7fix1-logs/precheck-fix1.json`、短い窓 `p7fix1-pre-acct-h`、55 秒）：

| 帯 | 判定 | 読み |
|---|---|---|
| F1・F2・F3・F5 | `ok` | |
| F4 | `empty` | 離陸の年は `trace.npz` の `crop_share`・`population`（全ての窓が記録する）から出る。3 年の窓では近東の箱の作物の人が 1 万人に届かないので値が無いだけ（記録されない名ではない）。記録されていない名の一覧（`land_work_share` など）は p7_swida の指標が全ての run に尋ねる分割の変種の名で、F4 には関係しない |

よって登録してよい（`empty` の理由は上）。p7-swidA の PREREG への遡っての適用は §4.4。

### 4.4 遡っての適用：p7-swidA の PREREG（決定 3）

- **回す前の手順のとおり**（短い窓 `--t0 -400 --years 3`、11 変種、`p7fix1-preswida-<変種>`、記録
  `p7fix1-logs/precheck-swida.json`）：S1–S7・E1–E3・H1・N1・V1・C1・NE1–NE3 の 17 帯は `ok`、**W1・W2（swS）と W3（swA）は
  `missing`**（記録されていない名 `land_work_share` ほか。`land_work_share` を定数で答えると値が出る）。終了コード 1。
- 同じ確かめを `--map modal-swS=swS-snap --map modal-swA=swA-snap` で（swidA §11 の 4 で足した変種、`precheck-swida-snap.json`）：
  **20 帯の全てが `ok`**。
- 登録した 13 本の Modal の出力そのもの（`p7swida-modal-*`）にかけても同じ（W1–W3 だけ `missing`）。
- よってこの手順があれば、swidA の W1–W3 は登録の前に捕まえられ、`-snap` の 3 本（約 $1）は要らなかった。

## 5. swidA §10.2 の 1 の訂正の確かめ（決定 4）

所有者の指摘：h_{t+1} ∝ h_t^{1/α} の導出は、基準の労働 H° も作付けに比例することを落としている。調整役の読み（MP_crop は作物の
割合に依らず、置換の式は s について線形。作物が伸びないのは一つの集落を満たしたときの MP_crop < w̄ だから。底があると h* で
止まる。acct の近東の離陸は、N_f/m 集落の土地を少ない作物の人が耕す数え過ぎに乗っているかもしれない）を、写さずに数で
確かめた。訂正の本文は `docs/p7-swidA.md` §3 の 10・§10.2 の 1・§10.4 の 1（日付つき、古い文は打ち消し線で残した）。

### 5.1 道具と run（全て手元、`PYTHONHASHSEED=0`、種 0、新しい run の場所）

- `scripts/p7_fix1.py ne-probe`：P7 の窓 −7,200 → −7,000 を 1 年ずつ回し、`NE_NODES`（近東の箱で acct の −7,000 年の作物の
  割合が大きい 5 ノード：19477・19633・19441・19557・19870、0.012–0.030）の全ての生業の Λ（正味）・H°・H・Y、w̄、年末の
  労働の割合、集落の働き手（分け方の変種）を記録する。`p7fix1-ne-acct`・`p7fix1-ne-swS`（底あり、swidA の swS）・
  `p7fix1-ne-swS-nopioneer`（底なし：swS で `pioneer` だけ切）。各 3 分、一度に一つ（`p7fix1-logs/ne.sh`、12:09–12:18 UTC）。
  - 再現の確かめ：−7,001 年の年末の作物の割合は swidA の煙の試し（`p7swida-smoke200-acct`・`-smoke3-swS`・`-smoke2-swS` の
    trace、−7,000 年）と 3 桁で同じ。
- `ne-report`：MP_k = (1 − α_k) Y_k / H_k、w̄（狩り・漁・牧畜の H で重みをつけた限界の産出）、「一つの集落を満たしたときの」
  MP_crop（同じ Λ・H° の土地を集落の働き手全員 — acct は N_f、swS は底の 100 人 — が同じ作物の比で耕したとき）、h*（その年の
  土地で MP_crop = w̄ となる作物の人）、置換の式の右辺（`labour_transition` の docstring の流れ：σ = s MP/w̄、流れは
  MP の高い方の率、Euler で 1 年）と観測の 1 年の対数の増え。記録 `p7fix1-logs/ne-report.json`。
- `ne-snap`：`p7swida-modal-acct` の snapshot（−6,700 年・−2,200 年）から 1 年の生産を回し直し（`p7_acct.one_year` と同じ
  組み立て）、近東の箱の作物のノード全てで同じ量。記録 `ne-snap-acct-6700.json`・`ne-snap-acct-2200.json`。

### 5.2 数（−7,001 年、5 ノードの範囲）

| | acct | swS（底あり） | swS（底なし） |
|---|---|---|---|
| 作物の人 / ノード | 36–145 | 0.66–1.6 | 0.086–0.23 |
| 作物の割合 | 0.012–0.030 | 2.0e-4–3.4e-4 | 2.8e-5–4.7e-5 |
| h*（MP_crop = w̄ の作物の人） | 37–148 | 0.66–1.6 | 0.084–0.23 |
| MP_crop / w̄ | 1.01–1.02 | 1.00–1.01 | 0.99–1.03 |
| H° / H_crop | 2.5–6.2 | 2.7–6.8 | 2.8–7.4 |
| 集落の働き手 | N_f = 2,918–4,813 | 100（底） | H_crop |
| H° / 集落の働き手 | 0.075–0.078 | 0.042–0.045 | （種の畑が H° のほぼ全て：1 ha、0.64 人） |
| MP_crop（一つの集落を満たしたとき）/ w̄ | 0.047–0.088 | 0.031–0.059 | — |
| w̄（kg/人/年） | 94–175 | 92–173 | 92–173 |
| 置換の式：観測/右辺（4 年×5 ノード） | 0.65–1.09、符号 20/20 | 0.71–1.01、20/20 | 0.84–0.97、20/20 |

- w̄ は牧畜が着く（−7,048 → −7,031 年、作物と同じ頃）と 1.7–3.7 倍になる（53–56 → 94–205）。牧畜・漁・狩りの MP はほぼ等しい
  （例 node 19477：94.0・93.9・93.7、`rain` 94.9）。
- acct の snapshot から：近東の箱の作物のノードの MP_crop（満）/ w̄ は −6,700 年（84 ノード、作物の人 1.14 万、離陸の直後）に
  p10/50/90 = 0.014 / 0.051 / 0.15、−2,200 年（106 ノード、9.4 万人）に 0.022 / 0.19 / 0.32（作物の人の重みで 0.27）。1 以上の
  ノードはどちらも 0。作物の人 / 農の人の中央値 0.011（−6,700）・0.089（−2,200）、H° / 集落の働き手の中央値 0.077。

### 5.3 読み（`docs/p7-swidA.md` の訂正の要約）

- **調整役の読みは、集落の土地が作物の土地を決める範囲では正しい**（実装から直接導かれる性質）：Λ/H° は規模に依らず、集落 =
  H_crop/m なら MP_crop は s に依らない。その MP_crop は w̄ の 3–6 %（swS）なので、作物はその範囲に入れない。
- **ただし実際に観測される状態はその範囲の外**：作物の土地は固定の床（底なし：1 ha の種の畑、底あり：一つの集落）が決め、
  MP_crop は h とともに下がり、MP_crop = w̄ の h* で止まる（観測の作物の人 ≈ h*、MP_crop/w̄ = 0.99–1.03）。s = 0 は引き込みの
  点ではない（底なしでも h* > 0）。置換の式は記録した量からの右辺と符号が全て合い、比 0.65–1.09。
- **「acct では H°/H_crop が膨らむ」は、1 人あたりの比ではなく土地の大きさの話**：釣り合いでは H°/H_crop は Λ/H° と w̄ で
  決まるので、三つの変種でほぼ同じ（2.5–7.4）。違うのは H° そのもの：acct は N_f/m 集落（29–48 集落/ノード）の土地を数え、
  それを 0.4–1.5 集落分の作物の人が耕す。一つの集落を満たした MP_crop は acct の会計でも w̄ の 5–9 %。
- **acct の近東の離陸は、この数え過ぎに乗っている**（数で確かめた実装の性質）：−7,000・−6,700・−2,200 年のどの近東の作物の
  ノードでも、一つの集落を満たした MP_crop は w̄ に届かない。acct の作物の人は h* ∝ H° ∝ N_f で決まる。`acct-h` も同じ会計
  （狩りの土地だけが違う）なので同じ。**要所有者確認**：主の設定の近東の農がこの会計に乗っていることを、次の段の前提に
  してよいか（§8）。

## 6. 同一性（新しい値は切、手元、`PYTHONHASHSEED=0`）

登録の commit a4b0b6d（作業木はきれい）、台本 `data/cache/runs/p7fix1-id-logs/identity.sh`、記録 `out.log`
（2026-12-24T12:36:23Z → 12:53:29Z、17 分）。Modal の spawn（12:35 UTC）の後に回した（Modal は手元の窓に数えない）。

| 比べ | 結果 |
|---|---|
| 地域 4（`p7fix1-id-regional`）vs `p7m-id-merged` | **IDENTICAL** |
| 世界の種 0（`p7fix1-id-world`）vs `p7fix-id2-world` | **IDENTICAL** |
| P7 の窓 acct −7,200 → −6,900（`p7fix1-id-win`）vs main 8c88346 の `p7swida-id-base` | **IDENTICAL**（`run/`）。`trace.npz`・`series.json`・`mass.npy`・`final_knowledge.npz` はバイトも同じ |
| 同じ窓 vs swidA の最後の code 9527de7 の `p7swida-id2-win` | **IDENTICAL**、同じ 4 ファイルはバイトも同じ |
| `make check`（ruff・format・mypy・pytest） | **rc 0**：1,682 passed、42 deselected |

## 7. 実行と結果（Modal staging）

（集めた後に書く。）

## 8. 所有者に決めてほしいこと（推奨が先）

1. **主の設定の近東の農は、土地の数え過ぎ（N_f/m 集落の土地を、農の人の −7,000 年に 1–3 %、−2,200 年に p10–p90 で 0.3–19 % の作物の人が耕す）に乗っている**（§5.3）。
   **推奨**：`acct-h` は次の段の参照としてこのまま使い、次の段で「一つの集落を作物の人で満たしたときの MP_crop が w̄ を
   下回る」理由を (a) 集落あたりの土地（A₀*）、(b) 冬の穀物の Λ/H°、(c) 牧畜の着いた後の w̄ に分けて調べる（swidA §10.4 の 1 の
   書き直し）。分け方（集落 = 作物の人）を主に入れるかは、その後で決める。
2. **集め役の猶予** `RESTART_GRACE_S` = 6 時間（§3）。**推奨**：このまま。回し直しの遅れの観測は最大 3.5 時間。
3. **事前確認の `empty`**（§4.3、`docs/p7-procedure.md` §1 の 4）。**推奨**：理由を段の文書に書けば登録してよい、のまま。

## 9. 逸脱

1. **同一性の P7 の窓の比べ相手**：main 59b95f9 の窓を新しく回さず、main 8c88346 の同じ窓 `p7swida-id-base`（と swidA の
   最後の code 9527de7 の `p7swida-id2-win`）と比べた。8c88346 → 59b95f9 の src・scripts・scenarios・plugins の差は
   `scripts/p7_burn.py` の `-snap` の変種の 7 行だけで（`git diff --stat 9527de7 59b95f9`）、acct の道は変わらない。main の
   checkout には触れないため。
2. swidA の文書の「近東の冬作の 5 ノードの作物の割合 2e-6」（§3 の 10、§8 の表の smoke2）は今の code でも当時の trace でも
   再現しない（同じ 5 ノードで 2.8e-5–4.7e-5）。訂正の中に書いた（打ち消し線）。
3. 事前確認の変種 `acct-h` は commit 37352d5（事前確認の commit）に入り、その試験は a4b0b6d に入った（分け方の都合だけ）。
4. 登録（a4b0b6d）の後で集め役を固くした（手元の接続の誤りで失敗と読まない、`watch` が仕事の 0 でない終了コードと他の
   例外を扱う。試験つき）。今回走っている `watch`（12:36 UTC 開始）は a4b0b6d の code のまま。シミュレーションには触れない。
