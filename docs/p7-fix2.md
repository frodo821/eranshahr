# P7 fix2：近東の指標の分母・Modal の受け取りの中断・失敗の再監視・事前確認の未記録

段 `p7-fix2`（ブランチ `p7-fix2`、main aba28d9 から）。課題は `docs/p7-returns-review.md` §3（所有者の再レビュー、
2026-12-25）。

- **凡例**（`docs/p7-acct.md` と同じ）：**観測事実**・**実装から直接導かれる性質**・**検証済みの因果関係**・**未検証の仮説**・
  【仮置】・**要所有者確認**。
- **シミュレーションの code は変えない**：変えたのは `scripts/p7_swida.py`（近東の指標・判定）・`scripts/p7_fix1.py`（判定）・
  `scripts/prereg_check.py`・新しい `scripts/p7_fix2.py`（保存された run からの再計算）と `plugins/eranshahr-modal`（集め役）。
  `src/`・`scenarios/` には触れていない。よって手元の同一性の窓は回していない（§6）。
- Modal は使っていない。保存された run は読むだけ。出力は全て新しい場所 `data/cache/runs/p7fix2-logs/`。
- 各項目は、直す前に今の code で再現し、失敗する試験を書いてから直した。

## 1. §3.1 近東の作物の人の分母（高）

### 1.1 再現（観測事実）

`near_east_metrics` は trace の作物の割合（`crop_share`、作物の行の労働の割合の和）に**総人口**を掛けていた。生産
（`ProductionSystem`、`src/eranshahr/systems/production.py` の `farm`）が使う労働は
H = σ_pu min(P, Ū) + (1 − σ_nf)(P − min(P, Ū)) で、P7 の世界には地物がない（`scenarios.p7.simulate` は `features={}`）ので
都市はなく（Ū = 0）、H = (1 − `rural_nonfarm`) P = 0.9 P。`scripts/p7_win.py` の地域の集計も 0.9 を掛けている。

`p7fix1-modal-acct-h` の trace で再現（再レビューの付録と同じ計算）：

| 年 | 既存の集計（人、総人口が分母） | 農の人が分母（人） |
|---|---:|---:|
| −6,750 | 8,552 | 7,697 |
| −6,725 | 10,644 | 9,580 |
| −6,700 | 12,715 | 11,444 |
| −2,200 | 104,289 | 93,860 |

1 万人に届く最初の観測年は −6,725 → **−6,700**。再レビューの表と全ての桁で同じ。

### 1.2 直し（`scripts/p7_swida.py`）

- `labour_basis(variant)`：その変種の生産の設定（`p7_burn.scenario` の `system_params` の `ProductionParams`）から、
  一人あたりの農の労働 1 − `rural_nonfarm` と冬作（`seasons` が `winter` の作物）を読む。0.9 を書き込まない。
  変種は run の `meta.json` の `variant` から取る。
- `near_east_metrics`：
  - `takeoff`・`crop_persons@<年>`：作物の割合 × **農の人**（上の労働）。登録した帯（swidA の NE1–NE3、fix1 の F4）が読む
    道は同じ名のままで、中身がこの直しの値になる。
  - `takeoff_all_persons`・`crop_persons_all_persons@<年>`：前の数え方（総人口が分母）。登録時の値を再現するために残す。
    前の `metrics` の表にある 16 本の run（swidA の 15 本と acct-h。swS は表に無い）で、前の値と全て一致した
    （`p7fix2-logs/near-east.json` と `p7swida-modal-logs/metrics-all.json`・`p7fix1-modal-logs/metrics.json`）。
  - `winter_crop_persons@<年>`：冬作の行だけの人（snapshot の年、500 年ごと）。今の指標は全作物なので別に記録する。
  - trace と snapshot の割合は各年の状態（その年の配分の後）で、直前の年に実際に使った労働とは違う（docstring に記した）。
- **残したもの**：`swida_metrics` の `pioneer`（最初の集落の底が効くノードの割合、帯ではない診断）は、もともと「人口を農の人の
  代わりに使う近似」と明記されているので変えていない。`p7_win.py` の 0.9 はこの設定では正しく、run の出力（`series.json`）を
  変えるので触れていない。

### 1.3 試験（`tests/scenarios/test_p7_fix2.py`）

- `test_the_farm_share_is_the_productions`：acct-h の農の割合が 1 − `ProductionParams.rural_nonfarm` = 0.9、冬作が rain・stream・
  canal・qanat。
- `test_near_east_counts_farm_persons_and_the_winter_crops_apart`：3 ノードの作り物の run で、前の数え方では −6,725 に離陸、
  農の人では −2,200 に離陸。冬作だけの人は snapshot の年だけ。
- `test_rejudge_replaces_only_the_near_east_section`（`scripts/p7_fix2.py`）。

### 1.4 保存された run からの再計算と判定のやり直し（観測事実）

`scripts/p7_fix2.py near-east`（`p7fix2-logs/near-east.json`、`near-east.log`）と `rejudge`（近東の帯だけ、他の帯の指標は
変わらない）。swidA は `rejudge-swida-2.json`（`rejudge-swida.json` は swS が古い指標の表に無く NE1 を「run 無し」とした最初の
試み。消していない）、fix1 は `rejudge-fix1.json`。

| 帯 | run | 登録の値（総人口が分母） | 直した値（農の人） | 帯 | 判定 |
|---|---|---|---|---|---|
| F4 | acct-h | −6,725 | **−6,700** | [−6,775, −6,675] | 合格のまま |
| NE1 | swS | 離陸せず | 離陸せず | [−6,600, 0]（越えなければ合格） | 合格のまま |
| NE2 | swAB1-use-NH | 離陸せず | 離陸せず | 同上 | 合格のまま |
| NE3 | swAB1-use-NH | 571.1 | **514.0** | [0, 9.0e4] | 合格のまま |

**判定が変わる帯はない。** 他の run（近東の離陸の年、−2,200 年の作物の人）：

| | acct・acct-h・swH・swV | swB1 | swN | 分け方の入った 9 本 |
|---|---|---|---|---|
| 離陸の年（前 → 直し） | −6,725 → −6,700 | −6,725 → −6,700 | −6,700 → −6,700 | 無し → 無し |
| −2,200 年の作物の人（千人） | 104.3 → 93.9 | 104.3 → 93.8 | 96.2 → 86.6 | 0.57–0.61 → 0.51–0.55 |
| 同、冬作だけ（千人、直し） | 93.8 | 93.8 | 86.5 | 0.49–0.52 |

swS と swA は直した後も離陸しない（再レビューのとおり）。acct-h の冬作だけの人は −6,700 年に 11,444（全作物と同じ）、
−2,200 年に 93,790（全作物 93,860 のうち夏作は約 70 人）。

## 2. §3.2 Modal の受け取りの中断（高）

### 2.1 再現

`ModalExecutor._finish` は受け取りの前に `remote.json` を書き、出力先に直接書いていた。最初の 1 バイトの後で接続の例外を出す
模擬の Volume で `_finish` を呼ぶと、`remote.json` と途中までの `out/x.bin` が残り、正常な Volume での再試行は
`remote.json` の `FileExistsError` で止まった（再レビューと同じ）。

### 2.2 直し（`plugins/eranshahr-modal/src/eranshahr_modal/backend.py`）

1. 最初に、既にある `remote.json` が今の結果の記録と同じか（JSON として等しいか）、既にある出力のファイルが記録の SHA-256 と
   同じかを確かめる。違えば `FileExistsError`（同名異内容）で、何も書かない。
2. 足りないファイルだけを一時の場所 `.incoming-<8 桁>/<相対の道>` に受け取り（`xb` で開く：上書きしない）、SHA-256 を確かめる。
   一つでも違えば `OSError` で止まり、本来の名には何も置かない。
3. 全てが確かめられた後で、本来の名へ移す（その間に同名のファイルが現れれば、同じバイトだけを受け入れる）。空になった一時の
   場所だけを消す（中身の残る場所、例えば途中のファイルは残す）。
4. `remote.json`（無ければ）、`meta.json` の順に書く。`meta.json` も上書きしない。

よって中断の後の再試行は最初からやり直せ、同じ結果の記録であることが確かめられる場合だけ続きを使う。途中で止まった試みの
一時のファイルは隠しの場所に残る（消さない）。

### 2.3 試験（`plugins/eranshahr-modal/tests/test_modal_plugin.py`）

- `test_finish_retries_after_an_interrupted_download`：最初のファイルの途中で切れる → 本来の名にファイル無し、`remote.json`
  無し → 正常な Volume で再試行して集まる。
- `test_finish_interrupted_after_some_files_resumes_the_same_record`：2 番目で切れる → 何も確定しない。同じ記録の `remote.json`
  と一つのファイルがある状態からは、足りないファイルだけを受け取る。
- `test_finish_verification_failure_commits_nothing`：SHA-256 が違う → 何も確定しない → 正しい Volume で集まる。
- `test_finish_refuses_the_same_name_with_other_content`：同名異内容の出力、違う記録の `remote.json` → `FileExistsError`、
  既にあるものは変わらず、他に何も書かない。
- 前からの `test_finish_never_overwrites` もそのまま通る。

## 3. §3.3 失敗した仕事が再監視で成功になる（高）

### 3.1 再現

終了コード 7 の記録で `_finish` を呼ぶと `meta.json` を書いて例外になる。同じ場所を `watch` で見直すと、`modal` が import できる
とき（`--group modal`、本番の形）は `collect` が既存の `meta.json` を返し、`watch` は `done` とした。（`modal` が無い開発の
環境では、`collect` の最初の `import modal` が落ち、偶然 `failed` になっていた。試験は `modal` の代わりのモジュールを置いて
本番の道を通す。）

### 3.2 直し

- 新しい例外 `JobExitError`。`_finish`（初回）と `collect` の既存の `meta.json`（再開）の両方で `returncode` を読み、0 でなければ
  （記録が無い場合も）出す。`collect` は `meta.json` を読んだ後で `modal` を import する。
- `watch` は `JobExitError` を `failed` とする。CLI の `collect` は `JobExitError` も `failed: …`・終了コード 3。

### 3.3 試験

`test_nonzero_returncode_is_failed_first_and_on_resume`：初回は `JobExitError`、`collect` の再呼び出しも `JobExitError`、
`watch` は `failed`。終了コード 0 の場所は `collect` が記録を返し `watch` は `done`。

## 4. §3.4 観測の事前確認（中）

### 4.1 再現

- `judge_run` に空の記録を返す指標と帯の道 `typo/takeoff`、許可の末尾 `/takeoff` を渡すと `ok`。
- `p7_swida.cmd_judge` で、`typo/takeoff` の帯は値 `None`・合格（`True`）。
- `short_window("swA", "p7fix1-pre-acct-h", -7200, 50)` は、変種・開始年・期間が違うのに既存の acct-h の窓
  （−400 → −397）を返した（読むだけ、何も回していない）。

### 4.2 直し（`scripts/prereg_check.py`）

- `lookup(rec, path)`：`value`（有限の値）・`none`（鍵があり値が `None`）・`nonfinite`（NaN・無限）・`absent`（鍵が無い、
  明示の `None` の下も）を区別する。
- `judge_run` の判定に `absent`（指標の記録にその道が無い、記録されない名を埋めても無い）と `nonfinite` を足した。
  `PRECHECK_NONE_OK` は**明示の `None`** だけに効き、`absent` は決して `ok` にならない。
- `band_verdict`：判定側の共通の関数。有限の値は帯で合否、許可の末尾の明示の `None` は合格、run 無し・`absent`・
  `nonfinite`・それ以外の `None` は判定しない（`pass` は `None`、`status` に理由）。`p7_swida.judge`（`cmd_judge` から分けた）と
  `p7_fix1.cmd_judge` がこれを使う。
- `short_window` の再利用：窓を回した後に、run の隣に記録 `precheck-window.json`（新しい場所の新しいファイル）を書く：
  変種・t0・t1・snapshot の年・変種の選択肢（`p7_burn.scenario` の `changes`）・code の版。code の版は
  `src`・`scripts`・`scenarios`・`pyproject.toml`・`uv.lock` の HEAD の木の要素の SHA-256 で、これらに未 commit の変更・未追跡の
  ファイルがあれば無し（その窓は再利用しない）。再利用するのは、記録が求めと全て同じで、run 自身の `meta.json`
  （variant・t0・t1・changes）と `snapshots.npz` の年も求めと同じときだけ。違えば違いを並べて止まる（新しい接頭を使う）。
  この記録の無い前の窓（`p7fix1-pre-*` など）は再利用しない。

### 4.3 試験

`tests/scenarios/test_prereg_check.py`：`test_an_absent_path_is_not_ok_even_with_an_allowed_none_ending`・
`test_explicit_none_and_non_finite_values`・`test_lookup_kinds`・`test_band_verdicts`・
`test_swida_judge_does_not_pass_an_absent_takeoff`・`test_short_window_reuses_only_the_same_window`（変種・開始年・期間・code・
選択肢のそれぞれが違えば止まる、同じなら回さず返す）・`test_short_window_refuses_an_unversioned_or_altered_window`（未 commit の
code の窓・記録の無い窓・snapshot の年や `meta.json` が書き換わった窓は止まる）。前からの試験もそのまま通る。

### 4.4 前の結果への影響

- p7-fix1 §4.3・§4.4 の事前確認の窓（`p7fix1-pre-acct-h`、`p7fix1-preswida-<変種>`）に新しい `judge_run` をかけ直した
  （読むだけ、記録 `p7fix2-logs/precheck-again.json`）：F1–F3・F5 `ok`、F4 `empty`、swidA の 17 帯 `ok`・W1–W3 `missing`、
  `-snap` に写すと 20 帯全て `ok`。p7-fix1 の記録と全て同じで、`absent`・`nonfinite` になる帯は無い。再レビューのとおり、
  今回の 5 項目で誤った窓を使った証拠もない（p7-fix1 の窓は全て新しい接頭で回した）。
- swidA の NE1・NE2 の「離陸せず → 合格」は、鍵 `near_east/takeoff` が明示の `None` で記録されているので、新しい判定でも合格
  （`rejudge-swida-2.json` の `status` は `none`）。

## 5. 前の判定の訂正

- `docs/p7-fix1.md` §7.2 の F4：−6,725 → −6,700（帯 [−6,775, −6,675] の中、合格のまま）。日付つきの訂正を書いた。
- `docs/p7-swidA.md` §9.2 の NE1–NE3、§9.3 の近東の 2 行、§10.1 の 1：直した分母で評価し直した。判定は変わらない。日付つきの
  訂正を書いた。
- 登録した値（acct −6,725、1.04e5 など）は文書に残した。

## 6. 同一性と検査

- `src/`・`scenarios/` は変えていない（`git diff --stat main` は `scripts/`・`plugins/eranshahr-modal/`・`tests/`・`docs/` だけ）。
  変えた台本の部分は指標・判定・事前確認の窓の再利用だけで、`p7_burn.py window` の道（`p7_win.cmd_window`）は通らない。
  よって手元の同一性の窓（地域 4・世界の種 0・P7 の窓）は回していない（指示どおり任意）。
- `make check`：ruff check・mypy・pytest は通る（1,700 passed、42 deselected）。**ただし `ruff format --check` は
  `docs/p7-returns-review.md`（所有者の文書、aba28d9）の Python の塊を整形し直すと言って落ちる**（ruff 0.17.7 は Markdown の
  中の Python も見る）。main の aba28d9 でも同じで、この段の変更とは関係しない。所有者の文書なので触れていない（§8）。

## 7. 逸脱

1. 近東の指標の分母は、指示のとおり生産の設定から読む（0.9 を書き込まない）。ただし都市の人（Ū）は trace に無いので、
   P7 に都市が無いこと（`features={}`）に頼っている。都市のある設定で使うなら、当年の Ū を記録する必要がある（再レビューの
   「将来は当年の実労働を季節別に保存」と同じ）。
2. `_finish` は、空になった自分の一時の場所（`.incoming-*`）だけを消す。中身の残る一時の場所は消さない。
3. swidA の判定のやり直しは、近東の帯だけを古い指標の表の上で行った（近東の節だけを差し替え、他の節は前の値のまま）。
   他の帯の指標の code は変えていない。

## 8. 所有者に決めてほしいこと（推奨が先）

1. **`make check` の `ruff format --check` が `docs/p7-returns-review.md` で落ちる**（§6）。**推奨**：所有者がその文書の付録の
   Python の塊を `ruff format` の形にする（中身は変わらない：空行 1 つ、`-6700.` → `-6700.0` など）。代わりに
   `pyproject.toml` で Markdown を format の対象から外す手もある。どちらもこの段ではしていない。
