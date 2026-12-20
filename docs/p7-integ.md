# P7 の外部レビューの指摘への対応（段 `p7-integ`）

main（7729f60..efb5ad6）への外部レビューの 6 つの指摘を、まず**再現**（落ちる試験、または実データの小さなスクリプト）し、
確かめられたものだけを直した。ブランチ `p7-integ`（main efb5ad6 から）。値は一つも変えていない（正しさの直しだけ）。

| # | 指摘 | 判定 | 直し | コミット | 試験 |
|---|---|---|---|---|---|
| 5 | 作物知識が来年の労働の割合を読む | **確認** | 今年の実現した労働（`Livelihoods.labour`）を読む | 756f9bc | `test_movers_carry_this_years_labour_not_next_years` |
| 1 | 時間の上限で落ちた渡海の弧が海峡の弧として生き返る | **確認** | 海峡の弧は上限の**前**の表で判定 | 0b2d8eb | `test_a_strait_the_table_judged_too_slow_is_not_revived` |
| 4 | 航海（案 E）の候補に海峡の弧が無い、`crossing_arcs=False` が渡らない | **確認** | 経路と同じ一つの関数 `EraCoast.crossing_arcs` | 0b2d8eb | `test_voyage_candidates_are_the_routings_passable_arcs` |
| 6 | `p7_forage arcs` が古い成分と表だけを使う、`run_inputs` が trial-walk3 を誤読 | **確認** | 走りの入力の海岸と同じ定義で数え直す | 0b2d8eb | （スクリプト、§6 の数え直し） |
| 3 | 再開が条件の違いを見ない | **確認** | 条件を checkpoint と meta に記録し、違えば拒む | 5c07ffa | `test_a_checkpoint_does_not_resume_under_other_routing` |
| 2 | Φ の平滑化が海峡・別の成分を越える | **確認** | 経路と同じ「歩ける辺」を Φ・分割・隣接に使う | 94c1986 | `test_phi_does_not_cross_a_strait_and_the_check_sees_a_leak`、`test_groups_on_the_coast_rebuild_when_the_walked_edges_change` |

共通の場所（#1・#4・#6・#2）：`EraCoast.walkable(step, i, j)`（歩ける組：両端が表の陸、同じ陸の成分、歩く表で濡れていない）と
`EraCoast.crossing_arcs(step, choice)`（通れる有向の渡海の弧：表の上限内の弧 + 歩く表の海峡の弧、`closed` なら未判定を除く、
`arcs=False` なら無し）を `src/eranshahr/sealevel/runtime.py` に置き、経路（`SeaCrossings`）・航海（`ArcOutcomes`）・集団
（`walked_edges`・`land_components` のフック）・事後の道具（`p7_forage.py arcs`、`p7_integ.py`）がこれだけを読む。
シナリオの選択は `P7Foragers.crossing_choice()` 一つ（経路と航海の候補が同じものを使う）。

再現と比べの道具：`scripts/p7_integ.py`（`straits`・`phi`・`compare`）。出力は全て `data/cache/runs/p7-integ/`（既存の製品と
実行は読むだけ）。

## #5 作物知識が読む労働の割合（**確認**、756f9bc）

**再現**：生産の系は今年の労働 `shares` で今年を計算した後、`labour_transition` で進めた**来年**の割合 `next_shares` を
`labour_shares` に書く（`production.py` の `LABOUR_SHARES: Update(next_shares.T, ...)`）。作物知識の系は移住の後に走り、
`labour_shares` を読んで「今年動いた人がどの鍵を運ぶか（`s_min` = 0.1）」と P7-Z4 の労働の側を決めていた。つまり今年の
移動を来年の労働で判定していた。`docs/p7-agri.md` §2.2「ある年に j へ動いた人のうち、…k の生計に農の労働の `s_min` 以上を置く
ノードから来た人」は、その年の労働と読むのが自然（指摘どおり）。

- 試験 `test_movers_carry_this_years_labour_not_next_years`（`tests/systems/test_agriculture.py`）：今年の労働（`livelihoods`）は
  狩猟採集だけ、来年の割合（`labour_shares`）は小麦だけ、という置き換えの系で、旧コードは遠いノードへ小麦を運んだ（**落ちた**）。
  逆の組（今年が小麦）では運び、P7-Z4 は今年の労働を報告する。
- 実データのノード 532 の数値（家畜 8.99 % / 19.18 %）は追試していない（同じ仕組みを試験で確かめた）。

**直し**：`CropKnowledge` は `livelihoods`（生産がその年に書く `Livelihoods`）を任意の入力として読み、
`realised_shares(live, table)` = `labour / Σ labour`（農の人が 0 のノードは 0）を運ぶ人の判定と P7-Z4 の両方に使う。
`labour_shares` は読まない。生産の系と、`labour_shares` を読む他の箇所（生産自身が前の年の値として読む、`scripts/p7_agri.py`・
`p7_crop.py` の事後の観測）は変えていない。`labour_shares` を「今年の」の意味で読む P7 以外の系は無い（`grep`、実装の性質）。
作物知識の系は P7 の農耕の窓（`P7Farmers`）だけにあるので、地域と全球の実行は構成からして変わらない（§同一性で確かめた）。

**P7 への効き**（観測事実、`P7Farmers` の窓 −7200 → −6200、種 0、`PYTHONHASHSEED=0`、efb5ad6 と 756f9bc の写しで実行、
`data/cache/runs/p7-integ/farm-before`・`farm-mid`、比べは `compare-farm-before-vs-farm-mid.json`）：

| −6200 の値 | 前（efb5ad6） | #5 の後（756f9bc） | 差 |
|---|---|---|---|
| 人口 | 3.790e9 | 3.494e9 | −7.8 % |
| 作物の農の人 | 3.383e9 | 3.117e9 | −7.9 % |
| 耕地 | 9.98e6 km² | 9.03e6 km² | −9.5 % |
| 家畜（`livestock`）を知るノード | 1,733 | 1,501 | −13 % |
| トウモロコシ / 根菜 / 冬の穀物を知るノード | 1,518 / 1,379 / 463 | 1,501 / 1,377 / 450 | −1 % / 0 % / −3 % |

- 人口の場の相対 L1 差は −6700 で 5.8 %、−6200 で 7.9 %。−7200（出発）は同一。
- 家畜が最も減る：牧畜の労働の割合は年ごとに大きく動き（来年の割合が今年より高い）、`s_min` の判定の境の近くにある
  ノードが多い（仮説：ノード別には数えていない）。

## #3 再開が条件の違いを見ない（**確認**、5c07ffa）

**再現**：`load_checkpoint` は種・期間・系の名前だけを比べていた。checkpoint には経路の図（渡海の弧を含む）と系が保存され、
効果（`SeaCrossings` の選択）と層は新しい実行のもの（`docs/p7-land.md` §5.1）なので、違う条件で再開すると混ざる。

- 試験 `test_a_checkpoint_does_not_resume_under_other_routing`（`tests/sealevel/test_p7_land.py`）：渡海の弧のある実行の
  checkpoint を `CrossingChoice(arcs=False)` の実行に読ませると、旧コードは**黙って読んだ**（落ちた）。同じ組み立てを
  スクリプトで見ると、再開の直後の経路の図に渡海の弧が **2 本**残り、次の段の変わり目で 0 本になった（指摘の合成の例と同じ）。
- `scripts/p7_forage.py run --resume` は checkpoint が無ければ黙って最初から走り、`meta.json` を新しい条件で上書きしていた
  （コードを読んで確認）。

**直し**：

- `engine/checkpoint.py`：checkpoint に**走りの条件**を記録する：効果のクラスと `checkpoint_key()`（`SeaCrossings`：
  `CrossingChoice` の全部と歩く表の有無）、呼び手の `conditions`（JSON にできる写像）。`load_checkpoint(sim, path, conditions)` は
  違いがあれば項目の名前を挙げて `ValueError`。条件を記録していない古い checkpoint は、呼び手が条件を渡すと拒む（確かめられ
  ないため）。渡さない呼び手（今までの試験）は効果の条件だけを比べる。数値の計算は変えていない。
- `scripts/p7_forage.py run`：条件 = 変種・シナリオのクラス・`P7Options` の全部・渡海の選択・`t0`・`t1`・種・`arcs`・`walk`・
  入力の鍵（メッシュ・古気候・表・渡海の表・漁場・歩く表）。新しい実行は `meta.json` に一度だけ書き（`conditions` を含む）、
  checkpoint にも同じものを記録する。`--resume` は checkpoint が無ければ止まり、`meta.json` の条件か checkpoint の条件が違えば
  止まる。再開は `resumes.json` に追記し、`meta.json` は書き換えない。
- 実データでの確かめ（§実行の記録）：`--resume` で無い出力先 → 止まる；10 年の実行の checkpoint を `--variant noarcs`・
  `--no-walk` で再開 → 止まる；同じ条件 → 再開する。

**注意（実装の性質）**：この直しの前に書かれた checkpoint（例 `data/cache/runs/p7-forage/*/checkpoint.pkl`、`p7-fix/trial-walk3`）は
条件を持たないので、`p7_forage.py run --resume` では再開できない（拒む）。

## #1 時間の上限で落ちた弧が海峡の弧として生き返る（**確認**、0b2d8eb）

**再現**（実装の性質と観測事実）：`SeaCrossings.routing` は `crossings.at(k, ℓ, v, T_max)`（上限で切った弧）を「既にある弧」として
`WalkTable.strait_arcs` に渡していた。表が海流込みで判定して上限を超えた（または通れない）組は「弧が無い」と見なされ、静水の
`gap / v` の海峡の弧として足されていた。`docs/p7-fix.md` §3.2 と `walk.py` の設計は「渡海の表に弧の無い濡れた組（60″ の点で
海が見えなかった狭い海峡）」なので、これは設計からのずれ（実装の誤り）。

- 試験 `test_a_strait_the_table_judged_too_slow_is_not_revived`：表が 30 h（a→b）と通れない（b→a）と判定した組を、上限 24 h で
  旧コードは両向きとも海峡の弧（静水 2000 s）で通し、48 h では b→a が消えた（上限を緩めて弧が減る）。**落ちた**。
- 実データ（`p7_integ.py straits` → `straits.json`、時間の表 `crossings-e611f45d90d4ba37cb1c`、歩く表 v3、ℓ 200 km、1.0 m/s）：

| 段 | 上限 | 旧の海峡の弧（有向） | うち表が判定済みの組 | 直した後の海峡の弧 | 24→48 h で消える弧 旧 / 新 |
|---|---|---|---|---|---|
| 0 | 24 h | 8,482 | 1,624 | 6,858 | 8 / 0 |
| 0 | 48 h | 11,060 | **1,056** | 10,004 | |
| −20 | 48 h | 10,488 | 1,084 | 9,404 | 10 / 0 |
| −40 | 48 h | 10,778 | 900 | 9,878 | 4 / 0 |
| −60 | 48 h | 10,352 | 778 | 9,574 | 4 / 0 |
| −80 | 48 h | 9,752 | 668 | 9,084 | 0 / 0 |
| −100 | 48 h | 9,054 | 596 | 8,458 | 0 / 0 |
| −120 | 48 h | 8,452 | 542 | 7,910 | 1 / 0 |

  - 0 m・48 h の生き返りは **1,056 本**、例 39→52 は**海流込み 70.14 h・静水 47.37 h**（逆向き 70.59 h）、0 m で 24→48 h で
    **8 本**が通れなくなる：指摘の数と一致。指摘の「そのうち 288 本は元の表で判定済み」は、比べる「元の表」が何か（`G_max` の
    表か）が分からず追試していない。

**直し**：海峡の弧を足すかは、上限をかける**前**の表の行（`CrossingTable.pairs_at(k)`：その段の全ての有向の行、時間・ℓ・船速に
よらない）で決める。表がどちら向きかでも持つ組には海峡の弧を足さない（遅すぎる・通れないなら弧は無い）。上限・陸の上限・
`closed` の扱いは変えていない。これで弧の集合は上限について単調（全段で消える弧 0、上の表）。

**残る問題（所有者の判断、§判断 1）**：直した後も、表がその段では持たないが**より低い段では持つ**組（60″ の線の水は段とともに
増えるので、その段でも 60″ で水が見えている：表の作成で `T_store` = 96 h・小島の規則・陸の上限などで落ちた組）が海峡の弧を
得ている：0 m・48 h で 10,004 本のうち **4,022 本**（−120 m で 7,910 本のうち 1,068 本）。これは「60″ で海が見えなかった」に
当たらない。低い段の行で見分けられない組（どの段でも表に無いが 60″ で水がある組）もあり、この数は下限。

**P7 への効き**（観測事実、`P7Foragers` 既定の窓 −120,000 → −118,000、種 0、`forage-before`（efb5ad6）と `forage-after`（HEAD））：
人口の和・住むノードの数・到達の年（1・100・1000 人、全地域）は**同じ**。場は −118,000 で 353 ノードが違うが、相対 L1 差
3.6e−97（1e−90 人の桁の値だけ）。農耕の窓（−7200 → −6200）では #5 だけの後と全部の後の差は人口で相対 2.1e−7。

## #4 航海（案 E）の候補（**確認**、0b2d8eb）

**再現**：`ArcOutcomes.candidates` は元の渡海の表（`crossings.at`）だけを読み、歩く表の海峡の弧を持たなかった。案 E の経路
（`VoyageCrossings`）は成分をまたぐ渡海の弧（海峡の弧も同じ印）を外すので、海峡の弧でしか行けない成分には局所交換・移住でも
航海でも行けなかった。`scenarios/p7.py` の `voyage_outcomes` は `CrossingChoice(undetermined=...)` だけを渡し、
`crossing_arcs=False` が候補に渡らなかった（コードを読んで確認）。

- 試験 `test_voyage_candidates_are_the_routings_passable_arcs`（`tests/sealevel/test_voyages.py`）：歩く表で西の陸を二つに分けた
  海岸で、候補が経路の成分をまたぐ弧と一致しなかった（**落ちた**）。
- 実データ（旧コードの経路の成分をまたぐ弧のうち、旧の候補に無いもの、48 h）：0 m 8,372 / 30,176（27.7 %）、−20 m 28.1 %、
  −40 m 30.2 %、−60 m 30.6 %、−80 m 32.3 %、−100 m 31.9 %、−120 m 6,098 / 19,429（31.4 %）。指摘の 28–32 % と一致
  （#1 の生き返りを含む数）。

**直し**：`ArcOutcomes` は `coast.crossing_arcs(step, choice)`（経路と同じ）から成分をまたぐ弧を取る。シナリオは
`crossing_choice()` を経路と候補の両方に渡す（`arcs=False` なら候補は無い：試験）。直した後の候補は経路の成分をまたぐ弧と
同じ（0 m・48 h 29,202 本）。`DriftOutcomes`（漂流の表）は渡海の表を読まないので変えていない。
P7 の既定の実行は案 E を使わないので、§#1 の窓の比べには効かない（案 E の窓は走らせていない）。

## #6 事後の道具（**確認**、0b2d8eb）

**再現**（コードと実データ）：`p7_forage.py arcs` は S0 の陸の成分と `run_inputs` の表（の生の `at`）で数え、歩く表（歩く成分・
海峡の弧）も変種の選択（`closed`）も見ていなかった。`run_inputs` は `meta.json` に `arcs`・`walk` が無い実行を一律に旧の入力
（`gap`、歩く表なし）と読み、`data/cache/runs/p7-fix/trial-walk3`（入力の鍵は時間の表 `crossings-e611f…` と `walk-650d…`）も
`("gap", False)` になった。

**直し**：`run_inputs(d, paths)` は `arcs`・`walk` が無ければ入力の鍵から読む（渡海の表のファイル名が `time`・`gap` の製品の
どちらか、`walk` の鍵の有無；どちらでもなければ誤り）。`arcs` は走りの入力の海岸（`load_coast`：表・渡海の表・歩く表だけ、
古気候は読まない）を作り、走りの `meta.json` の入力の鍵と違えば止まり、`coast.components` と `coast.crossing_arcs`（変種の
`crossing_choice()`）で数える。数えに `strait_arcs`・`frontier_strait` を足した。出力は `--dest`（既定は走りの `arcs.json`、
既にあれば止まる：上書きしない）。

**数え直し**（読むだけ、新しい出力は `data/cache/runs/p7-integ/arcs/`）：

- `p7-forage/trial-120k`・`sens-rsea1`（`gap`、歩く表なし）：古い `arcs.json` と全ての欄が**同じ**（海峡の弧 0）。
- `p7-forage/sens-closed`：未判定を除くので前線の未判定の弧は全ての時点で 0（古い道具は `closed` を見なかった。古い `arcs.json` は
  この実行には無い）。
- `p7-fix/trial-walk3`（`time` + 歩く表 v3）：古い道具が読むはずだった入力（`gap` の表・S0 の成分）と、正しい入力で：

| 時点 | 段 | 前線の弧 旧の読み | 前線の弧 正しい入力 | うち海峡の弧 | 住むノードから出る弧 旧 / 正 |
|---|---|---|---|---|---|
| −120,000 | +2 | 48 | 742 | 127 | 1,353 / 1,710 |
| −116,000 | −8 | 136 | 829 | 110 | 8,666 / 12,032 |
| −112,000 | −35 | 253 | 1,361 | 177 | 16,547 / 24,444 |
| −110,000 | −44 | 197 | 1,230 | 118 | 19,051 / 27,784 |

  （旧の読みは `scratchpad` の小さなスクリプトで同じ数え方をした値。）前線の弧は 5–15 倍：歩く成分は S0 の成分より細かく
  （ジブラルタル・バブ・エル・マンデブ・津軽などが分かれる）、時間の表は `G_max` の表より弧が多い。

## #2 Φ の平滑化が海峡・別の成分を越える（**確認**、94c1986）

**再現**：`PhiOperator` は両端が陸（`land_fraction > 0`）の全ての辺を使い、質量の検査は作用素自身の成分で行っていた。
`docs/p7-groups.md` §1「海岸は流束 0、陸の成分ごとにブロック対角」と食い違う（歩く表の成分・濡れた辺を知らない）。

- 実データ（`p7_integ.py phi` → `phi.json`、表と歩く表 v3、L = 150 km）：

| 段 | 陸の辺 | 別の歩く成分の間の正の重みの辺 | 同じ成分の中の濡れた辺 | ノード 7（1 ノードの成分）に 1,000 人 → 他の成分へ | 作用素の成分の質量誤差 | 海岸の成分の質量誤差 |
|---|---|---|---|---|---|---|
| 0 | 52,583 | **6,947** | 2,087 | **995.16 人** | **1.5e−15** | 0.995 |
| −60 | 56,515 | 6,154 | 1,997 | 995.38 人 | 4.5e−15 | 0.995 |
| −120 | 58,392 | 4,787 | 2,034 | 995.22 人 | 3.3e−15 | 0.995 |

  0 m の数は指摘と一致。直した作用素では他の成分へ 0.0 人、海岸の成分の質量誤差 ≤ 1.1e−16。
- 試験 `test_phi_does_not_cross_a_strait_and_the_check_sees_a_leak`（旧の定義では海峡の向こうへ 100 人を超えて漏れ、旧の検査は
  1e−12 未満で見逃し、海岸の成分の検査は 0.1 を超える）、`test_groups_on_the_coast_rebuild_when_the_walked_edges_change`。

**直し**：`PhiOperator(..., edges=)` と `GroupsSystem(edges=, components=)`。`edges` のフックが使える辺（既定：全て＝今まで
どおり）を与え、Φ・最急上昇・持続の併合・集団の隣接（`W`）が同じ辺（`op.edge_ids`）を使う。`mass_error(phi, pop, components)` は
与えた成分（P7 では海岸の成分）ごとに見る。陸の集合**または使える辺**が変われば分解し直す（海面の段で辺が変われば次の年に）。
P7 では `walked_edges(coast)`・`land_components(coast)`（`sealevel/runtime.py`）を渡す。今は集団の系を持つ P7 のシナリオは無い
（観測だけの系で、`scripts/p7_groups_run.py` は全球と地域の実行）：P7-6 で入れるときにこの二つのフックを渡すこと。既定は
変えていないので全球・地域の集団の観測は同じ。

## 地域と全球の同一性（観測事実、94c1986、`PYTHONHASHSEED=0`）

- 地域の 4 つ（`scripts/g4_identity.py run data/cache/runs/p7integ-id-regional`：P4 `Baseline` 種 1、p6d12 `Modelled` 種 0、
  P6c `Historical` 種 1、`ModelledOnset` 種 0、200–700 年）を `data/cache/runs/p7m-id-merged` と `compare`：**4 つとも IDENTICAL**。
- 全球 G6 `WorldModelled` 種 0（`scripts/g6_run.py --variant default --n 1 --workers 1 --no-figures --out
  data/cache/runs/p7integ-id-world`）の `members/members/seed-0` を `data/cache/runs/p7fix-id2-world` のものと `compare`：**IDENTICAL**。
- `make check`（ruff・mypy・pytest、最後のコミットで）：**合**（1,483 passed、42 deselected：始めの 1,477 + 新しい試験 6）。
  同一性の実行の後のコミットは `scripts/p7_integ.py` と文書だけ（`src` は 94c1986 と同じ）。

## 所有者に決めてほしいこと（推奨を先に）

1. **表がその段で持たないが 60″ で水が見えている組の海峡の弧**（#1 の残り）。**推奨：(c) まず原因を数える診断を走らせ、その
   後 (b) か (a) を決める**。0 m・48 h で海峡の弧 10,004 本のうち少なくとも 4,022 本は、より低い段で表に行がある（＝その段でも
   60″ の線に水がある）のに、表の作成で落ちた組（`T_store` 96 h 超、小島の規則 `islet_max` 10 km、陸の上限など：原因は数えて
   いない）。
   - (a) 今のまま（「その段の表に行が無い」を字義どおり）：表が落とした組を静水の時間で通す。速いが、表が判定した組の一部を
     生き返らせる点で #1 と同じ種類のずれが残る。
   - (b) 低い段で表に行がある組も「判定済み」として海峡の弧を足さない：今あるデータだけでできるが、どの段でも表に無い組は
     見分けられない（下限）。
   - (c) 歩く表の組ごと・段ごとに「60″ の線に水があるか、あれば表がなぜ落としたか」を数える（線の標本化は渡海の表の作成と
     同じ手順で、組は約 18 万：表全体の作り直しより軽い見込み、未測定）。原因が `T_store` なら判定済み（弧なし）、小島の
     規則なら「間の陸のノードを経る」という表の設計どおり弧なし、が自然な読み。
2. **#3 の古い checkpoint**：この直しの前の checkpoint（条件の記録なし）は `p7_forage.py run --resume` で拒まれる。推奨：拒むまま
   （条件を確かめられないものは再開しない）。再開が要る実行があれば、その実行だけ同じコミットで再開するか、最初から走らせる。
3. **#2 の P7 での集団の系**：推奨：P7-6 で集団の系を P7 のシナリオに入れるとき `walked_edges(coast)`・`land_components(coast)` を
   必ず渡す（シナリオの組み立てに置き、試験で確かめる）。今はどのシナリオも P7 で集団の系を使わないので、この段では入れていない。

## まとめ（区別）

- **観測事実**：#1 の 0 m の数（生き返り 1,056、例 39→52 の 70.14 / 47.37 h、24→48 h で消える 8 本）、#4 の 27.7–32.3 %、#2 の
  6,947 辺・995.16 人・1.5e−15 は指摘と一致。#6 の trial-walk3 の前線の弧は旧の読みの 5–15 倍。P7 の窓の差（#5 で人口 −7.8 %、
  家畜を知るノード −13 %；#1/#4/#2/#3/#6 は既定の窓で 1e−90 人の桁と 2e−7）。
- **実装から直接導かれる性質**：海峡の弧の集合は上限について単調（表の行による判定は上限によらない）。経路と航海の候補は同じ
  関数から来る。既定の集団の系・生産・地域と全球のシナリオの経路は変えていないので、それらの結果は変わらない（下の同一性で
  確かめた）。古い checkpoint は呼び手が条件を渡すと再開できない。
- **検証済みの因果関係**：#5 の直しだけで農耕の窓の差が生じ（efb5ad6 → 756f9bc）、その後のコミットの差は 2e−7（756f9bc →
  HEAD）。#2 の漏れは辺の定義によるもので、歩ける辺に限ると 0 になる。#3 の混ざりは経路の図が checkpoint から戻ることによる
  （次の段の変わり目で消える）。
- **未検証の仮説**：#1 の残りの 4,022 本の原因の内訳（判断 1）。家畜の知識が最も減る理由（牧畜の労働の割合の年ごとの揺れ）。
  案 E の窓での効き（走らせていない）。

## 実行の記録（観測事実、`PYTHONHASHSEED=0`、出力は `data/cache/runs/p7-integ/`）

| 何 | 出力 | コード |
|---|---|---|
| 狩猟採集の窓 −120,000 → −118,000（既定：時間の表 + 歩く表 v3）、種 0 | `forage-before`・`forage-after` | efb5ad6 の写し・HEAD の写し |
| 農耕の窓 −7200 → −6200（`P7Farmers`、`scripts/p7_crop.py window`）、種 0 | `farm-before`・`farm-mid`・`farm-after` | efb5ad6・756f9bc・HEAD の写し |
| 比べ | `compare-*.json`（`p7_integ.py compare`） | HEAD |
| #1・#4 の実データ | `straits.json` | HEAD |
| #2 の実データ | `phi.json` | HEAD |
| #6 の数え直し | `arcs/{trial-120k,sens-rsea1,sens-closed,trial-walk3}.json` | HEAD |
| #3 の確かめ | `ck-test`（10 年、5 年ごとの checkpoint） | HEAD |

写しは `git archive` で取り出し、作業木の `.venv` の Python に `PYTHONPATH` で写しの `src` を先に読ませて走らせた
（`ERANSHAHR_DATA_DIR` は作業木の `data`）。#3 の確かめ：`--resume` で出力先が無い → 「no checkpoint」で止まる（終了コード 1）；
`ck-test` を `--variant noarcs`・`--no-walk` で再開 → 「records other run conditions」で止まる；同じ条件 → 再開して終わる。
