# 戦争の始まり（onset）の文献調査と、eranshahr への提案

戦争が**いつ、誰と誰の間で**始まるかのモデルのための文献調査（2026-12-14）。いまのモデルには、戦争の疲弊（§13.1）、
講和の交渉と情報の収束（§13.2、§13.8、§13.12–13.13）、結束・継承の危機・離反（§13.3）、野戦軍（§13.4、§13.14）、
休戦と再開（§13.15）がある（節番号は `docs/p6-borders.md`）。しかし二国の**最初の**戦争はシナリオのフック（`War`）が
与えるだけで、全球（紀元 1 年、約 100 km のメッシュ）ではフックがないので戦争が始まらない（§13.15 の「全球への持ち越し」）。

- **状態（2026-12-14）**：§8 の推奨をすべて採用し、§6.2 の減らした形を `BorderModel` に実装した（`onset`、既定は切；`docs/p6-borders.md` §13.16）。`F` は `food_ratio` から境界のモデルが計算（`demography` は変えていない）、`N` は CHELSA `bio12` の層から（層がなければ 0、表に明示）。サーサーン朝の一つずつ外す比較：ローマ–ペルシアの戦争は 38.5（史実 ~9）、平和は 2 年。主因は短い戦争と `R` の正の帰還（`R` を外すと 8.5 回）。2026-12-15 の修正：`R` を減衰つきの戦争の年の割合（`β_R = ln 3 / 0.375` ≈ 2.93）にし、境の長さの因子に上限 3 （一時しのぎ）を置いて 17 回、平和 7 年、IoU 600 0.86。`h_0` は 0.01 のまま、合わせ込みなし。交渉の形（§8 の 1 (b)）は未実装。
- 凡例は `docs/p6-borders.md` と同じ：**推奨**＝この文書の提案、**要確認**＝確かめられなかった事実・置き方、
  **実測**＝この文書のために 2026-12-14 に測った値（スクラッチのスクリプト。コードは変えていない）。
- 方針（所有者の決定、P4.4）：地域ごとにデータへ合わせ込まない。係数は文献の目安で置き、全球で意味のある少数の
  パラメータ（ここでは基準の危険率 `h_0` 一つ）だけを全球の目標で合わせる。サーサーン朝の地域は**検証**に使い、合わせない。
- DOI は Crossref API（`api.crossref.org`）で著者・年・題を照合した。DOI の無いものは URL か「要確認」。DOI は作っていない。

## 0. 要約

| 問い | 答え（推奨） |
|---|---|
| 理論の核 | 戦争は「交渉の失敗」（Fearon 1995：私的情報、約束の問題（力の移り変わり・予防戦争）、分けられない争点）。その上に**機会と意思**（Most & Starr 1989）：機会＝接していること、意思＝力の変化・争点・競合の歴史・内外の弱み |
| 最も強い実証 | **接していること**（Bremer 1992：陸・海で接する二国の戦争の始まりは 1 年あたり 0.0045、接しない二国の 35 倍；多変量のポアソン回帰で係数 1.68–1.78、約 5.5 倍）。釣り合い（大差でない）は係数 0.61（約 1.8 倍）。始まりの 72 % は接する二国の間（85 件中 61 件） |
| 前近代の特徴 | 草原と農耕の境（Turchin et al. 2013：100 km の格子、境の長さに比例する攻撃、軍事技術の草原からの拡散で帝国の密度の分散の 65 % を説明）。気候と食料の圧迫（Zhang et al. 2007；Bai & Kung 2011；Hsiang et al. 2013：気候の 1 標準偏差で集団間の紛争 +14 %）。継承の危機（Kokkonen & Sundell 2020） |
| 推奨のモデル | 隣り合う二国ごとの**危険率**（年あたり）：`h_ij = h_0 · (L_ij/L_0) · e^{−β_P |2π−1|} · e^{β_Δ |Δ_ij|} · e^{β_R R_ij + β_C C_ij} · e^{β_O (w_i + w_j)} · e^{β_F F + β_N N_ij} · fit`。境の長さ・力の釣り合いと変化・競合の歴史・失った地の要求・相手の弱み（危機・疲弊）・食料の圧迫・草原の境。すべてモデルが既に持つか、境界の状態から計算できる量（§6） |
| 再開との合成 | **競合するリスクとして足す**（推奨）：`h = h_onset + h_renewal`。休戦の記録のある組では onset 側の力の変化の項を切る（再開が講和からの変化を数える）。§13.15 の検証はそのまま残る |
| 合わせるもの | `h_0` だけ（目安 0.01/年：釣り合った二国、境 1000 km、歴史なし）。全球の目標（前近代の大国の戦争の頻度）で合わせ、サーサーン朝の地域と紀元 1 年は検証に使う |
| 検証の目標 | 政体・世紀あたりの戦争（大きな政体で 3–8）、隣国どうしの戦争の割合（≥ 85 %、要確認）、戦争の年の割合（主な大国で 0.3–0.7）、戦争の長さの分布（中央値 数年、長い裾）。紀元 1 年の Cliopatria：44 政体、接する組 70（実測） |

## 1. 問い

1. 全球の実行で、二国の**最初の**戦争をどう始めるか（フックなし）。
2. 誰と誰の間で：接していること（境の長さ）、力、歴史、内外の状態のどれが効き、どれほど効くか。
3. いつ：危険率は時間とともに何で変わるか（力の変化、危機、飢饉、気候の衝撃、前の戦争からの年数）。
4. 前近代（1816 年の COW より前）の実証で使えるものはあるか。数値はどこまで決まるか。
5. 既存の計算モデル（GeoSim、Turchin 2013 など）はどんな規則で、どう検証したか。
6. いまの休戦と再開（§13.15）とどう合わせるか。何を検証の目標にするか。

## 2. 理論

### 2.1 交渉の失敗（合理的な説明）

- **Fearon (1995)**：戦争は費用がかかるので、両者にとって戦争より良い取り決めの範囲が必ずある。それでも戦争が起きるのは
  (a) **私的な情報と偽る誘因**（相手の強さと決意を知らず、楽観した側が範囲を外れた要求をする）、(b) **約束の問題**
  （力が移り変わるとき、強くなる側は今の取り決めを守ると約束できない。弱くなる側の**予防戦争**、先制の利の大きいときの
  先制攻撃）、(c) **分けられない争点**（聖地、王位）。
- **Powell (2006)**：多くの戦争の説明（予防戦争、先制、分けられない争点、長い戦争）は、力の分布の**大きく速い移り変わり**
  による約束の問題の一つの形に帰着する。
- **Gartzke (1999)**：合理的な説明では戦争の起きる時は本質的に予測しにくい（「誤差項の中」）。モデルの帰結：始まりは
  決定的な規則でなく**確率（危険率）**で表すのが自然。
- **Kim & Morrow (1992)**：力の移り変わりが戦争につながるのは、移り変わりの速さと両者の危険への態度・不満の組み合わせによる。
- eranshahr の対応：(a) は §13.8 の信念（`belief_bias`、`belief_noise`）、(b) は §13.15 の釣り合いの変化 `Δ`、(c) は
  継承の争い（§13.3）。始まりにも同じ量を使えば、始まり・講和・再開が一つの理屈でつながる。

### 2.2 力の移行と優越（Organski & Kugler 1980；Lemke & Werner 1996；Lemke 2002；Hegre 2008）

- 力の移行論：主な大国どうしの戦争は、不満を持つ挑戦者が支配国に**追いつくとき（釣り合い）**に起きやすく、優越の下では
  起きにくい。地域の階層（Lemke 2002）にも広げられた。
- 実証の大きさは控えめ：Bremer (1992) の二変量では大差（10 倍超）の組の 1.3 倍程度、多変量で係数 0.61（約 1.8 倍）。
  Hegre (2008)：**優越は平和にし、二国の大きさ（力の総量）は戦争を増やす**（"preponderance may pacify, but power kills"）。
- 誰が始めるか：挑戦者（強くなる側、Organski）か、弱くなる側の予防戦争（Powell）かは理論で割れる。実証も混ざる（要確認）。

### 2.3 領土と「戦争への段階」（Vasquez 1993、2009；Senese & Vasquez 2003、2008；Hensel 2001；Hensel et al. 2008）

- 領土の争点は他の争点より軍事化し戦争に至りやすい。接していることの効果の多くは「領土をめぐる争い」の効果
  （Senese 2005：接していることと領土の争点の両方が効く）。
- 戦争への段階：領土の争い → 力による解決の試み（同盟、軍拡）→ 繰り返す危機 → 戦争。前の争いが未解決で残るほど
  次が起きやすい（Hensel 1994：繰り返す軍事化した争い、膠着で終わったものほど早く再発）。
- eranshahr の対応：**講和で失った単位**（§13.2 の割譲）は失った側の「要求」として残る。これは §13.15 の争点の残り `U` より
  長く続く（失地の回復は世代を越える）。

### 2.4 競合（rivalry）（Goertz & Diehl 1993、1995；Diehl & Goertz 2000；Klein, Goertz & Diehl 2006；Thompson 2001；Colaresi, Rasler & Thompson 2008）

- 戦争は少数の組に集中する。Diehl & Goertz (2000) は 1816 年以後に 1166 の競合、そのうち 63 を「長く続く競合」と数える。
  長く続く競合が戦争の約半分を占める、Thompson 流の「戦略的な競合」では 8 割近く（**要確認**：二次資料の数値。原典の表で
  確かめていない）。
- 競合は「政治的な衝撃」（独立、体制の変化、世界大戦）で始まり終わりやすい（Goertz & Diehl 1995）。
- eranshahr の対応：二国の過去の戦争の数を減衰つきで数える `R_ij`。

### 2.5 機会と意思（Most & Starr 1989；Starr & Most 1976；Siverson & Starr 1991）

- 戦争には**機会**（届くこと、接していること、相手が弱っていること）と**意思**（得るものがあると見ること）の両方が要る。
  境界は機会（相互作用の量）と意思（争点）の両方を作る（Starr & Most 1976）。戦争は国境と同盟を通して**拡散**する
  （Siverson & Starr 1991）。他で戦争が起きている間は次の戦争が起きやすい（Levy 1983 の「伝染」、要確認）。
- eranshahr の対応：機会＝境の長さ `L_ij`、相手の弱み `w_j`（危機・疲弊・他の戦争）。意思＝力の変化・要求・競合。

### 2.6 危険な二国（Bremer 1992）

COW の 1816–1965 年、202,778 の二国・年、85 の二国の戦争の始まり（前年の値で説明）。二変量の始まりの確率（1000 あたり）：
陸で接する 4.55、海で接する（150 マイル以内）4.31、接しない 0.13。大国どうし 2.21、大国と小国 1.14、小国どうし 0.23。
多変量（表 4、ポアソン回帰）：接する 1.683、両方とも民主的でない 1.273、両方とも先進 −1.412、少なくとも一方が大国 0.545、
大きな力の差がない 0.607、同盟 −1.464（両方軍事化と同盟の交互作用 +1.541）。影響の順：接していること ≫ 体制・発展 >
力の地位・力の差。数値は §5 の表にまとめる。

### 2.7 指導者と国内政治（Chiozza & Goemans 2003、2004、2011；Fearon 1994）

- **陽動戦争**（国内で危うい指導者が外に戦争を起こす）の実証は弱いか逆：Chiozza & Goemans (2003) "Peace through
  insecurity"：地位の危うい指導者は危機を**始めにくい**。2011 年の本は、失脚が「力ずくで」起こりうる指導者は賭けに出やすいと
  論じる（形による）。前近代の扱い：自分の危機は**始める力を下げる**（いまの `fit_rev` と同じ向き）とするのが安全。
- 前近代の君主：女王の治める政体は戦争により多く加わった（Dube & Harish 2020：作業論文で +27 %、独身の女王は攻められ、
  既婚の女王は攻めた。公刊版の大きさは**要確認**）。王の自然死（継承）は内戦の危険を大きく上げ、長子相続はそれを抑えた
  （Kokkonen & Sundell 2014、2020；Kokkonen, Møller & Sundell 2022 の 5 章は国家間の戦争も扱う。大きさは**要確認**）。
  男子の後継ぎがいないと紛争が増えた（Acharya & Lee 2019、要確認）。→ 相手の継承の危機は**機会**（外から攻められる）。

### 2.8 構造・人口（Turchin & Nefedov 2009；Goldstone 1991）

構造・人口の理論：人口の圧迫とエリートの過剰が国家の財政危機と内乱を生み、200–300 年の世俗的な周期になる。外への戦争より
**内の崩壊**の理論で、eranshahr では §13.3 の結束・危機がこれにあたる。始まりへの効き方は「弱った国は攻められる」（機会）。

## 3. 前近代の実証

### 3.1 データ

| 出典 | 範囲 | 何に使えるか |
|---|---|---|
| Brecke の Conflict Catalog（Brecke 1999、要確認：版・配布先） | 1400 年以後、全世界の暴力的な紛争（国家間と内戦を含む） | 1400–1600 年の地域ごとの戦争の始まりの頻度（`h_0` の全球の目標）。Zhang et al. (2007)、Iyigun, Nunn & Qian (2017) が使った |
| Clodfelter (2017) | 1492–2015 の戦争の損失 | 長さ・規模 |
| Wright (1942)・Levy (1983) | 1480/1495 年以後の大国の戦争 | 大国の戦争の年の割合。Hoffman (2012) 表 1 はこれから「主な欧州の大国が戦争をしていた時の割合」を 1550–1600 で 71 %、1600–50 で 66 %、以後 54・43・29・36 % とする |
| Cioffi-Revilla & Lai (1995、2001) | 古代中国 前 2700–前 722 | 前近代の国家体系の戦争の始まり。戦争の頻度は周で最大だが近代（1816–1980）の約 10 分の 1（要旨の要約、**要確認**）。始まりは「伝染」より「抑制」 |
| Seshat（Turchin et al. 2017、2018；Turchin et al. 2021 の軍事技術） | 前 1 万年–1900、世界の標本の政体 | 軍事技術（騎兵、鉄、火器）と社会の複雑さ。戦争の始まりの一覧そのものではない |
| Cliopatria（Bennett et al. 2025、`docs/references.md`） | 前 3400–2024、政体の領域 | 隣り合う組（機会）、領域の変化から戦争の結果を推す。いまの既定の史実の境界 |
| 中国の正史の戦争の年表（Bai & Kung 2011、Zhang et al. 2006 が使った『中国歴代戦争年表』、要確認） | 前 221–1911 | 遊牧と定住の戦争の始まりの時系列 |

注意：COW の「戦争」は戦死 1000 人以上。前近代の目録は基準がそろわず、小さな襲撃は抜けやすい。eranshahr の「戦争」は
**国家の戦役（占領と講和を伴う）**とし、襲撃は別の水準（§6.6）として扱う。

### 3.2 草原と定住

- **Turchin et al. (2013)**：アフロユーラシアの 100 km の格子（農耕の格子 2,647）、前 1500–後 1500。軍事技術（戦車・騎兵）が
  草原と農耕の境から拡散し、戦争の淘汰で「超社会的」な形質が広がる。帝国の密度の分散の 65 % を説明。草原の起点を外すと
  0.17、軍事技術の効果を外すと 0.16 に落ちる（§4 の規則）。
- **Turchin (2009)**：大きな帝国は草原の辺境の「鏡像の帝国」として対で生まれる（遊牧の帝国と定住の帝国が互いを強める）。
  Turchin, Adams & Hall (2006)：帝国は東西に長い。Currie, Turchin, Turner & Gavrilets (2020)：農耕の歴史の長さと**草原からの
  距離**が大規模社会の進化を予測する。
- **Barfield (1989)**：遊牧の帝国は中国の統一王朝と**同時に**栄え、略奪と貢納（「外辺境の戦略」）で定住国家から富を引き出す。
  遊牧の征服王朝は中国が分裂したときに満州など辺境から来る。→ 定住国家の統一と富は遊牧の攻撃の**対象**であり、定住国家の
  崩壊は征服の**機会**。
- **Bai & Kung (2011)**：雨が少ない（旱魃の多い）10 年ほど遊牧民の侵入が増え、雨の多い年は減る（前 220 年からの 2000 年余り）。
  大きさは**要確認**（全文を読めていない）。Chen (2015)：雨の少なさは遊牧民の**征服**の確率も上げる。
- **Pederson et al. (2014)**：モンゴル帝国の拡大（1211–1225）は異例に**湿潤な**15 年に重なる（草が増え、馬と兵が養えた）。
  → 旱魃が略奪を促す（必要）一方、湿潤が拡大の力を与える（能力）。符号は経路で逆になりうる。

### 3.3 気候・食料と紛争

- **Zhang et al. (2007)**：1400–1900 年の北半球で、寒冷期に戦争の頻度が上がり、人口が減った（Brecke の目録を使う）。
  **Zhang et al. (2006)**：中国の過去 1000 年で戦争の山と王朝の交代の多くが寒冷期（「7–8 割」の数値は**要確認**）。
  **Zhang et al. (2011)**：気候 → 農業 → 食料価格 → 戦争・飢饉・疫病 の因果の連鎖（欧州 1500–1800）。
- **Iyigun, Nunn & Qian (2017)**：欧州・北アフリカ・近東の 1400–1900 年、400 km の格子と 10 年で、寒冷化は紛争を増やし、
  前の 50 年にも寒冷化した所ほど効果が大きい（「強まる」）。2,700 以上の紛争（Brecke と Clodfelter）。大きさは**要確認**。
- **Hsiang, Burke & Miguel (2013)**：60 の研究のメタ分析。気温・降水の 1 標準偏差の変化で、**集団間の紛争 +14 %**、個人間の
  暴力 +4 %。Burke, Hsiang & Miguel (2015) が更新（集団間 約 +11 %、**要確認**）。反論：Buhaug (2010)（アフリカの内戦には
  気候の効果が頑健でない）。近現代の内戦が中心で、前近代の国家間の戦争にそのまま移せるかは**要確認**。
- eranshahr の対応：気候は既に生産 → 食料の比 `φ`（`demography.py` の飢饉の不足 `d = max(0, 1 − φ/φ_f)`）に効く。
  **気候を直接ではなく食料の不足で**始まりに効かせる（二重に数えない）。

### 3.4 継承・王朝の請求

- 継承の戦争（スペイン継承、オーストリア継承など）は前近代の国家間の戦争の大きな型。王の死は内戦の危険を上げ
  （Kokkonen & Sundell 2020）、長子相続の普及で減った（Kokkonen & Sundell 2014：961 人の君主、42 国、1000–1800）。
- サーサーン朝の例：628–632 年の内戦の間のローマとアラブの攻勢（Pourshariati 2008）、ローマの内乱を突いたシャープール 1 世。
  → 「**相手の危機は機会**」の項（§6.2 の `w_j`）。

### 3.5 襲撃と征服

前近代の「戦争」は、(a) 境の襲撃（略奪、貢納の強要、占領しない）、(b) 限られた目的の戦争（いくつかの地方、§13.2 の割譲）、
(c) 征服（相手の滅亡）に分かれる。いまのモデルは (b) と、崩壊（`x_collapse`）を通した (c) を表す。(a) は戦役の機構を
使わない別の過程として後で足す（§6.6）。

## 4. 計算モデル

| モデル | 単位・空間 | 始まりの規則 | 検証 |
|---|---|---|---|
| Bremer & Mihalka (1977) "Machiavelli in Machina"（要確認：所収 Deutsch et al. eds., *Problems of World Modeling*, Ballinger） | 抽象の六角格子の国家 | 力の優位のある隣国を攻める現実主義の規則、同盟 | 定性的（体系の統合、生き残る国の数） |
| Cusack & Stoll (1990) *Exploring Realpolitik* | 抽象の国家体系 | 現実主義の規則の組（力の比で開戦、同盟） | 定性的（体系の安定、国の生存） |
| Cederman (1997) *Emergent Actors*；Cederman (2002 PNAS)；Cederman (2003 APSR、GeoSim)；Weidmann & Cederman (2007、GeoContest) | 30×30（または 45×45）の格子、最初 900 の国 | 各期に資源を前線に配り（85 % は動かせる）、隣国に対し**局所の力の比が 2.2 を超えると**（ロジスティックの閾値、傾き 50）挑発なしに攻める。攻められれば応じ続ける（grim trigger）。勝ちは比 2.2・傾き 10 のより平らな閾値、引き分け 0.2。徴収は首都からの距離で `f(d) = 0.2 + 0.8/(1 + (d/3)^10)`（Boulding の力の減衰）。技術の衝撃（確率 0.001/国・期）が閾値を 5–15 % 下げる | 戦争の規模の**冪分布**：COW（1820–1997）の累積の傾き −0.41 を、閾値を 15 % 下げる「革命的な」世界で再現（5 % では −0.75） |
| Axelrod (1995/2006) 貢納モデル | 円環上の 10 の行為者 | 富と力に基づく貢納の要求、断れば戦い | 新しい政治的行為者（同盟の塊）の出現 |
| Gavrilets, Anderson & Turchin (2010) | 首長制の格子 | 力と利益に基づく攻撃（詳細は**要確認**） | 複雑さの周期（首長制の盛衰） |
| **Turchin et al. (2013)** | アフロユーラシアの 100 km の格子、1 年の刻み | 各年、政体の境の格子を乱順に、各々ランダムな方向に一度、確率 `P` で攻撃（→ 二国の攻撃の頻度は**共有する境の長さに比例**）。成功は攻め手と守り手の力の差（力 = 1 + β·超社会形質·大きさ、守りに標高）。海沿いの格子は `d_sea` 内の海沿いを攻撃できる。併合後の文化の置き換え（軍事技術で上がり標高で下がる）。政体の分解の確率は大きさとともに上がる | 100 年ごとの帝国の地図（約 10 万 km² 以上）の「帝国の密度」：7,941 点で R² 0.65（全期）。軍事技術・草原を外すと 0.16–0.17 |

共通の教訓：

1. 始まりの機会は**境の長さ**（格子モデルでは自然にそうなる）。
2. 力の比は始まりの「閾値」として効く（GeoSim）が、実証（Bremer）では弱い。確率的な閾値（ロジスティック）か、
   弱い指数の効果で表す。
3. 検証は**戦争の一覧ではなく分布**（戦争の規模、帝国の密度）でされている。eranshahr も分布（§7）で検証する。
4. どのモデルも始まりを**確率**で表し、決定的な規則にしない。

## 5. 使える数値

| 量 | 値 | 出典 | 注 |
|---|---|---|---|
| 二国の戦争の始まり（接する、1 年あたり） | 0.0045（陸 0.00455、海 0.00431） | Bremer 1992 表 1 | COW 1816–1965、戦死 1000 人以上。前近代の大国の組はこれより高い（下） |
| 同（接しない） | 0.00013 | 同 | 比 35 倍（二変量） |
| 接していることの多変量の効果 | 係数 1.68–1.78（約 5.4–5.9 倍） | 同 表 3・4 | 他を制御した後 |
| 始まりのうち接する二国の割合 | 61/85 = 72 % | 同 表 1 | 接する組は二国・年の 6.7 % |
| 大きな力の差（10 倍超）がない | 係数 0.61（約 1.8 倍）；二変量では 1.3 倍 | 同 | 力の差の効果は弱い（7 つのうち最弱、二変量） |
| 大国を含む | 二変量：大国どうし 0.00221、大国と小国 0.00114、小国どうし 0.00023；多変量の係数 0.55–0.66 | 同 | 前近代では「届く力」と境の長さが代わる |
| 同盟 | −1.46（両方軍事化なら打ち消し） | 同 表 4 | eranshahr に同盟はない（属国のみ） |
| 気候の衝撃 | 1 標準偏差で集団間の紛争 +14 % | Hsiang et al. 2013 | 近現代中心。前近代への適用は要確認 |
| 主な欧州の大国が戦争中の時の割合 | 1550–1600 71 %、1600–50 66 %、1650–1700 54 %（以後 43・29・36 %） | Hoffman 2012 表 1（Wright、Levy から） | 「戦争の年の割合」の目標 |
| 長く続く競合の数 | 1816 年以後 1166 の競合のうち 63 | Diehl & Goertz 2000 | 戦争の約半分（要確認） |
| 争点を残した停戦の再発 | 1946–98 の停戦の約半分が破れた | Fortna 2004（§13.15） | いまの再開の `h_r` の根拠 |
| ローマ–ペルシアの戦争（史実） | 230–628 年に約 15 の戦争（230–232、241–244、252–260、282–283、296–298、337–363、371–377 頃、421–422、440、502–506、526–532、540–562、572–591、602–628、要確認の数え方）＝約 3.8/世紀、戦争の年の割合 約 35–40 % | Dodgeon & Lieu 1991；Greatrex & Lieu 2002（`docs/references.md`） | いまのフック：300–630 に 6 つ、107 年（32 %） |
| 紀元 1 年の Cliopatria | 政体 44、接する組（約 50 km 以内）70、次数の中央値 2.5、孤立 4。500 年：56、89、3、9 | **実測**（`cliopatria-v0.2.2`、`Type = POLITY`、名で合併、0.5° の緩衝で接触） | Cliopatria は小さな政体を省く（下限） |
| GeoSim の閾値 | 力の比 2.2（傾き 50）で攻撃 | Cederman 2003 付録 表 A1 | 計算モデルの置き方（実証ではない） |

前の戦争からの年数（Beck, Katz & Tucker 1998 の「平和の年」）：争いの危険率は前の争いからの年数とともに強く下がる
（負の期間依存）。係数は標本と定義で大きく変わるので、ここでは使わず、`R_ij` の減衰と再開の `τ` で表す（要確認）。

## 6. eranshahr への提案

### 6.1 何を足すか（推奨）

`BorderModelParams.onset = True`（既定は全球のシナリオで True、サーサーン朝の既存のモードは False のまま、§6.5）。毎年、
境界の系の始め（講和・再開の判定の後）に、**隣り合い、互いに戦争をしていない国の組** `(i, j)` ごとに危険率 `h_ij` を計算し、
鍵つきの引き `streams.stream("system", "borders", "onset", i, j, f"{t:g}")`（`i < j` の順の ID）で `1 − e^{−h_ij dt}` の確率で
戦争を始める。始まった戦争はモデルの戦争（出所 `MODEL`、事象 `war`、原因に各項の値と引き）で、§13.1–13.15 の仕組み
（疲弊、交渉、軍、講和、休戦）がそのまま効く。

### 6.2 危険率（二国の組、年あたり）

    h_ij = h_0 · (L_ij / L_0)^{α_L}                       機会：境の長さ
               · exp(−β_P |2π_ij − 1|)                    釣り合い（優越は平和にする）
               · exp(β_Δ |Δ_ij|)                          力の移り変わり（約束の問題）
               · exp(β_R R_ij + β_C C_ij)                 競合の歴史、失った地の要求
               · exp(β_O (w_i + w_j))                     相手の弱み（危機・疲弊・他の戦争）
               · exp(β_F max(F_i, F_j) + β_N N_ij)        食料の圧迫、草原と定住の境
               · max(fit_i, fit_j)                        始める側の出せる力

| 項 | 定義（モデルの量） | 既定 | 根拠 |
|---|---|---|---|
| `L_ij` | 二国の支配する単位の共有辺の長さ（m、帰属の層から；海を挟む接触は `d_sea` 以内の海沿いの単位の組、既定は切る） | `L_0` 1,000 km、`α_L` 1 | Turchin et al. 2013（攻撃は境の格子ごと＝長さに比例）；Bremer 1992（接していること）。`α_L` < 1 も候補（要確認） |
| `π_ij` | `i` の出せる力の割合 `F_i/(F_i + F_j)`。`F` は §13.15 と同じ「出せる力」（属国と外の力を含み、疲れと危機を掛ける） | `β_P` 0.6 | Bremer 1992（大差でない：係数 0.61）。「力の比 10 倍」で約 0.55 倍に下がる；Hegre 2008 |
| `Δ_ij` | `logit π_ij(t) − logit π̄_ij(t)`。`π̄` は時定数 `τ_Δ` の指数移動平均（境が「落ち着いた」力の釣り合いの記憶） | `β_Δ` 1、`τ_Δ` 20 年 | Powell 2006；Kim & Morrow 1992；§13.15 の再開と同じ `β_Δ` |
| `R_ij` | 二国の過去の戦争（モデルの戦争と、史実の分岐前の戦争）の数を `e^{−(t − t_end)/τ_R}` で減衰させた和、上限 `R_max` | `β_R` 0.7、`τ_R` 50 年、`R_max` 3 | Goertz & Diehl 1993；Diehl & Goertz 2000（戦争は少数の組に集中）。`R` = 3 で約 8 倍（要確認の置き方） |
| `C_ij` | 一方が講和で相手に失い、今も相手が持つ単位の価値（§13.2 の `v_u`）の、失った側の前線の価値に対する割合。`τ_C` で減衰 | `β_C` 1、`τ_C` 100 年 | Vasquez 1993；Hensel 2001；Senese & Vasquez 2008（領土の争点が戦争に至りやすい）。大きさは要確認 |
| `w_j` | 相手の弱み `= 1 − fit_j`。`fit = (1 − X)(1 − φ_c · crisis)`（§13.15 の `fit_rev` と同じ）、さらに `j` が他の戦争中なら `1 − 1/(k+1)` を足して 1 で頭打ち | `β_O` ln 2 | Most & Starr 1989；Siverson & Starr 1991；Dube & Harish 2020；Kokkonen & Sundell 2020。継承の危機の相手には約 2 倍（要確認） |
| `F_i` | 食料の不足：政体の支配するノードの人口で重みづけた `d = max(0, 1 − φ/φ_f)` の過去 3 年の平均を、全球の標準偏差 `σ_F` で割ったもの | `β_F` = ln(1.14) ≈ 0.13（1 標準偏差で +14 %） | Hsiang et al. 2013；Zhang et al. 2007、2011；Iyigun et al. 2017。気候は生産を通してだけ効かせる（二重に数えない） |
| `N_ij` | 草原と定住の境：`|p_i − p_j|`、`p` は政体の人口のうち「牧畜のノード」（乾燥：年降水量 `bio12` < 350 mm かつ灌漑なし、要確認の閾値）の割合 | `β_N` ln 2 | Turchin et al. 2013；Turchin 2009；Barfield 1989；Bai & Kung 2011。旱魃の追加の効果は牧畜の側の `F` が担う |
| `fit_i` | 始める側の出せる割合（疲れ・危機で下がる） | 式のまま | Chiozza & Goemans 2003（危うい指導者は始めにくい）；§13.15 と同じ扱い |

**始める側**（因果ログと、野戦軍の主導のため）：`max(fit)` を取った側ではなく、方向つきの危険率 `h_{i→j}`（上の式で
`Δ` は `i` に有利に動いたときだけ、`C` は `i` が失った側のとき、`w` は相手のものだけ、`fit_i`）の比で引く。和
`h_{i→j} + h_{j→i}` を `h_ij` とする形（方向つきの和）も同等の選択肢（§8 の選択肢 3）。

**基準の値**：`h_0` は「釣り合った二国（`π` = 0.5）、境 1,000 km、歴史・要求・弱み・飢え・草原なし」の年の始まりの確率。
目安 **0.01/年**（要確認）。根拠：Bremer の接する組 0.0045（近代の小さな国の組、短い境）と、ローマ–ペルシアの約 0.038/年
（長い競合と争点を含む）の間。例：ローマ–ペルシア（境 約 1,000 km、釣り合い、二つの戦争の後 `R` ≈ 1.5）なら
`0.01 · e^{0.7·1.5} ≈ 0.029/年`、ここに再開の危険率（講和の後 0.03/年から減衰）が足される。

**合わせ方**：`h_0` は一つの全球のパラメータで、全球の目標（§7.1 の 1、前近代の大きな政体の世紀あたりの戦争の数）で合わせる。
他の係数は表の文献の目安に固定（不確実なパラメータとして `LogNormal` で引けるようにする）。サーサーン朝の地域では合わせない。

### 6.3 休戦と再開との合成（問い 6）

いまの再開（§13.15）：`h_renew = h_r exp(β_Δ |Δ| + β_U U − τ_s/τ) · fit_rev`、`h_r` 0.03、`τ` 10 年。

| 案 | 内容 | 長所 | 短所 |
|---|---|---|---|
| **A（推奨）競合するリスク** | `h = h_onset + h_renew`。休戦の記録のある組では onset の `Δ` 項を切る（`Δ` は講和からの変化として再開が数える）。`R_ij` と `C_ij` は残す（長い記憶。再開の `τ` 10 年より長い） | §13.15 の実装と検証がそのまま残る。足すだけ | 講和の直後は `R` と再開が少し重なる（要確認の大きさ：`R` の 1 つ目の戦争で ×2、再開の初年 0.03×e^{U} ） |
| B 一つにまとめる | 再開を onset の特別な場合として書き直す：休戦の記録が `U` と `τ_s` の項を足す | 一つの式、一つの因果ログ | §13.15 の検証を取り直す。再開の名前・鍵の互換が切れる |
| C 休戦の間は onset を切る | 休戦の記録のある組は再開だけ | 単純 | 休戦の記録は組ごとに永く残るので、講和から何十年後の新しい戦争（要求や危機から来るもの）が起きにくくなる |

A を推奨する。B は全球の検証の後の整理として残す。どちらでも、**内戦の講和は休戦を残さない**（§13.15）ままで、
離反して独立した国と親の組は onset の通常の組になる（`C_ij` が失った地として効くので、親の取り戻しの戦争が自然に起きる。
P6e の再統合の問題の一部をここで扱える）。

始まった戦争の形（§13.15 の再開は「元の戦争の強さと幅」を写す）：onset の戦争は強さ 1、幅は既定（`War` の既定値）、上限の
長さ `renewal_max_years` と同じ 30 年（要確認）。

### 6.4 必要な量と計算の費用

- 共有辺の長さ：帰属の層（単位の隣接）から組ごとに。帰属が変わった年だけ差分を更新（§6.3 のキャッシュ）。組の数は隣接の数
  （紀元 1 年の Cliopatria の粒度で 70、モデルの政体が増えても線形）。二乗にならない。
- `π̄`、`R`、`C` は組ごとの状態（`onset_memory`：最後に接していた年を持ち、長く接していない組は落とす）。
- 食料の不足 `d` は `demography` が既に計算する（状態として出す必要がある：要実装）。`p`（牧畜の割合）は開始時に一度。
- 表 `war_onset`（`t`・`a`・`b`：`hazard` と各項、`initiator`、`drawn`）。

### 6.5 既存のモードとの関係

- サーサーン朝の既存のモード（`Historical`、`Modelled*`）は `onset = False`：P4–P6d の結果はビット同一。
- 新しいモード `ModelledOnset`（分岐 300）：フックの戦争を外し、onset と再開だけで戦争を起こす。研究域の外の政体（ローマ、
  ラーシドゥーン）は外部の力を持つ「入口」の政体として組に入る（境の長さは入口の単位の辺）。アラブの征服は外の過程（ラシドゥーン
  の興隆）なので onset からは出ない（検証の対象外と明記する）。
- 全球のシナリオでは onset が既定。

### 6.6 後で足すもの（範囲の外）

- **襲撃**：草原の政体が定住の隣国の前線の単位から余剰を年ごとに奪う（占領しない）過程。旱魃（牧畜の側の `F`）で上がり、
  相手の統一と富で上がる（Barfield）。戦役の機構は使わず、疲弊と結束の圧力に入れる。
- **同盟**：Bremer の同盟の効果（−1.46）。今は属国だけ。
- **海を越える機会**：`d_sea`（Turchin et al. 2013 の海沿いの攻撃）。紀元 1 年では地中海はローマの内海なので影響は小さい。
- **体制・発展**（近代の民主的平和など）：前近代では使わない。

## 7. 検証の目標

すべて**合わせ込まず**、アンサンブル（8 メンバー以上）の分布で比べる。`h_0` だけは 7.1 の 1 で合わせ、他は検証。

### 7.1 全球（紀元 1 年の切片、実行 1–200 年）

1. **政体・世紀あたりの戦争の始まり**（関わった戦争の数）：大きな政体（Cliopatria の面積の上位 12：漢、ローマ、匈奴、パルティア、
   サータヴァーハナ、インド・スキタイ、月氏、インド・パルティア、クシュ、ヒムヤル、アルメニア、烏孫）で **3–8/世紀**
   （要確認：ローマの 1–100 年の外戦争（パルティア、ゲルマニア、ダキア、ブリタンニア）や漢と匈奴からの目安。Brecke の目録で
   確かめる）。モデルの紀元 1 年の組 70 に `h` ≈ 0.01/年 なら、世紀あたり約 70 の始まり、政体あたり約 3（2 × 70 / 44）。
2. **隣国どうしの戦争の割合**：≥ 85 %（要確認。Bremer の近代で 72 %（海の接触を含む）。前近代は遠征の力が小さいので高い）。
   onset は定義により隣国だけなので、これは「属国・同盟を通した遠い戦争」がどれほどあるかの確認。
3. **戦争の年の割合**：大きな政体で 0.3–0.7（Hoffman 2012 の近世の欧州の大国 0.5–0.7；ローマ–ペルシアの組で 0.35–0.4）。
4. **戦争の長さの分布**：中央値 数年、長い裾（10–25 年の戦争がある）。ローマ–ペルシアの史実の長さ（1、1、4、6、5–7、
   20 前後が 4 つ、要確認の数え方）と比べる。GeoSim と同じく**規模の分布**（占領した人口）の裾の形も見る（冪か指数か）。
5. **草原の境の割合**：牧畜の政体が関わる戦争の割合と、戦争の空間の密度が草原からの距離とともに下がるか（Turchin et al. 2013
   の帝国の密度と同じ向き、定性的）。
6. **食料・気候との相関**：政体・10 年で、飢饉の不足と始まりの相関が正で、大きさが Hsiang et al. の 1 標準偏差 +14 % と
   同じ桁か（因果は入れたので、これは仕組みの確認であって独立の検証ではない）。

### 7.2 サーサーン朝の地域（`ModelledOnset`、分岐 300、300–630）

| 指標 | 史実 | いまのフック | 判定 |
|---|---|---|---|
| ローマ–ペルシアの戦争の数 | 約 9（337–363、371–377 頃、421–422、440、502–506、526–532、540–562、572–591、602–628） | 6 | 5–15 の範囲 |
| 戦争の年 | 約 110–130（要確認の数え方） | 107 | 60–160 |
| 戦争の間の平和の長さ | 中央値 約 15 年（363–371、422–440、440–502、532–540、562–572、591–602） | – | 分布の形（長い平和 60 年が 1 つ） |
| 東の辺境（キダーラ、エフタル、突厥）との戦争 | 5–6 世紀に数回（484 年のペーローズの敗死、557–560、588–589） | なし（研究域 62°E まで） | 研究域の東端の政体があるときだけ定性的に |
| 危機と重なる始まり | シャープール 2 世の幼少期、628–632 の内戦中の攻勢など | – | 相手の危機の年の始まりが偶然より多いか（`β_O` の確認） |

## 8. 所有者の選択（推奨つき）

1. **始まりの形**：(a) 減らした形の危険率（§6.2、推奨：係数が文献に結べ、検証しやすい）か、(b) 交渉の形（毎年、隣の組ごとに
   §13.8 と同じ偏り・誤差で両者が力の見積もりを引き、`E_i − c_i` が現状の取り分 `q_i`（`π̄` か最後の講和の条件）を超えたら
   戦争、Fearon 1995 そのもの）か。(b) は講和の情報の形と一つの理屈になるが、頻度が `belief_noise` と費用に敏感で、
   `h_0` に当たるつまみがない。**推奨 (a)**、(b) は `onset_form = "bargaining"` として後で比べる。
2. **再開との合成**：A（競合するリスク、推奨）／B（一つにまとめる）／C（休戦の間は onset を切る）。§6.3。
3. **始める側の決め方**：方向つきの危険率の比で引く（推奨）／強い側／力が上がった側（Organski）／下がった側（Powell の予防戦争）。
   因果ログと野戦軍の主導にだけ効く。
4. **境の長さの指数 `α_L`**：1（Turchin の機構、推奨）か 0.5（長い境は監視されて争いが比例しない、要確認）。
5. **`h_0` を合わせる目標**：Brecke の目録の 1400–1600 年のユーラシア（国家間の戦争に絞る）の政体・世紀あたりの始まり（推奨、
   一つの全球の数）か、紀元 1 年の目安（3–8/世紀）か。前者は時代がずれるが資料がある。後者は直接だが目安が粗い。
6. **草原の項**：`β_N`（境の項、推奨）だけで始め、襲撃の過程（§6.6）は全球の最初の検証の後。牧畜のノードの閾値（年降水量
   350 mm、要確認）は CHELSA の `bio12` で開始時に一度決める。
7. **食料の項の向き**：始める側の不足（必要、Malthus；推奨）か、相手の不足（機会）か、両方か。いまは `max(F_i, F_j)`。

## 9. 文献

DOI は Crossref で照合済み（2026-12-14）。DOI の無いものは URL か、**要確認**。

### 理論・国家間の戦争の実証

- Acharya, A., & Lee, A. (2019). Path dependence in European development: medieval politics, conflict, and state building.
  *Comparative Political Studies*, 52(13), 2171–2206. https://doi.org/10.1177/0010414019830716 （大きさは要確認）
- Beck, N., Katz, J. N., & Tucker, R. (1998). Taking time seriously: time-series–cross-section analysis with a binary dependent
  variable. *American Journal of Political Science*, 42(4), 1260–1288. https://doi.org/10.2307/2991857
- Bennett, D. S., & Stam, A. C. (2000). Research design and estimator choices in the analysis of interstate dyads. *Journal of
  Conflict Resolution*, 44(5), 653–685. https://doi.org/10.1177/0022002700044005005
- Bremer, S. A. (1992). Dangerous dyads: conditions affecting the likelihood of interstate war, 1816–1965. *Journal of Conflict
  Resolution*, 36(2), 309–341. https://doi.org/10.1177/0022002792036002005 （表 1・3・4 の数値は原文の走査の頁から読んだ）
- Chiozza, G., & Goemans, H. E. (2003). Peace through insecurity: tenure and international conflict. *Journal of Conflict
  Resolution*, 47(4), 443–467. https://doi.org/10.1177/0022002703252975
- Chiozza, G., & Goemans, H. E. (2004). International conflict and the tenure of leaders: is war still ex post inefficient?
  *American Journal of Political Science*, 48(3), 604–619. https://doi.org/10.1111/j.0092-5853.2004.00090.x
- Chiozza, G., & Goemans, H. E. (2011). *Leaders and International Conflict*. Cambridge University Press.
  https://doi.org/10.1017/CBO9780511996429
- Colaresi, M. P., Rasler, K., & Thompson, W. R. (2008). *Strategic Rivalries in World Politics*. Cambridge University Press.
  https://doi.org/10.1017/CBO9780511491283 （本の奥付は 2007 年）
- Diehl, P. F., & Goertz, G. (2000). *War and Peace in International Rivalry*. University of Michigan Press.
  https://doi.org/10.3998/mpub.16693
- Dube, O., & Harish, S. P. (2020). Queens. *Journal of Political Economy*, 128(7), 2579–2652. https://doi.org/10.1086/707011
  （+27 % は NBER 作業論文 w23337 の値、公刊版は要確認）
- Fearon, J. D. (1995). Rationalist explanations for war. *International Organization*, 49(3), 379–414.
  https://doi.org/10.1017/S0020818300033324
- Fortna, V. P. (2003). Scraps of paper? Agreements and the durability of peace. *International Organization*, 57(2), 337–372.
  https://doi.org/10.1017/S0020818303572046
- Gartzke, E. (1999). War is in the error term. *International Organization*, 53(3), 567–587.
  https://doi.org/10.1162/002081899550995
- Gibler, D. M. (2012). *The Territorial Peace*. Cambridge University Press. https://doi.org/10.1017/CBO9781139060233
- Goertz, G., & Diehl, P. F. (1993). Enduring rivalries: theoretical constructs and empirical patterns. *International Studies
  Quarterly*, 37(2), 147–171. https://doi.org/10.2307/2600766
- Goertz, G., & Diehl, P. F. (1995). The initiation and termination of enduring rivalries: the impact of political shocks.
  *American Journal of Political Science*, 39(1), 30–52. https://doi.org/10.2307/2111756
- Hegre, H. (2008). Gravitating toward war: preponderance may pacify, but power kills. *Journal of Conflict Resolution*, 52(4),
  566–589. https://doi.org/10.1177/0022002708316738
- Hensel, P. R. (1994). One thing leads to another: recurrent militarized disputes in Latin America, 1816–1986. *Journal of Peace
  Research*, 31(3), 281–297. https://doi.org/10.1177/0022343394031003004
- Hensel, P. R. (2001). Contentious issues and world politics: the management of territorial claims in the Americas, 1816–1992.
  *International Studies Quarterly*, 45(1), 81–109. https://doi.org/10.1111/0020-8833.00183
- Hensel, P. R., Mitchell, S. M., Sowers, T. E., & Thyne, C. L. (2008). Bones of contention: comparing territorial, maritime, and
  river issues. *Journal of Conflict Resolution*, 52(1), 117–143. https://doi.org/10.1177/0022002707310425
- Kim, W., & Morrow, J. D. (1992). When do power shifts lead to war? *American Journal of Political Science*, 36(4), 896–922.
  https://doi.org/10.2307/2111353
- Klein, J. P., Goertz, G., & Diehl, P. F. (2006). The new rivalry dataset: procedures and patterns. *Journal of Peace Research*,
  43(3), 331–348. https://doi.org/10.1177/0022343306063935
- Kokkonen, A., & Sundell, A. (2014). Delivering stability—primogeniture and autocratic survival in European monarchies
  1000–1800. *American Political Science Review*, 108(2), 438–453. https://doi.org/10.1017/S000305541400015X
- Kokkonen, A., & Sundell, A. (2020). Leader succession and civil war. *Comparative Political Studies*, 53(3–4), 434–468.
  https://doi.org/10.1177/0010414019852712 （Crossref の年は 2019＝先行公開。大きさは要確認）
- Kokkonen, A., Møller, J., & Sundell, A. (2022). *The Politics of Succession: Forging Stable Monarchies in Europe, AD 1000–1800*.
  Oxford University Press. https://doi.org/10.1093/oso/9780192897510.001.0001 （5 章 "Civil War and International War"
  https://doi.org/10.1093/oso/9780192897510.003.0005 、数値は要確認）
- Lemke, D. (2002). *Regions of War and Peace*. Cambridge University Press. https://doi.org/10.1017/CBO9780511491511
- Lemke, D., & Werner, S. (1996). Power parity, commitment to change, and war. *International Studies Quarterly*, 40(2), 235–260.
  https://doi.org/10.2307/2600958
- Levy, J. S. (1983). *War in the Modern Great Power System, 1495–1975*. University Press of Kentucky.
  https://doi.org/10.2307/j.ctt130jjmm （DOI は 2014 年の再刊。「伝染」の主張は要確認）
- Levy, J. S., & Morgan, T. C. (1984). The frequency and seriousness of war. *Journal of Conflict Resolution*, 28(4), 731–749.
  https://doi.org/10.1177/0022002784028004007
- Most, B. A., & Starr, H. (1989). *Inquiry, Logic and International Politics*. University of South Carolina Press.
  https://doi.org/10.2307/j.ctv6wgjzn （DOI は 2015 年の電子版）
- Organski, A. F. K., & Kugler, J. (1980). *The War Ledger*. University of Chicago Press.
  https://doi.org/10.7208/chicago/9780226351841.001.0001
- Powell, R. (2006). War as a commitment problem. *International Organization*, 60(1), 169–203.
  https://doi.org/10.1017/S0020818306060061
- Senese, P. D. (2005). Territory, contiguity, and international conflict: assessing a new joint explanation. *American Journal
  of Political Science*, 49(4), 769–779. https://doi.org/10.1111/j.1540-5907.2005.00154.x
- Senese, P. D., & Vasquez, J. A. (2003). A unified explanation of territorial conflict: testing the impact of sampling bias,
  1919–1992. *International Studies Quarterly*, 47(2), 275–298. https://doi.org/10.1111/1468-2478.4702006
- Senese, P. D., & Vasquez, J. A. (2008). *The Steps to War: An Empirical Study*. Princeton University Press.
  https://doi.org/10.1515/9781400837830
- Siverson, R. M., & Starr, H. (1991). *The Diffusion of War: A Study of Opportunity and Willingness*. University of Michigan Press.
  https://doi.org/10.3998/mpub.12963
- Starr, H., & Most, B. A. (1976). The substance and study of borders in international relations research. *International Studies
  Quarterly*, 20(4), 581–620. https://doi.org/10.2307/2600341
- Thompson, W. R. (2001). Identifying rivals and rivalries in world politics. *International Studies Quarterly*, 45(4), 557–586.
  https://doi.org/10.1111/0020-8833.00214
- Thompson, W. R., & Dreyer, D. R. (2011). *Handbook of International Rivalries, 1494–2010*. CQ Press.
  https://doi.org/10.4135/9781452225265
- Vasquez, J. A. (1993). *The War Puzzle*. Cambridge University Press. https://doi.org/10.1017/CBO9780511583483
- Vasquez, J. A. (2009). *The War Puzzle Revisited*. Cambridge University Press. https://doi.org/10.1017/CBO9780511627224
- Vasquez, J., & Henehan, M. T. (2001). Territorial disputes and the probability of war, 1816–1992. *Journal of Peace Research*,
  38(2), 123–138. https://doi.org/10.1177/0022343301038002001
- Werner, S. (1999). The precarious nature of peace: resolving the issues, enforcing the settlement, and renegotiating the terms.
  *American Journal of Political Science*, 43(3), 912–934. https://doi.org/10.2307/2991840
- 既出（`docs/references.md`）：Bennett & Stam 1996；Fearon 1994；Filson & Werner 2002；Fortna 2004；Goemans 2000；
  Slantchev 2003；Turchin & Nefedov 2009；Goldstone 1991（DOI は再刊 https://doi.org/10.4324/9781315408620 ）。

### 前近代・気候・草原

- Bai, Y., & Kung, J. K.-s. (2011). Climate shocks and Sino-nomadic conflict. *Review of Economics and Statistics*, 93(3), 970–981.
  https://doi.org/10.1162/REST_a_00106 （効果の大きさは要確認）
- Barfield, T. J. (1989). *The Perilous Frontier: Nomadic Empires and China*. Basil Blackwell. **要確認**（DOI なし。書評
  https://doi.org/10.2307/2165160 で存在を確認）
- Brecke, P. (1999). Violent conflicts 1400 A.D. to the present in different regions of the world. 1999 Meeting of the Peace
  Science Society (International). **要確認**（論文・データの配布元の安定な URL を確定できていない）
- Buhaug, H. (2010). Climate not to blame for African civil wars. *PNAS*, 107(38), 16477–16482.
  https://doi.org/10.1073/pnas.1005739107
- Burke, M., Hsiang, S. M., & Miguel, E. (2015). Climate and conflict. *Annual Review of Economics*, 7, 577–617.
  https://doi.org/10.1146/annurev-economics-080614-115430 （更新した大きさは要確認）
- Chen, Q. (2015). Climate shocks, dynastic cycles and nomadic conquests: evidence from historical China. *Oxford Economic Papers*,
  67(2), 185–204. https://doi.org/10.1093/oep/gpu032 （Crossref の年は 2014＝先行公開）
- Cioffi-Revilla, C. (1996). Origins and evolution of war and politics. *International Studies Quarterly*, 40(1), 1–22.
  https://doi.org/10.2307/2600929
- Cioffi-Revilla, C., & Lai, D. (1995). War and politics in ancient China, 2700 B.C. to 722 B.C.: measurement and comparative
  analysis. *Journal of Conflict Resolution*, 39(3), 467–494. https://doi.org/10.1177/0022002795039003004
- Cioffi-Revilla, C., & Lai, D. (2001). Chinese warfare and politics in the ancient East Asian international system, ca. 2700 B.C.
  to 722 B.C. *International Interactions*, 26(4), 347–378. https://doi.org/10.1080/03050620108434971
- Clodfelter, M. (2017). *Warfare and Armed Conflicts*（`docs/references.md` に既出）。
- Currie, T. E., Turchin, P., Turner, E., & Gavrilets, S. (2020). Duration of agriculture and distance from the steppe predict the
  evolution of large-scale human societies in Afro-Eurasia. *Humanities and Social Sciences Communications*, 7, 34.
  https://doi.org/10.1057/s41599-020-0516-2 （巻・番号は要確認）
- Gennaioli, N., & Voth, H.-J. (2015). State capacity and military conflict. *Review of Economic Studies*, 82(4), 1409–1448.
  https://doi.org/10.1093/restud/rdv019
- Hoffman, P. T. (2012). Why was it Europeans who conquered the world? *Journal of Economic History*, 72(3), 601–633.
  https://doi.org/10.1017/S0022050712000319
- Hoffman, P. T. (2015). *Why Did Europe Conquer the World?* Princeton University Press. https://doi.org/10.1515/9781400865840
- Hsiang, S. M., Burke, M., & Miguel, E. (2013). Quantifying the influence of climate on human conflict. *Science*, 341(6151),
  1235367. https://doi.org/10.1126/science.1235367
- Hsiang, S. M., Meng, K. C., & Cane, M. A. (2011). Civil conflicts are associated with the global climate. *Nature*, 476, 438–441.
  https://doi.org/10.1038/nature10311
- Iyigun, M., Nunn, N., & Qian, N. (2017). Winter is coming: the long-run effects of climate change on conflict, 1400–1900.
  NBER Working Paper 23033. https://doi.org/10.3386/w23033 （大きさは要確認）
- Kelly, R. C. (2000). *Warless Societies and the Origin of War*. University of Michigan Press. https://doi.org/10.3998/mpub.11589
- Pederson, N., Hessl, A. E., Baatarbileg, N., Anchukaitis, K. J., & Di Cosmo, N. (2014). Pluvials, droughts, the Mongol Empire,
  and modern Mongolia. *PNAS*, 111(12), 4375–4379. https://doi.org/10.1073/pnas.1318677111
- Tilly, C. (1990). *Coercion, Capital, and European States, AD 990–1990*. Basil Blackwell. **要確認**（DOI なし）
- Turchin, P. (2009). A theory for formation of large empires. *Journal of Global History*, 4(2), 191–217.
  https://doi.org/10.1017/S174002280900312X
- Turchin, P., Adams, J. M., & Hall, T. D. (2006). East-West orientation of historical empires and modern states. *Journal of
  World-Systems Research*, 12(2), 219–229. https://doi.org/10.5195/jwsr.2006.369
- Turchin, P. (2017). Seshat: Global History Databank publishes first set of historical data. *Cliodynamics*, 8.
  https://doi.org/10.21237/C7clio8135421 ；データ https://seshat-db.com （URL は要確認）
- Turchin, P., Currie, T. E., Whitehouse, H., et al. (2018). Quantitative historical analysis uncovers a single dimension of
  complexity that structures global variation in human social organization. *PNAS*, 115(2), E144–E151.
  https://doi.org/10.1073/pnas.1708800115 （Crossref の年は 2017＝先行公開）
- Turchin, P., Hoyer, D., Korotayev, A., Kradin, N., et al. (2021). Rise of the war machines: charting the evolution of military
  technologies from the Neolithic to the Industrial Revolution. *PLOS ONE*, 16(10), e0258161.
  https://doi.org/10.1371/journal.pone.0258161
- Zhang, D. D., Brecke, P., Lee, H. F., He, Y.-Q., & Zhang, J. (2007). Global climate change, war, and population decline in recent
  human history. *PNAS*, 104(49), 19214–19219. https://doi.org/10.1073/pnas.0703073104
- Zhang, D. D., Jim, C. Y., Lin, G. C.-S., He, Y.-Q., Wang, J. J., & Lee, H. F. (2006). Climatic change, wars and dynastic cycles in
  China over the last millennium. *Climatic Change*, 76, 459–477. https://doi.org/10.1007/s10584-005-9024-z
- Zhang, D. D., Lee, H. F., Wang, C., Li, B., Pei, Q., Zhang, J., & An, Y. (2011). The causality analysis of climate change and
  large-scale human crisis. *PNAS*, 108(42), 17296–17301. https://doi.org/10.1073/pnas.1104268108
- 既出（`docs/references.md`）：Bennett et al. 2025（Cliopatria）；Pourshariati 2008；Dodgeon & Lieu 1991；Greatrex & Lieu 2002。

### 計算モデル

- Axelrod, R. (1995). A model of the emergence of new political actors. In N. Gilbert & R. Conte (eds.), *Artificial Societies*
  (pp. 19–39). UCL Press. 再刊の章 https://doi.org/10.4324/9780203993699-9 （頁は再刊で 27–44）
- Bremer, S. A., & Mihalka, M. (1977). Machiavelli in machina: or politics among hexagons. In K. W. Deutsch et al. (eds.),
  *Problems of World Modeling*. Ballinger. **要確認**（DOI・URL なし、頁未確定）
- Cederman, L.-E. (1997). *Emergent Actors in World Politics: How States and Nations Develop and Dissolve*. Princeton University
  Press. https://doi.org/10.1515/9780691218038
- Cederman, L.-E. (2002). Endogenizing geopolitical boundaries with agent-based modeling. *PNAS*, 99(suppl. 3), 7296–7303.
  https://doi.org/10.1073/pnas.082081099
- Cederman, L.-E. (2003). Modeling the size of wars: from billiard balls to sandpiles. *American Political Science Review*, 97(1),
  135–150. https://doi.org/10.1017/S0003055403000571 （パラメータは作業論文版の付録 表 A1 から読んだ：
  https://pdodds.w3.uvm.edu/files/papers/others/2002/cederman2002u.pdf 。公刊版との違いは要確認）
- Cederman, L.-E., & Gleditsch, K. S. (2004). Conquest and regime change: an evolutionary model of the spread of democracy and
  peace. *International Studies Quarterly*, 48(3), 603–629. https://doi.org/10.1111/j.0020-8833.2004.00317.x
- Cusack, T. R., & Stoll, R. J. (1990). *Exploring Realpolitik: Probing International Relations Theory with Computer Simulation*.
  Lynne Rienner. https://doi.org/10.1515/9781685855871
- Gavrilets, S., Anderson, D. G., & Turchin, P. (2010). Cycling in the complexity of early societies. *Cliodynamics*, 1(1).
  https://doi.org/10.21237/C7clio11193 （攻撃の規則の詳細は要確認）
- Turchin, P. (2003). *Historical Dynamics: Why States Rise and Fall*. Princeton University Press.
  https://doi.org/10.23943/princeton/9780691180779.001.0001 （DOI は 2018 年の版）
- Turchin, P., Currie, T. E., Turner, E. A. L., & Gavrilets, S. (2013). War, space, and the evolution of Old World complex
  societies. *PNAS*, 110(41), 16384–16389. https://doi.org/10.1073/pnas.1308825110
- Weidmann, N. B., & Cederman, L.-E. (2008). GeoContest: modeling strategic competition in geopolitical systems. *Social Science
  Computer Review*, 26(4), 510–518. https://doi.org/10.1177/0894439307313516 （Crossref の年は 2007＝先行公開）

### 要確認の一覧

| 項目 | 何が問題か |
|---|---|
| 長く続く競合・戦略的な競合が戦争に占める割合（約半分、8 割近く） | 二次資料の数値。Diehl & Goertz 2000、Colaresi et al. 2008 の表で確かめていない |
| Bai & Kung 2011、Iyigun et al. 2017、Kokkonen & Sundell 2020、Acharya & Lee 2019 の効果の大きさ | 全文を読めず、向きだけ確かめた |
| Dube & Harish 2020 の +27 % | 作業論文の値 |
| Zhang et al. 2006 の「戦争の山の 7–8 割が寒冷期」 | 記憶による。本文で確かめていない |
| Cioffi-Revilla & Lai 1995 の「近代の 10 分の 1」 | 要旨の二次的な要約 |
| Levy 1983 の「伝染」 | 二次的な要約 |
| Brecke の Conflict Catalog | 論文と配布元の URL |
| Bremer & Mihalka 1977、Barfield 1989、Tilly 1990 | DOI なし（URL 未確定） |
| ローマ–ペルシアの戦争の数え方（15、約 3.8/世紀、平和の長さ） | 戦争の区切り方（337–363 を一つと数えるか、371–377 を入れるか）で変わる |
| 係数 `β_R`、`β_C`、`β_O`、`β_N`、`τ_R`、`τ_C`、`τ_Δ`、牧畜の閾値 350 mm、`h_0` 0.01 | 文献の向きと桁からの置き方。大きさは文献で決まらない |
| 前近代の隣国どうしの戦争の割合 ≥ 85 %、政体・世紀あたり 3–8 | 目安。Brecke の目録で確かめる |
