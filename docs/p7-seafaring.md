# 渡海の推進：更新世の人は自力で海を渡れたか（文献の見直しと設計の案）

2026-12-18。P7（−120 kyr → 0 年）の渡海の弧（`docs/p7-land.md` §9）の前提を見直す。**文書だけ**で、モデルのコード・実行・
データの取得は無い。所有者の問い（原文）：

> 「そもそも船って自力航行できるかどうかかなり怪しくないか」

今のモデルは、櫂で漕ぐ舟が対水 0.5・1.0・1.5 m/s（主は 1.0）を休まず保ち、時代の月別の海流の中を向首角を取ってまっすぐ進み、
航海の時間 `T` ≤ 48 h（帯 24・96 h）の弧だけを通す（`p7-land` §9.1・§9.7）。この文書は (1) その前提を文献で確かめ、(2) 代わりの
設計を式と言葉で並べ、(3) 推奨と所有者の判断を挙げる。

- **凡例**（読んだ範囲）：**全文**＝本文を読んで確かめた数・文。**要旨**＝要旨だけから読んだもの。**二次**＝他の論文の本文の引用
  から読んだもの（原典は未読）。**書誌のみ**＝Crossref で書誌を確かめたが中身を読めていない。**要確認**＝確かめられなかった事実。
  **派生**＝読んだ数からこの文書で計算したもの。【仮置】＝出典の無い値。**証拠**＝遺物・実験・観測で直接示されたこと。
  **推論**＝証拠から著者が導いた解釈。
- DOI は全て Crossref API（`api.crossref.org/works/<doi>`）で著者・年・題・誌を照合した（2026-12-18）。要旨は Crossref・OpenAlex・
  Semantic Scholar の API、全文は出版社・PMC・機関リポジトリの公開版（Bradshaw 2019 は受理稿）から読んだ。
- 守ること（`p7-design` 冒頭、所有者の方針）：**到達年代は目標にしない**（P7-E は目安、基準は結果に合わせて動かさない）。値は文献
  の桁から置き、結果を見て変えない。新しい仕組みはどれも既定で切の param にし、既存の基準の実行はビット単位で同じに保つ。

## 0. 要約

| 問い | 答え |
|---|---|
| 更新世の舟の**遺物**はあるか | **無い**。最古の丸木舟の遺物は東アジアで 8000–7500 cal BC（Kaifu 2019、全文・二次）、帆の最古の図像は約 5000 BP のエジプト（同、全文・二次）。更新世の舟・櫂・帆は一つも見つかっていない |
| では何が証拠か | **渡った結果**：一度も陸続きにならなかった島（スラウェシ、ウォレシアの島々、サフル、琉球、神津島など）に人が居たこと。サフルは 65 ka（Clarkson 2017）か ≤50 ka（O'Connell 2018）かで両論。スラウェシの洞窟画 ≥51.2 ka（Oktaviana 2024、要旨）。琉球の連続した居住 35–30 ka（Fujita 2016、要旨）。外洋魚の漁 42 ka（O'Connor 2011、要旨） |
| 意図した航海か漂流か | **琉球とサフルについては、漂流だけでは説明しにくい**というのが近年の模型の結論（推論）。漂流ブイ 114 個のうち黒潮を横切ったのは 5 個（4 %）、中・南琉球の 20 km 以内に近づいたのは 3 個（3 %）（Kaifu 2020、全文）。ウォレシアの「隘路」の渡りの偶然の到着は ≤5.4 %（北の道）・≤6.5 %（南の道）（Bird 2019、全文）。人口の模型では、偶然の流れ着きでサフルに住みつくには「非現実的に多くの人が非現実的に頻繁に」流される必要がある（同）。**反論**：ウォレシアは漂流だけで渡れる地理で、天然の竹の筏があった（Anderson 2018、要旨）。少人数（10 人以下）の創始も出生・死亡の率によっては成り立ち、偶然の移住は「完全には除けない」（Ihara 2020、要旨） |
| 漕いで進めたか | **実験では進めた**：旧石器の道具で作った 7.5 m の丸木舟が静かな水で **1.08 m/s**、黒潮を横切って 225 km・45.2 h で与那国へ（Kaifu 2025、全文）。竹の筏は **0.83・0.79 m/s** で黒潮を渡れず（Kaifu 2019、全文）、葦の筏は「速さ・機動性・耐久性が足りない」（Kaifu 2021、要旨）。**ただし実験は「できた」ことを示すだけで、「そうした」ことの証拠ではない** |
| モデルの 1.0 m/s・48 h は | **楽観の上端**（`p7-land` §9.8 と同じ結論）。1.0 m/s は旧石器型の舟の実測の上端で、静かな水・訓練された漕ぎ手の値。実際の航海は 45 h のうち約 8.6 h が漂流（Kaifu 2025、全文）。Bird 2019 は「最小限の」進みとして **0.25 m/s** を置いた（全文）。1.5 m/s を対水で保つ旧石器型の舟の測定は無い |
| 風は | 漂う筏には効く。Bird 2019 は筏・丸木舟の風圧流（leeway）を 10 m の風速の **4 %** と置いた（全文、仮定）。重い漂流物の実測は 0.8–2 %（Breivik 2011、全文）。風速 10 m/s なら 0.08–0.4 m/s で、弱い漕ぎと同じ桁。今の海流の場（GLORYS 15.81 m）は 15 m の抵抗体を付けた漂流ブイと同じ深さの流れで、**水面の物に風が直接かける分は入っていない**（`ocean-currents` C-7） |
| 設計の案 | (a) 純粋な漂流（ラグランジュの粒子の追跡、風あり・なし、生存時間内の着岸の確率）、(b) 漂流＋弱い漕ぎ（0.2–0.5 m/s、目標へ向かう）、(c) 今の弧、(d) 時代で変わる技術 |
| 推奨 | **第一に、推進の仮定より先に「海の弧を拡散で漏らさない」**：今は局所交換（後退オイラー）が海の弧の向こうにごく少ない人を即座に置き、そこから育つので、弧がつながっていれば渡れる（P7-3 の試しで `r_sea` を 3 → 10 にしてもサフルは 544 年遅れるだけ）。渡海を**離散の出来事**（人の組・成功の確率・海での損失）にし、小さな創始集団の絶滅を入れる。**第二に**、(a) と (b) を一つの粒子の追跡（漕ぐ速さ `v_p` = 0 が (a)）で作り、成功の確率の弧の表にする。(c) は楽観の上界の版として残す。(d) の年代の切り替えは**入れない**：渡海の能力の年代の証拠はどれも「島への到達の年代」そのもので、それで切り替えると到達年代に合わせるのと同じになる |
| 所有者に決めてほしいこと | §8 の 9 項目（文献の読み、主の推進の仮定、拡散の扱い、創始の規則、風のデータ、漂流の値の帯、技術の時代変化、検証の規則、作業の順） |

## 1. 今のモデルの前提（実装の性質と観測事実、既存の文書から）

- **弧の時間**（`ocean/voyage.py`、`p7-land` §9.1）：舟は対水の速さ `v` を一定に保ち、区間ごとに測地線の航路を守る。対地の速さは
  `v_g = Q_∥ + √(v² − |Q_⊥|²)`。どこかで `|Q_⊥| > v` なら `cross_current`（航路を保てない）、`v_g ≤ 0` なら `adverse`（進めない）
  で、その向きの弧は無い。**流されながら渡ること・休むこと・失敗すること・風は無い**。
- **上限**：12 か月の出航の最小の `T` に `T_max` = 48 h（帯 24・96 h）。`v` は 0.5・1.0・1.5 m/s で、主は 1.0（所有者の決定
  2026-12-18）。文献の判定は「上下の界だけ」「楽観側」（`p7-land` §9.8）。
- **移住と局所交換での使われ方**：弧の重さは `r_sea × v_walk × T`（`r_sea` = 3）。移住の打ち切り（3λ = 450 km）の内側の弧
  （`T ≤ 29.8 h`）は移住に、全ての弧は局所交換に使われる（`p7-land` §9.1 の 7）。局所交換は後退オイラーの陰解法で、「前線の先に
  ごく小さい正の人数が置かれる」（`p7-forage` §3.2、実装の性質）。
- **P7-3 の試し**（`p7-forage` §4・§5、1 シード、判定しない、弧は暫定の旧表）：出発から 7,982 年でサフルに 1,000 人。`r_sea` を
  10 にしても 544 年遅れるだけ、未判定の弧を閉じると −111,001 年まで届かない。**つまり今のモデルでは、渡海の難しさは主に「弧が
  あるか無いか」で効き、弧の重さ（危険）はほとんど効かない**（観測事実からの読み）。この点は推進の仮定を変えても残る（§6.0）。

## 2. 更新世の渡海の証拠

### 2.1 何が「証拠」になっているか

更新世の舟は一つも見つかっていない（Kaifu 2019：「the lack of physical evidence of Pleistocene watercraft」、全文）。証拠は
(i) 陸続きにならなかった島に人が居た年代、(ii) 島で海の資源を使った跡、(iii) 島の外から運ばれた石材、(iv) 実験と模型、の 4 種類で、
(i)–(iii) が**証拠**、そこから「舟があった」「意図して渡った」は**推論**。

| 地域 | 何が分かっているか | 出典（DOI） | 読んだ範囲 | 種類 |
|---|---|---|---|---|
| サフル（豪・ニューギニア） | マジェドベベの居住 65.0 ± 5.7 ka | Clarkson et al. 2017, *Nature* 547:306–310（10.1038/nature22968） | 書誌のみ（値は Bradshaw 2019 の本文で二次） | 証拠（年代は議論あり） |
| | 65 ka は「unlikely to be valid」、到達は 50–55 ka 以降と読む | O'Connell et al. 2018, *PNAS* 115:8482–8490（10.1073/pnas.1808385115） | 要旨 | 証拠の再評価 |
| | サフルへは約 100 km の渡りが少なくとも 1 回と 20–30 km の渡りが数回要る | Bird et al. 2019, *Sci. Rep.* 9:8220（10.1038/s41598-019-42946-9） | 全文 | 古地理の推論 |
| | 北の道（スラウェシ→ミソール）を最小費用の経路で支持 | Kealy et al. 2018, *J. Hum. Evol.* 125:59–70（10.1016/j.jhevol.2018.10.003） | 要旨 | 模型の推論 |
| | ティモール・ロティから北西オーストラリアの沖の島々（70–10 ka に陸）へ：見えるのは岸近くの高所から、最短 87 km。偶然の到着の確率はどの時期も低く、夏のモンスーンの意図した航海なら 4–7 日で成功しやすい。遺伝から創始集団 >72–100 人 | Bird et al. 2018, *Quat. Sci. Rev.* 191:431–439（10.1016/j.quascirev.2018.04.027） | 要旨 | 模型の推論 |
| | 70–60 ka の北西オーストラリアへの道 | Norman et al. 2018, *Quat. Sci. Rev.* 180:229–239（10.1016/j.quascirev.2017.11.023） | 書誌のみ | — |
| ウォレシア | スラウェシの洞窟画：最小年代 50.2 ± 2.2 ka（レアン・ブル・シポン 4）、≥51.2 ka（レアン・カランプアン） | Oktaviana et al. 2024, *Nature* 631:814–818（10.1038/s41586-024-07541-7） | 要旨 | 証拠（スラウェシはスンダと陸続きにならなかったので渡海の下限：推論） |
| | ティモールのジェリマライで 42,000 年前の外洋魚（マグロなど）と最古の釣り針 | O'Connor et al. 2011, *Science* 334:1117–1121（10.1126/science.1207703） | 要旨 | 証拠（海の技術の高さは推論） |
| 琉球・日本 | 沖縄のサキタリ洞で 35–30 ka からの連続した居住、貝の道具・ビーズ・最古の釣り針 | Fujita et al. 2016, *PNAS* 113:11184–11189（10.1073/pnas.1607857113） | 要旨 | 証拠 |
| | 琉球の 1,200 km の島の列はほぼ全体が 30,000 cal BP までに住まれた。朝鮮海峡の渡り約 38,000 cal BP。神津島（当時本州から約 38 km）の黒曜石が本州の遺跡に：「the world's oldest secure evidence of a planned maritime voyage」（Ikeya 2015 の引用） | Kaifu et al. 2019, *Antiquity* 93:1424–1441（10.15184/aqy.2019.90） | 全文（Ikeya 2015 は二次、書籍の章で DOI なし） | 証拠（計画は推論） |
| 地中海 | 下部・中部旧石器の資料は「inconclusive」。上部旧石器の海の活動は控えめで、外洋の道への飛躍はキプロスとエーゲ海でヤンガードリアスの頃 | Broodbank 2006, *J. Mediterr. Archaeol.* 19:199–230（10.1558/jmea.2006.v19i2.199。Crossref の発行年は 2007） | 要旨 | 総説の推論 |
| | クレタ南西岸の石器を地質から ≥130 ka とし、海を渡ったとする | Strasser et al. 2010, *Hesperia* 79:145–190（10.2972/hesp.79.2.145） | 要旨 | 議論あり（年代は地質の文脈からで、Broodbank の「inconclusive」と対立） |
| | 東地中海の中期更新世の渡り、ペロポネソス・イオニア諸島の早い渡り、メロス島の黒曜石の水和年代 | Howitt-Marshall & Runnels 2016（10.1016/j.jaa.2016.04.005）、Ferentinos et al. 2012（10.1016/j.jas.2012.01.032）、Laskaris et al. 2011（10.1016/j.jas.2011.05.019） | 書誌のみ（年代の数は**要確認**） | — |
| | 「人は地中海の島に思っていたより早く着いた」 | Simmons 2012, *Science* 338:895–897（10.1126/science.1228880） | 要旨（1 文） | 総説 |
| | 更新世の拡散は陸のものとする通説に、島の石器が挑んでいる（論争の整理） | Leppard & Runnels 2017, *Antiquity* 91:510–519（10.15184/aqy.2017.16） | 要旨 | 総説 |
| アメリカ | 約 16,000 年前までに北太平洋の海岸は、海面の高さのまま途切れない海の道（「kelp highway」）になりえた | Erlandson et al. 2007, *J. Isl. Coast. Archaeol.* 2:161–174（10.1080/15564890701628612） | 要旨 | 仮説（著者も「may have provided」） |
| 他の人類（P7 の範囲の外） | フローレス島に約 100 万年前、ルソン島に 709 ka、スラウェシにも早い居住 | Brumm et al. 2010（10.1038/nature08844）、Ingicco et al. 2018（10.1038/s41586-018-0072-8）、van den Bergh et al. 2016（10.1038/nature16448） | 書誌のみ（数は題から。スラウェシの年代は**要確認**） | 証拠（渡り方は不明。漂流説の根拠によく使われる） |

### 2.2 舟の技術の証拠（直接）

| 事柄 | 値 | 出典 | 読んだ範囲 |
|---|---|---|---|
| 最古の丸木舟の遺物（東アジア） | 8000–7500 cal BC（中国・朝鮮・日本） | Kaifu 2019（Jiang & Liu 2005 ほかの引用） | 全文・二次 |
| 縄文の舟 | 160 以上が出て全て丸木舟。櫂は片刃の櫂で、櫓・帆の証拠は無い | Kaifu 2019 | 全文・二次 |
| 帆 | 「Globally, sailing is regarded as a Holocene invention」、最古の図像は約 5000 BP のエジプト、東アジアは約 3000 BP | Kaifu 2019、Kaifu 2025 | 全文・二次 |
| 刃部磨製石斧（丸木舟を作れる道具） | 日本で約 38,000 cal BP から | Kaifu 2019、Kaifu 2025 | 全文・二次 |
| 筏 | 「simpler watercrafts, such as floats and rafts, may also have been used … there is currently no evidence for them」（東アジア） | Kaifu 2019 | 全文 |
| 繊維の技術 | サフルに来た人は縄・網などの繊維の技術を持っていたはずで、その役割は見落とされがち | Balme 2013, *Quat. Int.* 285:68–75（10.1016/j.quaint.2011.02.029） | 書誌と機械の要約だけ（**要確認**） |

**まとめ**：更新世の舟の形・材料・推進は**何も直接は分かっていない**。「帆は無かった」は完新世まで証拠が無いことからの推論で、
「櫂はあった」も縄文の遺物からの類推（Kaifu 2019：「Palaeolithic crafts were propelled most probably by single-blade paddles」、
全文、推論）。

## 3. 意図した航海か、偶然の漂流か

### 3.1 漂流説

- 植物の筏・軽石の筏で、洪水・噴火・津波の後に偶然着いたとする説がある（Bird 2019 の本文がその文献 4 本を挙げて整理、全文）。
  フローレスの他の人類について津波などによる漂流を論じたもの：Dennell et al. 2014, *Quat. Sci. Rev.* 96:98–107
  （10.1016/j.quascirev.2013.06.031、書誌のみ。津波の議論の中身は**要確認**）。
- 動物では漂流の観測がある：ハリケーンの後に流木でトカゲが島へ渡った（Censky et al. 1998, *Nature* 395:556、
  10.1038/26886、書誌のみ）。2011 年の津波の漂流物で 289 種の沿岸の生物が 6 年かけて北米・ハワイへ渡った。大半は生分解しない物の
  上（Carlton et al. 2017, *Science* 357:1402–1406、10.1126/science.aao1498、要旨）。**人ではない**：人は水が無ければ数日で死ぬ。
- ウォレシアは漂流だけで渡れる地理で、太い竹が天然の筏として浮かび、温かい海と組み合わさって西太平洋の早い渡海を有利にした。
  竹の乏しいサフルの東ではずっと遅れた（Anderson 2018, *J. Isl. Coast. Archaeol.* 13:224–234、10.1080/15564894.2016.1277286、
  要旨、推論）。
- 帆を付けた竹の筏で、追い風と海流に乗ってティモールからオーストラリアへ 800 km 以上流れた実験（Nale Tasih 2：Bednarik et al.
  1999, *IJNA* 28:25–33、10.1111/j.1095-9270.1999.tb00819.x。内容は Kaifu 2019 の本文から二次）。Kaifu 2019 は、このような
  片道の漂流（「gambling」）でスンダからサフルの全行程を説明できるかを疑う（全文）。帆を使った点は更新世の推進としては時代に
  合わない（§2.2）。Bednarik の他の実験（1998、*IJNA* 27:139–149、10.1111/j.1095-9270.1998.tb00797.x；2001、*Human Evolution*
  16:229–242、10.1007/BF02437414；総説 2003、*Camb. Archaeol. J.* 13:41–66、10.1017/S0959774303000039）は書誌（2003 は要旨）
  だけ読んだ。2003 の要旨は、海の旅は前期更新世に始まり、人類の認知が「severely misjudged」されてきたと主張する（推論）。

### 3.2 漂流の模型と観測

| 出典 | 方法 | 結果（数） | 読んだ範囲 |
|---|---|---|---|
| Kaifu et al. 2020, *Sci. Rep.* 10:19785（10.1038/s41598-020-76831-7） | NOAA の衛星追跡の漂流ブイ（SVP、15 m に抵抗体、風の滑りを抑える設計）で、台湾・ルソンの東岸 10 km 以内から 3–20 日の航跡 138 本（1989–2017） | 台湾から 122 本のうち 114 本が黒潮（0.5 m/s 超）に運ばれ、**横切ったのは 5 本（4 %）**、中・南琉球の 20 km 以内に近づいたのは 3 本（3 %）、北琉球には 14–20 日で 8 本（7 %）。横切った 5 本のうち 4 本は強い冬の北東季節風の下（その時期に人は海に出ないだろう、と著者）。ルソンから 13 本のうち琉球へ向かったのは台風の 1 本。結論：漂流では琉球への移住を説明できない | 全文 |
| Bird et al. 2018 | 0.1° の海流と風の粒子の模型（Kaifu 2020 の引用では成功 <5 %） | 偶然の到着は「low at any time」、意図した夏の航海は 4–7 日で成功しやすい | 要旨（<5 % は Kaifu 2020 の本文で二次） |
| Bird et al. 2019 | 0.1° の海流と気象（1993–2007）の粒子の模型。1 回の出航で 100 隻を 24 時間・10 km 以内に放す。**風圧流は 10 m の風速の 4 %（筏・丸木舟に適当として仮定）**。3 つの場合：(i) 偶然：全ての日・月・年、4 日の漂流（1 地点 541,500 回）；(ii) 意図：好適な週・全ての年、指定の向きに 0.25 m/s の進みを足し 2–5 日；(iii) 最適：最適の月の最適の週、0.25 m/s、成功 50 % 以上になるよう 2–7 日 | 偶然の到着：サフルへのどの道も、成功 0–6.5 % の渡りを少なくとも一つ含む（隘路は北 ≤5.4 %、南 ≤6.5 %）。地点 8（約 90 km）：一年を通した偶然 25.1 %（4 日）、**最適の時期を選べば漕がずに 82.6 %（4 日）**、0.125 m/s で >90 %・3 日、0.25 m/s で 2 日、0.5 m/s で 1.5 日。意図の場合：北の道の最後の渡り 12.9–89.0 %。最初の渡り（地点 1、スラウェシへ）は偶然 25.5 %（4 日）、最適 99.6 %（1 日）。バリ–ロンボク（約 30 km）は 3 月に 12–48 時間で 50 % 超がロンボクの隣のセルを通る | 全文 |
| Avis, Montenegro & Weaver 2007, *J. Isl. Coast. Archaeol.* 2:197–209（10.1080/15564890701518557） | 漂流と追い風の帆走の模型（ラピタ、完新世） | ニア・オセアニアからサモアまでの主な渡りは漂流でも追い風の帆走でも説明できる。トンガ・サモアは異常な風と海流のときだけ | 要旨 |
| Montenegro, Callaghan & Fitzpatrick 2016, *PNAS* 113:12685–12690（10.1073/pnas.1612426113） | 帆走の模型（Seascape）。海流と風は US Navy Marine Climatic Atlas の月別の頻度から**24 時間ごとに無作為に選び直す**。風は ERA-Interim（1°、6 時間、1979–2012） | 季節と ENSO で成功率が大きく変わる（例：マルク諸島からパラオ 5–35 %） | 全文（完新世の帆走で、方法の雛形として） |
| Montenegro et al. 2008, *J. Archaeol. Sci.* 35:355–367（10.1016/j.jas.2007.04.004） | 漂流の模型（サツマイモの伝播） | — | 書誌のみ |
| Callaghan 2003, *Antiquity* 77:796–804（10.1017/S0003598X00061731） | 帆の筏の性能を入れた海岸の航海の模型 | 北向き 2 か月、南向き 5 か月以上 | 要旨 |

**読み**：
- 漂流の到着の確率は**渡りごとに桁で違う**（25 % の渡りも 4 % の渡りもある）。「漂流では渡れない」は全体ではなく、強い海流の
  横断（黒潮）や長い隘路の渡りについての結論（推論）。
- **出航の時を選ぶだけで、漕がなくても成功が大きく上がる**（地点 8 で 25.1 % → 82.6 %、Bird 2019、全文）。意図と推進は別の量で、
  「時を選ぶ」「向きを少し保つ」が「速く漕ぐ」と同じくらい効く。
- 実際の漂流の成功は、月平均の場には無い出来事（台風、季節風の強い日、渦が黒潮を乱した日）に左右された（Kaifu 2020、全文）。
  **月平均の場で漂流を計算すると、この変動を失う**（§5.3）。

### 3.3 創始集団の大きさ（人口の議論）

| 出典 | 主張 | 読んだ範囲 |
|---|---|---|
| Bradshaw et al. 2019, *Nat. Ecol. Evol.* 3:1057–1063（10.1038/s41559-019-0902-6） | 擬似絶滅の確率 ≲0.1 を保つには創始の総数 1,300–1,550 人。一度に、または「multiple voyages ≥ 130 people over ≳ 700 years」（本文：約 130 人ずつ 700–900 年） | 全文（受理稿） |
| Bird et al. 2019 | 偶然の漂流と人口の模型（10–100 人の大人が年 0.01–0.25 の確率で流される）：北の道は ≥40 人が ≥0.05/年（20 年に一度）で流されるまで成功の確率が低い。サフルで絶滅を避ける確率が 0.8 を超えるのは平均 50 人が 0.15/年（約 7 年に一度）から。擬似絶滅の閾値は女性 10 人（総数 20 人）。結論：偶然の到着は「implausible」 | 全文 |
| Allen & O'Connell 2020, *Archaeol. Oceania* 55:1–14（10.1002/arco.5207） | 遺伝の研究から、最初の波は数百人か千の桁の下の方。最小の仮定（最も簡単な舟、最短の道、最小の集団）を見直すべき | 要旨 |
| Bradshaw et al. 2021, *Nat. Commun.* 12:2440（10.1038/s41467-021-21551-3） | 確率的な生態の模型で、北西サフル陸棚からの入りが主。大陸全体に 4,368–5,599 年、0.71–0.92 km/年 | 要旨（P7 では比較の材料にもしない：到達の年代と速さそのものなので） |
| Ihara et al. 2020, *J. Hum. Evol.* 145:102839（10.1016/j.jhevol.2020.102839） | 血縁の無い若い男女 10 人以下でも、現代の狩猟採集民の出生・死亡の範囲で定着しうる。偶然の流れ着き（世帯が流される）は成功しにくいが、出生・死亡の組み合わせによっては無視できない見込みがあり、「完全には除けない」。最小の創始集団は出生・死亡の率で大きく変わる | 要旨 |
| Kaifu 2020（Ihara の議論の紹介） | 狩猟採集民の移動は世帯の単位。漁の舟が男女別なら、漁の舟の漂流は移住にならない。偶然の移住が成り立つのは、2 つ以上の家族がほぼ同時に同じ島に着くとき | 全文 |
| Davidson & Noble 1992, *Archaeol. Oceania* 27:135–142（10.1002/j.1834-4453.1992.tb00297.x） | オーストラリアの最初の植民は「現代的な行動」の最古の証拠 | 書誌のみ |

**読み**：創始に要る人数は**数人〜千人以上で 2 桁以上の幅**があり、仮定（出生・死亡の率、擬似絶滅の定義）で決まる。モデルに入れる
なら値は【仮置】の帯で、到達年代を見て選ばない。

## 4. 推進：中期・上部旧石器の技術で何ができたか

### 4.1 速さの実測と模型

| 舟・場合 | 速さ（対水、特記を除く） | 条件 | 出典 | 読んだ範囲 |
|---|---|---|---|---|
| 丸木舟（7.55 m、241 kg、5 人） | **1.08 m/s** | 静かな岸近く、GPS | Kaifu 2025, *Sci. Adv.* 11:eadv5507（10.1126/sciadv.adv5507） | 全文 |
| 同、黒潮の中 | 対地 2 m/s 超 | 海流込み | 同 | 全文 |
| 同、全行程 | 225 km・45 h 10 min（平均の対地 約 1.38 m/s：派生）。29.8 h で疲れ切り漂流、38.4 h に漕ぎ直す（約 8.6 h の漂流）。漕いだ割合 ≈ 0.81（派生、短い休みを含む） | 伴走船から水を少し補給、現代の地図の知識 | 同（値は `p7-land` §9.8 で全文から引いたもの） | 全文 |
| 丸木舟の模型 | 0.6–1.08 m/s の一定の漕ぎで 3 日以内。1.0 m/s の模型は実際の航跡と重なるが、模型 52 h は実際 44 h より 8 h 長い（漕がない時間のため）。模型は最大の漕ぐ速さを保ち続けると仮定 | 3 つの海洋模型、現代と更新世の海 | Chang et al. 2025, *Sci. Adv.* 11:eadv5508（10.1126/sciadv.adv5508） | 全文（`p7-land` §9.8） |
| 竹の筏 IRA 1・IRA 2 | **0.83・0.79 m/s** | 静かな水。黒潮（1.5 m/s）の中で制御を失う。「After 14 hours and 80km of paddling, we gave up」 | Kaifu 2019 | 全文 |
| 竹の筏（伝統） | 3 km/h（0.83 m/s）を超えない | 漕ぐ竹の筏 | Kaifu 2020 の引用（文献 59） | 二次 |
| 葦の束の筏（2 艘） | 安定と浮力は優れるが、機動性・速さ・耐久性が足りない（数は読めていない：**要確認**） | 琉球 | Kaifu et al. 2021, *J. Isl. Coast. Archaeol.* 17:571–584（10.1080/15564894.2021.1872120） | 要旨 |
| 漕ぐ進みの模型 | 0.125・0.25・0.5 m/s（0.25 を「minimal (but arbitrary)」として主） | 風 4 % ＋ 0.1° の海流 | Bird 2019 | 全文 |
| 帆 | 更新世の証拠なし。Nale Tasih 2 は帆の筏 | — | Kaifu 2019、Bednarik 1999 | 全文・二次 |

### 4.2 所有者の問いへの答え（推論の段階を分けて）

1. **証拠として言えること**：更新世の人は、少なくとも 5 万年前ごろから西太平洋で、一度も陸続きにならなかった島に住んだ。
   約 38–30 ka には朝鮮海峡・神津島・琉球の島々に住んだ（神津島は島の外から石を運んだ）。舟そのものは見つかっていない。
2. **実験として言えること**：上部旧石器の道具で作れる丸木舟は、訓練された漕ぎ手なら 1 m/s 前後で数十時間進み、黒潮を横切れた。
   竹・葦の筏は 0.8 m/s 前後かそれ以下で、強い海流は渡れなかった。**これは「できた」ことで、「そうした」証拠ではない**。
3. **推論として言えること**：琉球（黒潮）とサフル（隘路の渡り、創始の人数）は、漂流だけでは説明しにくい、と近年の模型の多くが
   結論する。反論（ウォレシアは漂流で渡れる、少人数でも定着しうる）もあり、決着してはいない。
4. **分からないこと**：120–60 ka（P7 の最初の半分）に現生人類がどれだけ海を渡れたか。サフルの 65 ka を認めるかで変わり、
   それより前の現生人類の渡海の証拠は読んだ範囲に無い。地中海の更新世の渡海は議論が続く。
5. **モデルへの含意**：「自力で漕ぐ舟」は**ありうるが、証拠のある期間・地域は限られ、モデルの 1.0 m/s・休まず・全期間・全球は
   楽観の上端**。所有者の疑いは、「全く進めなかった」ではなく「今の仮定が強すぎる」という形で文献に支持される。

## 5. 風と海流：漂う筏に何が効くか

### 5.1 風圧流（leeway）

- 定義：漂う物の、周りの水（表層の流れ）に対する滑りで、風と波で生じる。10 m の風速に比例する下風の成分と横風の成分で表す
  （Breivik et al. 2011, *Appl. Ocean Res.* 33:100–109、10.1016/j.apor.2011.01.005、全文：arXiv 1111.0750）。
- 実測（重く深く沈む物）：コンテナの模型 約 1.4 %、ドラム缶 0.8 %（横風 0.4–0.6 %）、機雷 2 %（Breivik 2011、全文）。
  救命筏・人の乗った小舟の係数は米国沿岸警備隊の報告（Allen & Plourde 1999 ほか、DOI なし）にあるが読めていない（**要確認**）。
- 考古の模型の仮定：筏・丸木舟に 4 %（Bird 2019、全文、仮定で出典の明示なし）。
- **桁**（派生）：風速 5–10 m/s で 4 % なら 0.2–0.4 m/s、1 % なら 0.05–0.1 m/s。漕ぐ進み 0.25 m/s（Bird 2019）や多くの海の表層流と
  同じ桁で、**漂流と弱い漕ぎの場合には無視できない**。1.0 m/s で漕ぐ今の弧では相対的に小さい。

### 5.2 今の海流の場との関係

- 今の場は GLORYS12V1 の月別の気候値（1993–2016）の **15.81 m の層**を時代の海域に補正したもの（`ocean-currents` §5 ②）。
  深さは漂流ブイの抵抗体（15 m）に合わせてある。漂流ブイは「15 m の上層の平均の流れと風による表層の流れ（エクマン流）の
  合わさった動き」をし、風の滑りを抑える設計（Kaifu 2020 の方法、全文）。
- したがって**今の場は、現代の風が水を動かす分（エクマン流）の 15 m での値を含むが、水面に浮く物に風が直接かける分（leeway）と
  波によるストークスの流れは含まない**（`ocean-currents` C-7 の読みと同じ）。筏の漂流には leeway を足す必要がある。
- Kaifu 2020 は、漂流ブイは舟より風を受けにくいので、琉球の季節風（夏は南西、冬は北東：島から離す向き）の下では、ブイの到着の
  割合は舟の上限に近いとした（全文、推論）。Kaifu 2025 の漂流の 8.6 h は、模型（JCOPE-T）に無い南からのうねりで島へ近づいた
  （全文）。風・うねりは両向きに効く。

### 5.3 時間の変動

- Bird 2019 は 1993–2007 の実際の日々の海流と気象で 15 年分の出航を数えた（全文）。Montenegro 2016 は月別の頻度から 24 時間ごとに
  風と海流を選び直した（全文）。Kaifu 2020 の黒潮の横断は、渦と季節風が黒潮を弱めた日に起きた（全文）。
- 今の場は**月平均の気候値だけ**（日々の変動・渦・台風が無い）。月平均の場で粒子を流すと、軌跡はほぼ決定的になり、稀な横断を
  過小に（あるいは平均の流れが岸へ向く所では過大に）見積もる（**仮説**）。補う方法は (i) 渦の拡散を表す乱歩 `K`【仮置】、
  (ii) 風を日々の分布から無作為に選ぶ（Montenegro 2016 の方式）、(iii) 日々の海流を取る（GLORYS の日別は全球 1 層でも月別の
  約 30 倍の大きさになり、**今は勧めない**：月別 1 層の転送は約 5 GB、`ocean-currents` §5 ②）。

### 5.4 風のデータの候補

| 候補 | 中身 | 期間・解像度 | 使える形 | 入手（**要確認**を含む） |
|---|---|---|---|---|
| **ERA5**（Hersbach et al. 2020, *Q. J. R. Meteorol. Soc.* 146:1999–2049、10.1002/qj.3803） | 10 m の風 u10・v10（海の上も） | 要旨：1950 年から（論文の時点で 1979 年から公開）、時間ごと、31 km | GLORYS と同じ 1993–2016 の月別の気候値（平均と、日々の風の分布の統計）を作る | Copernicus Climate Data Store（アカウントが要る。ライセンスの文言は**要確認**）。月平均の u10・v10 の全球 0.25°・24 年 × 12 か月なら、float32 で約 2.4 GB（派生：1440 × 721 × 4 B × 576 枚。配布の圧縮後の大きさは**要確認**）。日別の全期間は数十 GB の見込みで、地域の窓に限る |
| PMIP4 の LGM など（Kageyama et al. 2021, *Clim. Past* 17:1065–1089、10.5194/cp-17-1065-2021） | 多数の気候模型の 21 ka の実験。風の変数（uas・vas）は ESGF にある見込み（**要確認**） | 21 ka の一枚（他に 6 ka・127 ka・産業革命前の実験：**要確認**） | 現代と LGM の差（風の型の変わり方）を感度として | 模型ごとに違い、要旨は「Differences in simulated climate between individual models remain large」 |
| HadCM3 の 120 kyr のスナップショット（Singarayer & Valdes 2010, *Quat. Sci. Rev.* 29:43–55、10.1016/j.quascirev.2009.10.011） | Beyer 2020 の元の模型 | 120 ka から 1–2 kyr ごと（Beyer 2020 の要旨から） | 時代の風の場（粗い 3.75° × 2.5°、`p7-design` §3.1） | 風の出力が公開されているかは**要確認** |
| Beyer et al. 2020（10.1038/s41597-020-0552-1、プロジェクトに既にある） | 月別の**風速**（向きの無いスカラー） | 120 ka–0、0.5° | **使えない**：向きが無く、海は欠測（`p7-design` §3.1） | 手元にある |
| TraCE-21ka（Liu et al. 2009, *Science* 325:310–314、10.1126/science.1171041） | 連続の実験、風を含む見込み（**要確認**） | 22 ka から | 完新世の前後だけ | 大きい（**要確認**） |

**推奨**：ERA5 の現代の気候値（1993–2016）を使い、海流と同じ「現代の風の型を仮定した」結果として書く（C-7 と同じ扱い）。
時代の風（PMIP4・HadCM3）は感度にとどめる（取得の前に所有者に報告）。

## 6. 設計の案

### 6.0 どの案にも共通の問題：海の弧を拡散で漏らさない

- **今の性質**（実装の性質、§1）：局所交換は後退オイラーの陰解法で、弧の向こうの空のノードにごく少ない正の人数を置く。人口の
  式は連続で、空のノードに少しでも人が置かれれば、収容力の下で指数的に育つ。だから**どれほど難しい（重い）弧でも、つながって
  いれば時間の問題で渡れる**。P7-3 の試しで `r_sea` を 3 倍にしてもサフルが 544 年しか遅れないのはこの形と合う（観測事実からの
  読み、**仮説**）。
- 渡海の文献の量は「**一回の航海の成功の確率**」「**一度に着く人数**」「**着いた小さな集団が生き残る確率**」の 3 つで（§3）、
  連続の拡散の流束ではない。推進の仮定をどう変えても、拡散で漏れる限りこの 3 つは効かない。
- **案 E（出来事としての渡海）**：渡海の弧を局所交換と移住の Dijkstra から外し（新しい param、既定は切）、新しい系
  `SeaVoyages`（既定は切）で年ごとに離散の出来事として扱う：

  - 出航の数：海岸のノード `i`（人口 `N_i`）から年 `t` に出る航海の数 `A_i ~ Poisson(λ_i)`。意図した航海は
    `λ_i = a × N_i / N_ref × π_i(t)`（`π_i` は移住の圧力：既存の飢饉の圧力か `P/K`）、偶然の漂流は `λ_i = λ_acc × N_i / N_ref`。
    `a`、`λ_acc`、`N_ref` は【仮置】（Bird 2019 は 0.01–0.25/年を**探った範囲**として置いた：値の根拠ではない）。
  - 一航海の人数 `g`【仮置】：帯 5–50 人（Ihara 2020 の 10 人以下〜Bird 2019 の 10–100 人の大人、Bradshaw 2019 の 130 人は複数の
    舟の合計と読む）。人数は出航のノードから引く。
  - 行き先と成功：行き先 `j` を確率 `p_ij(m)` で選び（§6.1–6.3 の表）、`1 − Σ_j p_ij` は海で失われる（死ぬか元の岸へ戻る：
    戻る割合 `q_ret`【仮置】。Kaifu 2020 は台湾から流れたブイの少なくない数が戻ったと記す、全文）。
  - 小さな集団の生き残り：着いた先の成分が空なら、`g` 人の集団の擬似絶滅を確率で決める。線形の出生・死亡の過程（年の出生率
    `b`、死亡率 `d`、`b > d`）で、`g` 人の系統がいつか絶える確率は `(d/b)^g`。よって定着の確率は
    `P_est(g) = 1 − (d/b)^g`。`b`、`d` は既存の人口動態の値から（`r = b − d`。分け方は【仮置】）。代わりに Bird 2019 の擬似絶滅の
    閾値（総数 20 人）を「空の成分の人口が `N_q` 未満なら 0」に置く決定的な規則もある（単純だが、`g ≥ N_q` の一回の到着で必ず
    定着する）。
  - 乱数：別の乱数の流れ（シードから導く）を使い、切のときは既存の実行がビット単位で同じ（`p7-design` 冒頭の規則）。
  - 移住の打ち切りとの関係（`p7-land` §9.1 の 7 の問い）はこの案では消える：渡海は Dijkstra の外の出来事になる。

### 6.1 案 (a)：純粋な漂流

**式**（粒子 `k`、位置 `x_k(t)`、時代の場の海面 `L`、月 `m`、ℓ）：

```
dx_k = [ Q_{L,m,ℓ}(x_k) + α W_m(x_k, t) ] dt + √(2K) dB_k
```

- `Q`：今の補正済みの時代の月別の表層流。細格子の面の流れ（`face_flow`、`window_flow`）と RT0 の再構成（`voyage.py`）をそのまま
  使えば、セルの中の流れは面の流束を正確に保ち、海岸の法線の流れは 0（`ocean-currents` ④、実装の性質）。
- `W`：10 m の風（ERA5 の現代の気候値、§5.4）。`α`：風圧流の係数【仮置】、帯 {0, 0.02, 0.04}（0：風なし。0.02：重い漂流物の
  実測の上端、Breivik 2011。0.04：Bird 2019 の仮定）。風の時間の変動は、月 `m` の ERA5 の日々の風から 24 時間ごとに一つ選び直す
  （Montenegro 2016 の方式）か、月平均だけ（変動なし）。
- `K`：月平均の場に無い渦と日々の変動を表す水平拡散【仮置】（値は漂流ブイの統計の文献から置く：**要確認**。§7 の検証で桁を
  確かめる）。
- 時間の刻み `Δt` = 1 h【仮置】（RT0 のセルの通過時間より短いことを試験で確かめる）。
- **着岸**：`T_s` 以内に、出発の成分と違う陸の成分の海岸のノード `j` から `r_land` 以内に入った最初の時。`T_s` = 4 日（主、
  Bird 2019 の 3–4 日：その元の出典は軍の技術報告で**未確認**、`p7-land` §9.8）、帯 {2, 7} 日（Bird 2019 の模型の 2–7 日）
  【仮置】。`r_land`【仮置】：帯 {10, 20} km（Kaifu 2020 は 20 km 以内に近づくことを数えた）。RT0 の流れは海岸を横切らないので、
  風なし（`α` = 0）では粒子は岸に「乗り上げ」ず、距離で判定する必要がある。
- **出航**：海岸のノード `i` ごと、月ごとに `N_p` 粒子（Bird 2019 は 100 隻 × 多数の日）を海岸から `r_0` 以内【仮置】（Kaifu 2020・
  Bird 2019 は 10 km）に置く。
- **出力**：`p_ij(m, L)` = `N_ij / N_p`、着くまでの時間の分布。偶然の漂流では月は選べない（`p̄_ij = (1/12) Σ_m p_ij(m)`）。

**モデルへの入れ方**：案 E の偶然の漂流（`λ_acc`）の行き先の確率として。経路グラフの弧にはしない（拡散で漏らさないため）。

**要るもの**：
- データ：今の時代の場（4 海面 × 12 か月 × 3 ℓ、15′ の全球と細格子の窓、外付けドライブの約 2.0 GB）と、ERA5（風を入れるなら）。
- 計算（見込み、未測定）：出航のノードが 10⁴ の桁（**要確認**：今の弧の表の出発のノードの数から数える）× 12 か月 × `N_p` = 100
  × 4 海面 → 約 5 × 10⁷ 本、4 日を 1 h ごとで約 10¹⁰ 粒子・刻み未満。numpy でセルの添字と RT0 の補間を束ねて、1 台で数時間の桁
  （**仮説**）。Modal の CPU にも分けられる（所有者の方針）。海岸の形は段ごとに違うので、着岸の判定は 151 段のうち 10 m ごとの
  16 段程度に絞る案【仮置】（場は 4 海面しかないので、今の弧と同じ割り当て）。日付変更線をまたぐ窓は今の `window_flow` が
  拒む（`ocean-currents` の次の段階の 3）。
- **到達年代に合わせる危険**：`λ_acc`、`g`、`α`、`K`、`T_s` は帯が広く、どれもサフルの到達を数千年動かしうる。**防ぎ方**：値と帯を
  実行の前にこの文書（か後継の設計の文書）にコミットし、`p_ij` の表は漂流ブイの統計で物理として検証し（§7）、考古の年代では
  検証しない。到達は P7-E の目安として報告するだけ。

### 6.2 案 (b)：漂流＋弱い漕ぎ

**式**：

```
dx_k = [ Q + α W + χ_k(t) v_p ĥ_k(x, t) ] dt + √(2K) dB_k
ĥ_k = (x_j − x_k) / |x_j − x_k|   （目標の陸のノード j へ向かう向き：測地線の向き）
χ_k(t) ∈ {0, 1}                   （漕ぐ・休む。漕ぐ割合 D）
```

- `v_p`：対水の漕ぐ速さ【仮置】、帯 {0.25, 0.5} m/s（主 0.25：Bird 2019 の「最小限の」進み。0.5：Bird 2019 の上の感度で、筏の
  実測 0.79–0.83 m/s の下。0 は案 (a)）。
- `D`：漕ぐ割合【仮置】、主 0.8（Kaifu 2025 の 45.2 h のうち約 8.6 h が漂流：派生 0.81）。休む時間の置き方（昼だけ漕ぐ、
  連続 `t_p` 時間漕いで `t_r` 休む）は【仮置】。
- 目標 `j`：**見える・知っている目標だけ**に向かう版と、全ての候補に向かう版。見えるかは ETOPO の地形で島どうしの見通しを
  計算する（Kealy et al. 2017, *Archaeol. Prospect.* 24:259–272、10.1002/arp.1570 の手法：書誌のみ。Bird 2018 は「岸近くの高所から
  見える」を論じた：要旨）。見通しの計算は追加の仕事で、最初の版では「全ての候補」の版だけにする案。
- 出航の月は選べる（意図した航海）：`p_ij^* = max_m p_ij(m)`（今の弧の「12 か月の最小の `T`」と同じ考え方：所有者の決定 3）。
  Bird 2019 の「最適の週」は月平均の場では表せない（§5.3）。
- **今の `voyage.py` の決定的な弧を `v` = 0.25 m/s で作る**のとの違い：決定的な弧は `|Q_⊥| > v` か `v_g ≤ 0` の区間があるとその
  向きを通さない。0.25 m/s では多くの海峡が「逆行不可」になるが、実際には流されながら斜めに渡れる（Kaifu 2025 の丸木舟も黒潮で
  北へ流されつつ東へ進んだ）。粒子の追跡なら流された分も数え、成功の確率と時間の分布が出る。
- **既にある近い版（新しい計算なし）**：今の弧の表は 0.5 m/s の列を持つ（`p7-land` §9.9：48 h・0.5 m/s ではサフルは −60 m 以下の
  6 段、沖縄は届かない、ティモールは 15 段）。これを主にする版は弧の表の選び方だけで作れる。ただし休み・流され・失敗は無いまま。

**モデルへの入れ方**：案 E の意図した航海（`a`、`π_i`）の行き先と成功の確率として。失敗は海での損失（`q_ret` の分は戻る）。

**要るもの**：(a) と同じ場と風。粒子は（出発、目標、月）ごとなので (a) より 1–2 桁多い（目標の数：候補の弧の数、段あたり 2–6 万本
の桁、`p7-land` §9.9）。目標を「今の 96 h の表の弧の行き先」に限れば同じ表の行に `p_ij` と時間を足す形になる。

**到達年代に合わせる危険**：(a) と同じ。加えて `v_p` と `D` の 2 つ。帯は文献の桁で固定し、帯の中の値を結果で選ばない。

### 6.3 案 (c)：今の漕ぐ舟の弧

- 今の表（`crossings-e611f45d90d4ba37cb1c`、`p7-land` §9.9）と `CrossingChoice`。対水 0.5・1.0・1.5 m/s、`T_max` 24・48・96 h。
- 文献の位置（§4）：**楽観の上界**。1.0 m/s は丸木舟の静かな水での実測（1.08）に合うが、休み・疲れ・流され・失敗が無く、全期間・
  全球で同じ。0.5 m/s は筏の実測（0.79–0.83）より遅いが、休みを含めた平均の進みの桁としては文献と食い違わない（推論）。
- **残し方の推奨**：上界の版として残す。案 E と組み合わせるなら、`p_ij = 1`（`T ≤ T_max` の弧）・`0`（それ以外）の特別な場合として
  同じ出来事の系に載せられる（成功の確率だけが違う）。
- 到達年代に合わせる危険：今と同じ（`v`、`T_max`、`r_sea` は既に固定済み、`p7-land` §9.7）。

### 6.4 案 (d)：時代で変わる技術

**式**（例）：推進の様式 `M(t)` ∈ {漂流, 弱い漕ぎ, 漕ぐ舟} を年 `t` の関数として切り替え、`p_ij(t) = p_ij^{M(t)}`。

**年代の証拠として使えるもの**（§2）：

| 年代 | 事柄 | 種類 |
|---|---|---|
| ≥51.2 ka | スラウェシに現生人類（洞窟画） | 島への到達の年代 |
| 65 ka か ≤50 ka | サフル | 島への到達の年代（両論） |
| 42 ka | ティモールの外洋魚と釣り針 | 海の技術（ただし島の上での証拠で、それ自体が到達の後） |
| 約 38 ka | 朝鮮海峡、神津島の黒曜石 | 到達の年代と、往復の証拠 |
| 35–30 ka | 琉球 | 到達の年代 |
| 8000–7500 cal BC | 東アジアの最古の丸木舟の遺物 | 舟の直接の証拠 |
| 約 5000 BP | 帆の最古の図像（エジプト） | 帆の直接の証拠 |

- **問題**：完新世より前の「技術の年代」は**全て島への到達の年代**そのもの（舟が無いので、到達から能力を推す）。それで切り替えの
  年を決めると、モデルの到達はその年の近くに来るように作られる。これは P7-E（サフル 47–65 ka など）に**合わせる**のと同じで、
  所有者の規則に反する（循環）。
- 到達と独立な年代は完新世の舟（丸木舟 ≥ 8000 cal BC）と帆（約 5000 BP）だけ。これで切り替えても P7-E の目安（ヨーロッパ・
  サフル・アメリカ）より後なので、更新世の到達には効かない（推論）。
- **代わりの形**（推奨しないが記録）：技術を内生にする（海岸で暮らす人口と時間で「知られている」状態が育つ、農耕の作物と同じ
  形、`p7-design` §7.2）。ただし速さの式と値の根拠が文献に無く、【仮置】ばかりになる。Kaifu 2020 の「漂流して戻った経験で海流の
  知識が貯まった」は推測（全文、著者も「We speculate」）。
- **推奨**：年代の切り替えは入れない。技術は全期間で一定とし、**(a)・(b)・(c) をアンサンブルの版の次元として並べ**、どの版でも
  到達の分布を報告する（どれが歴史に合うかで版を選ばない）。

## 7. 検証（到達年代を使わない）

- **漂流の物理の検証**（案 (a)・(b) の表を作ったら、実行の前に）：`α` = 0・`v_p` = 0 の粒子は抵抗体付きの漂流ブイと同じ量なので、
  漂流ブイの統計と比べられる。Kaifu 2020（全文）の台湾の東岸 10 km 以内からの出発で「黒潮（0.5 m/s 超）を横切る割合 4 %
  （5/114）、中・南琉球の 20 km 以内 3 %（3/114）、北琉球 7 %（8/114、14–20 日）」。月平均の場＋`K` でこの桁（例：倍率 3 以内
  【仮置】の許容、**実行の前に固定**）を出せるかを確かめる。`K` はこの検査で桁を確かめるが、**到達年代で選ばない**。NOAA GDP の
  データは今は取得できていない（ERDDAP に届かない、`ocean-currents` §5）ので、まずは Kaifu 2020 の数との比較。
- **漕ぐ場合**：Chang 2025 の模型（0.6–1.08 m/s で 3 日以内に与那国）と Kaifu 2025 の航跡（45.2 h）を、0 m の現代の場で台湾 →
  与那国の粒子が再現するか（`v_p` = 1.0 で）。これは `voyage.py` の検証で、P7 の値（`v_p` 0.25–0.5）の根拠ではない。
- 到達（P7-E）は目安として報告するだけ（`docs/evaluation-criteria.md`、`p7-design` §10）。版の間の違いは「推進の仮定がどれだけ効くか」
  の感度として読む。

## 8. 推奨と所有者に決めてほしいこと

### 8.1 推奨（理由つき）

1. **文献の読み**（§4.2）：「自力で漕ぐ舟」は、遺物の証拠は無いが、実験では可能で、琉球・サフルの到達は漂流だけでは説明しにくい
   というのが近年の多数の推論。ただしモデルの 1.0 m/s・休まず・全期間・全球は楽観の上端で、120–60 ka については分からない。
2. **最初にすること：案 E（拡散で漏らさない、出来事としての渡海と創始の生き残り）**。理由：今のモデルでは弧がつながっていれば
   拡散で渡れるので、推進の仮定（速さ・漂流）を変えても効きが小さい（§6.0、P7-3 の `r_sea` の感度）。文献の量（成功の確率、
   一度の人数、小集団の生き残り）を入れられるのはこの形だけ。
3. **次に：案 (a) と (b) を一つの粒子の追跡で作る**（`v_p` ∈ {0, 0.25, 0.5} m/s、`α` ∈ {0, 0.02, 0.04}）。理由：(a) は (b) の
   `v_p` = 0 で、コードは一つ。今の海流の場の RT0 の流れをそのまま使え、風は ERA5 の現代の気候値で足せる。Bird 2019 と同じ形の
   模型で、文献の数（漂流の割合、0.25 m/s の進み、4 日）と直接比べられる。
4. **(c) は上界の版として残す**（`p_ij` = 0/1 の特別な場合として案 E に載せる）。主の版をどれにするかは 3 の表を作ってから所有者が
   決める（結果の到達年代を見てではなく、§7 の物理の検証が通った版の中から、事前に決めた主で）。
5. **(d) の年代の切り替えは入れない**（§6.4：循環）。技術はアンサンブルの版の次元にする。
6. 新しい仕組みは全て既定で切の param・系で、既存の基準の実行はビット単位で同じに保つ。`data/cache/hyde35` と
   `PROCESSING_VERSION` には触れない。大きなデータ（ERA5、粒子の表）は `/Volumes/Transcend/eranshahr-data/` に置き、5 GB を超える
   取得の前に報告する。

### 8.2 所有者に決めてほしいこと

1. **文献の読み**（§4.2 の 1–5）をこの形で受け入れるか。特に「120–60 ka の現生人類の渡海能力は分からない」を、モデルの限界として
   記すか。
2. **主の推進の仮定**：(i) 今の 1.0 m/s のまま（上界）、(ii) 今の表の 0.5 m/s の列を主にする（新しい計算なし、`p7-land` §9.9 で
   サフル・沖縄への届き方が大きく変わる）、(iii) 案 (a)・(b) の確率の弧を作ってから決める（推奨）。
3. **案 E**（渡海を局所交換・移住から外し、出来事にする）を入れるか。入れるなら `g`（帯 5–50 人）、出航の率（`a`、`λ_acc`）、
   海での損失と戻る割合 `q_ret`、創始の規則（`1 − (d/b)^g` の確率か `N_q` = 20 人の閾値か）の帯を、この文書の【仮置】から選ぶ。
4. **風**：ERA5 の現代の気候値（1993–2016、u10・v10 の月平均と日々の分布）を取得してよいか（CDS のアカウントとライセンスの確認、
   月平均だけなら約 2.4 GB の見込み）。時代の風（PMIP4・HadCM3）は感度として後回しでよいか。
5. **漂流の値の帯**：`α` {0, 0.02, 0.04}、`T_s` 4 日（帯 2・7 日）、`r_land` {10, 20} km、`K`（§7 の検査で桁を確かめる）、
   `v_p` {0.25, 0.5} m/s、`D` 0.8。どれも【仮置】で、実行の前に固定する。
6. **技術の時代変化（案 (d)）**：入れない（推奨）か、完新世の舟の年代（≥ 8000 cal BC、帆 約 5000 BP）だけで切り替えるか。
7. **検証の規則**（§7）：漂流ブイの統計（Kaifu 2020 の 4 %・3 %・7 %）との比較の許容（例：倍率 3 以内）を実行の前に固定する
   ことと、到達年代を検証に使わないこと。
8. **作業の順**：案 E → (a)/(b) の表 → 版の比較（推奨）か、別の順か。案 E は P7-3 の試しの到達を大きく変えうる（拡散の前線が海を
   越えなくなる）ので、P7-3 の他の作業との順も決めてほしい。
9. 未読の文献（Norman 2018、Dennell 2014、Bednarik 1998・1999・2001 の本文、Laskaris 2011、Kaifu 2021 の数、沿岸警備隊の
   leeway の報告、PMIP4・HadCM3 の風の公開）をさらに読むか、今の読みで進めるか。

## 9. まとめ（区別）

- **証拠**（遺物・実験・観測）：更新世の舟の遺物は無い。陸続きにならなかった島への到達（スラウェシ ≥51.2 ka、サフル 65 ka か
  ≤50 ka、琉球 35–30 ka、神津島の黒曜石 約 38 ka）。旧石器型の丸木舟 1.08 m/s・45.2 h の渡り、竹の筏 0.79–0.83 m/s で失敗、葦の筏
  も不足（実験）。漂流ブイの黒潮の横断 4 %（観測）。重い漂流物の leeway 0.8–2 %（観測）。
- **推論**（文献の著者による）：琉球とサフルは意図した航海。創始は数百〜千人以上（または 10 人以下でも可：両論）。櫂で漕ぐ
  舟（帆は完新世）。
- **この文書の推論**：今のモデルの渡海は拡散で漏れるので、推進の仮定より先に出来事の形にすべき。(d) の年代の切り替えは到達年代
  への合わせと同じ。
- **【仮置】**：`g`、`a`、`λ_acc`、`q_ret`、`N_q`、`α`、`K`、`T_s`、`r_land`、`r_0`、`v_p`、`D`、`Δt`、着岸の段の間引き、検証の許容。
- **要確認**：Norman 2018・Dennell 2014・Bednarik の実験の本文、地中海の年代の数、葦の筏の速さ、救命筏の leeway の係数、
  ERA5 のライセンスと配布の大きさ、PMIP4・HadCM3・TraCE の風の公開、出航のノードの数、粒子の追跡の計算時間。

## 参考文献（この文書で使ったもの、DOI は全て Crossref で確認）

- Allen, J., & O'Connell, J. F. (2020). A different paradigm for the initial colonisation of Sahul. *Archaeology in Oceania*,
  55, 1–14. https://doi.org/10.1002/arco.5207 — 要旨。
- Anderson, A. (2018). Ecological contingency accounts for earliest seagoing in the western Pacific Ocean. *Journal of Island and
  Coastal Archaeology*, 13, 224–234. https://doi.org/10.1080/15564894.2016.1277286 — 要旨。
- Avis, C., Montenegro, Á., & Weaver, A. (2007). The discovery of Western Oceania: a new perspective. *Journal of Island and
  Coastal Archaeology*, 2, 197–209. https://doi.org/10.1080/15564890701518557 — 要旨。
- Balme, J. (2013). Of boats and string: the maritime colonisation of Australia. *Quaternary International*, 285, 68–75.
  https://doi.org/10.1016/j.quaint.2011.02.029 — 書誌のみ。
- Bednarik, R. G. (1998). An experiment in Pleistocene seafaring. *International Journal of Nautical Archaeology*, 27, 139–149.
  https://doi.org/10.1111/j.1095-9270.1998.tb00797.x — 書誌のみ。
- Bednarik, R. G., Hobman, B., & Rogers, P. (1999). Nale Tasih 2: journey of a Middle Palaeolithic raft. *International Journal of Nautical
  Archaeology*, 28, 25–33. https://doi.org/10.1111/j.1095-9270.1999.tb00819.x — 書誌のみ（内容は Kaifu 2019 から二次）。
- Bednarik, R. G. (2001). Replicating the first known sea travel by humans: the Lower Pleistocene crossing of Lombok Strait.
  *Human Evolution*, 16, 229–242. https://doi.org/10.1007/BF02437414 — 書誌のみ。
- Bednarik, R. G. (2003). Seafaring in the Pleistocene. *Cambridge Archaeological Journal*, 13, 41–66.
  https://doi.org/10.1017/S0959774303000039 — 要旨。
- Beyer, R. M., Krapp, M., & Manica, A. (2020). High-resolution terrestrial climate, bioclimate and vegetation for the last
  120,000 years. *Scientific Data*, 7, 236. https://doi.org/10.1038/s41597-020-0552-1 — 要旨。
- Bird, M. I., et al. (2018). Palaeogeography and voyage modeling indicates early human colonization of Australia was likely from
  Timor-Roti. *Quaternary Science Reviews*, 191, 431–439. https://doi.org/10.1016/j.quascirev.2018.04.027 — 要旨。
- Bird, M. I., et al. (2019). Early human settlement of Sahul was not an accident. *Scientific Reports*, 9, 8220.
  https://doi.org/10.1038/s41598-019-42946-9 — 全文。
- Bradshaw, C. J. A., et al. (2019). Minimum founding populations for the first peopling of Sahul. *Nature Ecology & Evolution*,
  3, 1057–1063. https://doi.org/10.1038/s41559-019-0902-6 — 全文（受理稿、JCU ResearchOnline）。
- Bradshaw, C. J. A., et al. (2021). Stochastic models support rapid peopling of Late Pleistocene Sahul. *Nature Communications*,
  12, 2440. https://doi.org/10.1038/s41467-021-21551-3 — 要旨。
- Breivik, Ø., Allen, A. A., Maisondieu, C., & Roth, J. C. (2011). Wind-induced drift of objects at sea: the leeway field method.
  *Applied Ocean Research*, 33, 100–109. https://doi.org/10.1016/j.apor.2011.01.005 — 全文（arXiv:1111.0750）。
- Breivik, Ø., & Allen, A. A. (2008). An operational search and rescue model for the Norwegian Sea and the North Sea. *Journal of
  Marine Systems*, 69, 99–113. https://doi.org/10.1016/j.jmarsys.2007.02.010 — 書誌のみ（leeway を粒子の模型に入れる例）。
- Broodbank, C. (2006). The origins and early development of Mediterranean maritime activity. *Journal of Mediterranean
  Archaeology*, 19, 199–230. https://doi.org/10.1558/jmea.2006.v19i2.199 — 要旨（Crossref の発行年は 2007）。
- Brumm, A., et al. (2010). Hominins on Flores, Indonesia, by one million years ago. *Nature*, 464, 748–752.
  https://doi.org/10.1038/nature08844 — 書誌のみ。
- Callaghan, R. T. (2003). Prehistoric trade between Ecuador and West Mexico: a computer simulation of coastal voyages.
  *Antiquity*, 77, 796–804. https://doi.org/10.1017/S0003598X00061731 — 要旨。
- Carlton, J. T., et al. (2017). Tsunami-driven rafting: transoceanic species dispersal and implications for marine biogeography.
  *Science*, 357, 1402–1406. https://doi.org/10.1126/science.aao1498 — 要旨。
- Censky, E. J., Hodge, K., & Dudley, J. (1998). Over-water dispersal of lizards due to hurricanes. *Nature*, 395, 556.
  https://doi.org/10.1038/26886 — 書誌のみ。
- Chang, Y.-L., et al. (2025). Traversing the Kuroshio: Paleolithic migration across one of the world's strongest ocean currents.
  *Science Advances*, 11, eadv5508. https://doi.org/10.1126/sciadv.adv5508 — 全文（`p7-land` §9.8）。
- Clarkson, C., et al. (2017). Human occupation of northern Australia by 65,000 years ago. *Nature*, 547, 306–310.
  https://doi.org/10.1038/nature22968 — 書誌のみ（値は Bradshaw 2019 から二次）。
- Davidson, I., & Noble, W. (1992). Why the first colonisation of the Australian region is the earliest evidence of modern human
  behaviour. *Archaeology in Oceania*, 27, 135–142. https://doi.org/10.1002/j.1834-4453.1992.tb00297.x — 書誌のみ。
- Delandmeter, P., & van Sebille, E. (2019). The Parcels v2.0 Lagrangian framework: new field interpolation schemes.
  *Geoscientific Model Development*, 12, 3571–3584. https://doi.org/10.5194/gmd-12-3571-2019 — 書誌のみ（粒子の追跡の道具の候補。
  ただし今の RT0 の流れをそのまま使うなら自前の追跡で足りる見込み）。
- Dennell, R. W., Louys, J., O'Regan, H. J., & Wilkinson, D. M. (2014). The origins and persistence of *Homo floresiensis* on
  Flores: biogeographical and ecological perspectives. *Quaternary Science Reviews*, 96, 98–107.
  https://doi.org/10.1016/j.quascirev.2013.06.031 — 書誌のみ。
- Erlandson, J. M., et al. (2007). The kelp highway hypothesis: marine ecology, the coastal migration theory, and the peopling of
  the Americas. *Journal of Island and Coastal Archaeology*, 2, 161–174. https://doi.org/10.1080/15564890701628612 — 要旨。
- Ferentinos, G., Gkioni, M., Geraga, M., & Papatheodorou, G. (2012). Early seafaring activity in the southern Ionian Islands,
  Mediterranean Sea. *Journal of Archaeological Science*, 39, 2167–2176. https://doi.org/10.1016/j.jas.2012.01.032 — 書誌のみ。
- Fujita, M., et al. (2016). Advanced maritime adaptation in the western Pacific coastal region extends back to 35,000–30,000 years
  before present. *PNAS*, 113, 11184–11189. https://doi.org/10.1073/pnas.1607857113 — 要旨。
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146,
  1999–2049. https://doi.org/10.1002/qj.3803 — 要旨。
- Howitt-Marshall, D., & Runnels, C. (2016). Middle Pleistocene sea-crossings in the eastern Mediterranean? *Journal of
  Anthropological Archaeology*, 42, 140–153. https://doi.org/10.1016/j.jaa.2016.04.005 — 書誌のみ。
- Ihara, Y., Ikeya, K., Nobayashi, A., & Kaifu, Y. (2020). A demographic test of accidental versus intentional island
  colonization by Pleistocene humans. *Journal of Human Evolution*, 145, 102839. https://doi.org/10.1016/j.jhevol.2020.102839 —
  要旨。
- Ingicco, T., et al. (2018). Earliest known hominin activity in the Philippines by 709 thousand years ago. *Nature*, 557,
  233–237. https://doi.org/10.1038/s41586-018-0072-8 — 書誌のみ。
- Kageyama, M., et al. (2021). The PMIP4 Last Glacial Maximum experiments: preliminary results and comparison with the PMIP3
  simulations. *Climate of the Past*, 17, 1065–1089. https://doi.org/10.5194/cp-17-1065-2021 — 要旨。
- Kaifu, Y., et al. (2019). Palaeolithic seafaring in East Asia: testing the bamboo raft hypothesis. *Antiquity*, 93, 1424–1441.
  https://doi.org/10.15184/aqy.2019.90 — 全文。
- Kaifu, Y., et al. (2020). Palaeolithic voyage for invisible islands beyond the horizon. *Scientific Reports*, 10, 19785.
  https://doi.org/10.1038/s41598-020-76831-7 — 全文。
- Kaifu, Y., Ishikawa, J., Muramatsu, M., Kokubugata, G., & Goto, A. (2021). Establishing the efficacy of reed-bundle rafts in the
  Paleolithic colonization of the Ryukyu Islands. *Journal of Island and Coastal Archaeology*, 17, 571–584.
  https://doi.org/10.1080/15564894.2021.1872120 — 要旨。
- Kaifu, Y., et al. (2025). Paleolithic seafaring in East Asia: an experimental test of the dugout canoe hypothesis. *Science
  Advances*, 11, eadv5507. https://doi.org/10.1126/sciadv.adv5507 — 全文（PMC12189942）。
- Kealy, S., Louys, J., & O'Connor, S. (2017). Reconstructing palaeogeography and inter-island visibility in the Wallacean
  Archipelago during the likely period of Sahul colonization, 65–45 000 years ago. *Archaeological Prospection*, 24, 259–272.
  https://doi.org/10.1002/arp.1570 — 書誌のみ。
- Kealy, S., Louys, J., & O'Connor, S. (2018). Least-cost pathway models indicate northern human dispersal from Sunda to Sahul.
  *Journal of Human Evolution*, 125, 59–70. https://doi.org/10.1016/j.jhevol.2018.10.003 — 要旨。
- Krapp, M., Beyer, R. M., Edmundson, S. L., Valdes, P. J., & Manica, A. (2021). A statistics-based reconstruction of
  high-resolution global terrestrial climate for the last 800,000 years. *Scientific Data*, 8, 228.
  https://doi.org/10.1038/s41597-021-01009-3 — 要旨（風は含まない：変数は気温・降水・雲量・bioclim）。
- Laskaris, N., et al. (2011). Late Pleistocene/Early Holocene seafaring in the Aegean: new obsidian hydration dates with the
  SIMS-SS method. *Journal of Archaeological Science*, 38, 2475–2479. https://doi.org/10.1016/j.jas.2011.05.019 — 書誌のみ。
- Leppard, T. P., & Runnels, C. (2017). Maritime hominin dispersals in the Pleistocene: advancing the debate. *Antiquity*, 91,
  510–519. https://doi.org/10.15184/aqy.2017.16 — 要旨。
- Liu, Z., et al. (2009). Transient simulation of last deglaciation with a new mechanism for Bølling-Allerød warming. *Science*,
  325, 310–314. https://doi.org/10.1126/science.1171041 — 書誌のみ（TraCE-21ka）。
- Montenegro, Á., Avis, C., & Weaver, A. (2008). Modeling the prehistoric arrival of the sweet potato in Polynesia. *Journal of
  Archaeological Science*, 35, 355–367. https://doi.org/10.1016/j.jas.2007.04.004 — 書誌のみ。
- Montenegro, Á., Callaghan, R. T., & Fitzpatrick, S. M. (2016). Using seafaring simulations and shortest-hop trajectories to
  model the prehistoric colonization of Remote Oceania. *PNAS*, 113, 12685–12690. https://doi.org/10.1073/pnas.1612426113 — 全文
  （PMC5111695）。
- Norman, K., et al. (2018). An early colonisation pathway into northwest Australia 70–60,000 years ago. *Quaternary Science
  Reviews*, 180, 229–239. https://doi.org/10.1016/j.quascirev.2017.11.023 — 書誌のみ。
- O'Connell, J. F., et al. (2018). When did *Homo sapiens* first reach Southeast Asia and Sahul? *PNAS*, 115, 8482–8490.
  https://doi.org/10.1073/pnas.1808385115 — 要旨。
- O'Connor, S., Ono, R., & Clarkson, C. (2011). Pelagic fishing at 42,000 years before the present and the maritime skills of
  modern humans. *Science*, 334, 1117–1121. https://doi.org/10.1126/science.1207703 — 要旨。
- Oktaviana, A. A., et al. (2024). Narrative cave art in Indonesia by 51,200 years ago. *Nature*, 631, 814–818.
  https://doi.org/10.1038/s41586-024-07541-7 — 要旨。
- Simmons, A. (2012). Mediterranean island voyages. *Science*, 338, 895–897. https://doi.org/10.1126/science.1228880 — 要旨。
- Singarayer, J. S., & Valdes, P. J. (2010). High-latitude climate sensitivity to ice-sheet forcing over the last 120 kyr.
  *Quaternary Science Reviews*, 29, 43–55. https://doi.org/10.1016/j.quascirev.2009.10.011 — 書誌のみ。
- Strasser, T. F., et al. (2010). Stone Age seafaring in the Mediterranean: evidence from the Plakias region for Lower
  Palaeolithic and Mesolithic habitation of Crete. *Hesperia*, 79, 145–190. https://doi.org/10.2972/hesp.79.2.145 — 要旨。
- van den Bergh, G. D., et al. (2016). Earliest hominin occupation of Sulawesi, Indonesia. *Nature*, 529, 208–211.
  https://doi.org/10.1038/nature16448 — 書誌のみ。
- van Sebille, E., et al. (2018). Lagrangian ocean analysis: fundamentals and practices. *Ocean Modelling*, 121, 49–75.
  https://doi.org/10.1016/j.ocemod.2017.11.008 — 書誌のみ（粒子の追跡の方法の総説）。
- 引用のみ・DOI なし（**要確認**）：Ikeya 2015（Kaifu et al. eds., *Emergence and Diversity of Modern Human Behavior in
  Paleolithic Asia*, Texas A&M Univ. Press, 345–361 の章と見られる）、Xu, Amin & Santee 2008（USARIEM T08-05）、Allen & Plourde 1999（USCG の
  leeway の報告）。

## 10. 事前登録（2026-12-18、実装の実行の前にコミット）

所有者の決定（2026-12-18、渡海の文献の調査の後）：§8.2 の推奨をすべて採用。案 E を入れ、人数・出航の率・海で戻る割合・創始の
規則の帯、漂流の値の帯、漂流ブイとの比較の許容を**実行の前に**文献から決めて固定する。ERA5 の取得を承認（Copernicus のデータは
利用制限が実質無いものとして扱い、出典を明記）。技術の時代変化は入れず、今の舟の弧は上限の版として残す。

この節の値は**結果を見て変えない**。到達年代は目標ではなく、どの値も到達年代を見て選んでいない。値の印：**支持**＝文献の値を
そのまま使う、**桁**＝文献が範囲（上下の界）を与え、その中から置く、【仮置】＝文献の裏付けが無い。DOI は全て Crossref
（ERA5 のデータセットは DataCite）で著者・年・題・誌を確かめた（2026-12-18）。読んだ範囲は §0 の凡例と同じ。

### 10.1 案 E：出来事としての渡海（`SeaVoyages`、既定は切）

**形**：渡海の弧のうち**違う陸の成分を結ぶもの**を経路グラフ（局所交換と移住）から外す。同じ成分の中の弧（湾を横切る弧）は
今のまま残す（拡散で海を越える漏れにはならない）。渡海は年ごとの離散の出来事：

1. 出航：海岸のノード `i`（違う成分への候補の行き先を持ち、人口 `N_i ≥ g`）から年に `A_i ~ Poisson(r × N_i / N_ref)` 回。
2. 行き先：候補（その段の弧の表で `i` から違う成分へ向かう行）から**一様に**一つ選ぶ【仮置】（知っている・見える行き先だけに
   向かう版は作らない：§6.2）。月は意図した航海なので、行き先 `j` に着く確率の最も高い月（同値は早い月）。
3. 結果：漂流の表（§10.2）では、その（`i`、`j`、月）の粒子の着岸の分布から一つ引く：違う成分の陸のノード `k` に着く（到着）、
   出発の成分の陸に着く（戻る）、`T_s` 以内にどこにも着かない（海で失われる、全員死ぬ）。今の舟の弧（上限の版 (c)）では、
   上限の内側の弧は確率 1 で `j` に着く。
4. 創始：着いた先の成分の人口が 1 人未満なら「空」で、創始の規則で生き残りを決める。空でなければそのまま加わる。
5. 乱数：年ごとの鍵の付いた流れ（`ctx.substream(年)`）、出航のノードの番号の順。切のときは何も引かない。

| 値 | 主 | 帯 | 印 | 根拠（読んだ範囲） |
|---|---|---|---|---|
| 一航海の人数 `g` | 10 人 | 5、50 人 | 桁 | Ihara et al. 2020（10.1016/j.jhevol.2020.102839、要旨）：「ten or fewer unrelated young men and women can be successful within the feasible range of fertility and mortality levels」。Bird et al. 2019（10.1038/s41598-019-42946-9、全文）：流される集団を「10 to 100 individuals」の大人で探った。Kaifu et al. 2025（10.1126/sciadv.adv5507、全文）：丸木舟 1 艘に 5 人（2 艘で 10 人）。Kaifu 2020（全文）：移住は世帯の単位で、2 つ以上の家族 |
| 出航の率 `r` | 0.05 /年 | 0.01、0.25 /年 | 【仮置】（帯は Bird 2019 が**探った範囲**） | Bird 2019（全文）：「randomly washed off at the probabilities from 0.01 to 0.25 (1 in 100 years to 1 in 4 years)」。これは偶然の漂流の、一つの出発の集団あたりの率で、意図した航海の率の測定ではない。単位も違う（モデルは `N_ref` 人あたり） |
| 率の人数の単位 `N_ref` | 1,000 人 | — | 【仮置】 | 出典なし（ノード 1 つの狩猟採集の人口の桁：数百〜数千人） |
| 海で戻る割合 | 自由な値は**置かない** | — | 物理から | 漂流の表で、出発の成分の陸に `T_s` 以内に着いた粒子の割合がそのまま戻る割合。`T_s` 以内にどこにも着かなければ全員死ぬ（Bird 2019：「beyond 3–4 days without access to water … the chances of survival diminish rapidly」、全文）。上限の版 (c) は失敗が無い |
| 創始の規則（主） | 分岐過程：`P_est = 1 − (d/b)^g` | — | 支持（式）・モデルの値 | 線形の出生・死亡の過程が `g` 人から始まって最終的に絶える確率は `(d/b)^g`（Kendall 1948, *Ann. Math. Stat.* 19:1–15、10.1214/aoms/1177730285、要旨：「an expression for the probability of the ultimate extinction of the population」）。`b`、`d` は**モデル自身の**人口動態の率を、空の土地（食料が飽和、`φ = φ_sat` = 1.5）で：`b = 0.04 × 1.5^0.3` = 0.0451、`d = 0.04 × 1.5^−0.5` = 0.0327、`d/b` = 0.724（`DemographyParams` の既定）。`g` = 10 で `P_est` = 0.960、5 で 0.801、50 で 1.000（派生）。決定的な人口の式が持たない「少人数の偶然の絶滅」を着いた時に一度だけ引く |
| 創始の規則（帯） | 閾値：その年にその空の成分に着いた人の合計が `N_q` = 20 人未満なら全員絶える | — | 支持（Bird 2019 の値） | Bird 2019（全文）：「a quasi-extinction threshold … to 10 females (i.e., 20 individuals total in the population assuming equal sex ratios)」。`g` = 10 では同じ年に 2 組が着かないと創始しない（Kaifu 2020 の「2 つ以上の家族がほぼ同時に」と同じ形） |
| 「空」の判定 | 成分の人口 < 1 人 | — | 【仮置】 | 出典なし。案 E では海の向こうに小さな人数が漏れないので、空の成分の人口はちょうど 0 になる（試験で確かめる） |
| 偶然の漂流（`λ_acc`） | 0（入れない） | 0.01 /年・1,000 人（版） | 【仮置】 | 帯は Bird 2019 の範囲の下端。版では行き先を一様に、月を一様に選び、`v_p` = 0 の表を使う |

**試験**（実装の性質として確かめる）：人の保存（後 = 前 − 海で失われた人 − 創始に失敗した人、丸めの誤差まで）、決定性（同じ
シードで同じ結果、他の系の乱数に依らない）、海の向こうへの小さな人数の漏れが無いこと（局所交換・移住の後も、違う成分の空の
ノードはちょうど 0）、規則の下の創始の失敗（閾値の規則で `N_q` 未満は絶える、分岐の規則で確率が式どおり）。切のときはビット単位で
同じ（`P7Options` の既定は切、既存の系の並びも同じ）。

### 10.2 漂流の追跡（案 (a)・(b)）

**式**（§6.1–6.2）：`dx = [Q + αW + χ v_p ĥ] dt + √(2K) dB`。

| 値 | 主 | 帯（表を作る格子） | 印 | 根拠（読んだ範囲） |
|---|---|---|---|---|
| 海流 `Q` | 時代の月別の場（ℓ = 200 km）、段の最も近い 4 海面（0・−50・−100・−120 m）の 15′ のセル値（支配的な成分の補正済みの流れ）をセルの中心の間で双一次に補間（値の無いセルは除いて重みを正規化） | — | 実装の決定 | 今の弧と同じ場（`sealevel/currents.py`）。細格子の RT0 の流れは全球の粒子には重すぎる |
| 風圧流 `α` | 所有者が表を見て決める（推奨 0.02） | 0、0.02、0.04 | 桁 | Breivik et al. 2011（10.1016/j.apor.2011.01.005、全文 arXiv:1111.0750）：「The shipping container drifted at approximately 1.4% of the 10-m wind speed while the oil drum drifted at 0.8% and the mine at 2%」。Bird 2019（全文）：「We assumed windage to be 4% of wind speed at 10 m above the sea surface, appropriate for a raft or canoe」（仮定） |
| 風 `W` | ERA5 の 10 m の風の月平均の気候値（1993–2016、GLORYS と同じ期間）、月の中は一定 | — | 実装の決定 | Hersbach et al. 2020（10.1002/qj.3803、要旨）。データは C3S「ERA5 monthly averaged data on single levels from 1940 to present」（10.24381/cds.f17050d7、DataCite）。leeway は風に線形なので、月平均の漂流は `α × 月平均の風` で表せる（日々の変動は `K` へ） |
| 拡散 `K` | 5,000 m²/s | 0（診断）、2,000、15,000 m²/s | 桁 | Oh, Zhurbas & Park 2000（*JGR Oceans* 105:6483–6492、10.1029/2000JC900002、要旨）：漂流ブイ（WOCE/TOGA SVP、1991–1997）から、日本海で「(1.7–5.2)×10^7 cm2 s−1」、北西太平洋で「(2.3–15.1)×10^7 cm2 s−1」（= 1.7–15.1 × 10³ m²/s）、時間の尺度 0.7–3.7 日。主は範囲の幾何の中ほど（√(1,700 × 15,100) ≈ 5,070）、帯は範囲の両端の丸め。Zhurbas & Oh 2004（10.1029/2003JC002241、要旨）は数を要旨に書かない |
| 漕ぐ速さ `v_p` | 所有者が表を見て決める | 0、0.25、0.5 m/s | 桁 | Bird 2019（全文）：「0.5 knots (0.25 m/s) of headway in a specified direction」。上の帯 0.5 は筏の実測 0.79–0.83 m/s（Kaifu 2019、全文）の下 |
| 漕ぐ割合 `D` | 0.8（24 時間の周期の最初の 19.2 時間を漕ぎ、残りを休む） | — | 桁（周期の形は【仮置】） | Kaifu 2025（全文）：45 h 10 min のうち約 8.6 h が漂流（派生 0.81） |
| 向き `ĥ` | 毎刻、粒子から目標のノードへの大円の初めの向き（流れに対して向首角を取らない） | — | 【仮置】 | 出典なし |
| 生存時間 `T_s` | 4 日 | 2、7 日 | 支持 | Bird 2019（全文）：「We used a 4-day drift duration … beyond 3–4 days without access to water … the chances of survival diminish rapidly」、意図の場合は「2- to 5-day transits」、最適は 2–7 日。粒子は 7 日まで追い、着岸の時刻を残して `T_s` を使うときに切る |
| 出航の点 | 線 `i → j`（ノードの中心の大円）の最初の水の点から 5 km 沖（最初の水の区間が 10 km より短ければその中点） | — | 桁 | Bird 2019（全文）：「within 10 km of the specified starting location」。Kaifu 2020（全文）：「within 10 km from the east coasts of Taiwan」 |
| 粒子の数 `N_p` | 100（出発・目標・月ごと） | — | 支持 | Bird 2019（全文）：「we released 100 'vessels'」 |
| 着岸 | 刻みの中点か終点が段の 60″ の表の陸のセル（外洋でも切り離された海でもない）に入った最初の時。その点に最も近い陸のノード（段の陸の割合 > 0）に着いたとする | — | 【仮置】 | `r_land`（10・20 km）は着岸には使わない（距離の変換が要る）。20 km は漂流ブイとの比較（§10.3）でだけ使う |
| 時間の刻み `Δt` | 1 時間 | — | 【仮置】 | 1 m/s で 3.6 km、15′ のセル（約 28 km）より短い。60″ の陸（約 1.85 km）は中点と終点で調べる |
| 出発と目標の組 | その段の渡海の弧の表（`crossings-e611f45d90d4ba37cb1c`、水の長さ ≤ 650 km の候補の線）のうち、違う陸の成分を結ぶ有向の組 | — | 実装の決定 | 修正の段が弧を作り直したら同じ手順で作り直す |
| 段 | まず 0・−50・−100・−120 m（場のある 4 海面）。時間と大きさを測ってから残りを決める（50 GB を超える前に報告） | — | 計画 | — |

`α`、`v_p` の主は所有者が表と §10.3 の検証を見て決める（推奨と所有者の決定、§8.2 の 2）。**到達年代では選ばない**。

### 10.3 漂流ブイとの比較（物理の検証、到達年代を使わない）

- **観測**（Kaifu et al. 2020, *Sci. Rep.* 10:19785、10.1038/s41598-020-76831-7、全文）：台湾の東岸 10 km 以内から出た SVP 漂流ブイ
  （抵抗体の中心 15 m）122 本、1989–2017、航跡 3–20 日。「114 were transported northward by the Kuroshio (here defined as the
  surface stream faster than 0.5 m/s)」。そのうち黒潮を横切って沖側へ 5 本（**4.4 %**）、中・南琉球の島の 20 km 以内へ 3 本
  （**2.6 %**）、北琉球の島に 14–20 日で近づいた 8 本（**7.0 %**）。
- **モデル**：0 m の時代の場（今の海岸、ℓ = 200 km）、`α` = 0（抵抗体付きのブイは風を受けにくく、15.81 m の層の流れはその深さ）、
  `v_p` = 0、`K` ∈ {0, 2,000, 5,000, 15,000} m²/s。出発は 60″ の表の 0 m の水のセルのうち台湾の陸のセルから 10 km 以内で、台湾の
  中心（120.97°E）より東のもの。12 か月それぞれ 500 粒子（出発のセルから一様に）、20 日。着岸した粒子はその点で止まる（ブイも
  岸に打ち上げられる）。
- **量の定義**（Kaifu 2020 は「横切る」の線を書いていないので、ここで置く操作的な定義【仮置】）：
  - 「黒潮に運ばれた」：20 日のうちに、位置の流れの速さ（月の場）が 0.5 m/s を超えた粒子。分母はこれ。
  - 「横切った」：黒潮に運ばれた後に、黒潮の沖側に出た粒子。沖側＝その月の場で、粒子の緯度の 15′ の行の中の 0.5 m/s を超える
    セル（箱 119–135°E、20–35°N の中）の最も東の端より、さらに 1 セル（15′）以上東。
  - 「中・南琉球の 20 km 以内」：箱 122.5–125.6°E・23.8–25.1°N（八重山・宮古）と 126.4–129.9°E・25.7–28.6°N（沖縄・奄美）の中の
    陸のセル（0 m の表）から 20 km 以内に 20 日以内に入った粒子。
  - 「北琉球」：箱 128.8–131.4°E・28.7–31.0°N（トカラ・大隅）の陸のセルから 20 km 以内に 20 日以内に入った粒子（Kaifu 2020 は
    14–20 日と書くが閾値の距離を書いていないので、同じ 20 km）。箱の境は Kaifu 2020 の図 1 の地域分けに合わせた私の読み（**要確認**）。
- **許容**：三つの割合がどれも観測の **1/3 倍から 3 倍**の中（4.4 % → 1.5–13.2 %、2.6 % → 0.9–7.9 %、7.0 % → 2.3–21.1 %）なら
  その `K` は「合う」。主の `K` = 5,000 が合わなければ、そう報告し、`K` を黙って替えない（所有者が決める）。観測の割合そのものも
  少数の数（5/114 など）で幅が大きいことを併記する。
- **注意（仮説）**：`K` を一定の乱歩で入れると、ラグランジュの時間の尺度（0.7–3.7 日、Oh 2000）より短い時間では広がりを
  過大に見積もる（実際の広がりは最初は時間の二乗で育つ）。

### 10.4 ERA5

C3S の Climate Data Store の API（`cdsapi`）で「reanalysis-era5-single-levels-monthly-means」、`monthly_averaged_reanalysis`、
変数 `10m_u_component_of_wind`・`10m_v_component_of_wind`、1993–2016 の 288 か月、全球 0.25°（大きさの見込み：1440 × 721 × 2 変数
× 288 か月、netCDF の 2 バイトの整数で約 1.2 GB：派生）。置き場は `/Volumes/Transcend/eranshahr-data/raw/era5/`（`data/raw/era5`
から symlink）。月ごとに 24 年の平均を取り 12 か月の気候値にする。出典の表記：「Contains modified Copernicus Climate Change Service
information [1993–2016]」、Hersbach et al. 2020、データセットの DOI 10.24381/cds.f17050d7。API の鍵（`~/.cdsapirc`）は所有者が作る。
無ければ `α` = 0 と合成の風で追跡を作り、取得の手順を用意して報告する。鍵は表示も保存もしない。

## 11. 実装と結果（2026-12-18、ブランチ `p7-sea`）

§10 の事前登録（コミット b2143e9）の後に実装し、値はその後一つも変えていない。到達年代は見ていない（P7 の実行はしていない）。

### 11.1 事実（文献・データから、この段で新しく読んだもの）

- Kaifu 2020 の「黒潮を横切った」には操作的な定義（線・軸）が無い（全文：「Five drifters traversed the Kuroshio to reach
  its offshore side」）。「運ばれた」の定義は「the surface stream faster than 0.5 m/s」。北琉球への「近づいた」の距離の閾値も
  書いていない。地域（南・中・北琉球）は図 1 で分けるだけで、島の一覧は本文に無い（**要確認**のまま、§10.3 の箱は私の読み）。
  図 2 の説明は 137 本、本文は 138 本（論文の中の食い違い）。
- Bird 2019（全文）の人口の模型は「no mortality during the voyage」を仮定し、女性だけの Leslie 行列。
- 今の時代の場（0 m、ℓ = 200 km、15′ のセル値）の黒潮は、台湾の東（22.6–24.6°N）で 1 月に最大 0.54–0.70 m/s、7 月に 0.86–1.03 m/s、
  0.5 m/s を超える幅は 0.25–1°（観測事実、`scripts/p7_sea.py` の場から読んだ）。24 年の月平均なので、蛇行と渦で弱まり狭まった流れ
  （ブイが見る瞬間の流れより弱い：仮説）。
- ERA5 の月平均 10 m 風（`reanalysis-era5-single-levels-monthly-means`、1993–2016、0.25°、721 × 1440、緯度は北から、経度は 0 から）
  を所有者の鍵で取得した（24 ファイル、1.0 GB、`/Volumes/Transcend/eranshahr-data/raw/era5/`、`data/raw/era5` はそこへの
  リンク、鍵の中身は読んでいない）。12 か月の気候値の全球の平均の風速は 3.53 m/s。

### 11.2 実装の性質

**案 E**（`src/eranshahr/sealevel/voyages.py`、`scenarios/p7.py` の `P7Options.voyages`、既定 `None` で切）：
- `VoyageCrossings`：`SeaCrossings` の経路から、違う陸の成分を結ぶ渡海の弧だけを外す（同じ成分の中の弧は残す）。局所交換・移住は
  成分の間で道が無いので、海の向こうに人を置かない。
- `SeaVoyages`（移住の後、到達の記録の前）：§10.1 のとおり。出航は Poisson、行き先は一様、結果は表から一つ引く、創始は分岐過程
  （`1 − (d/b)^g`、`b`・`d` はシナリオの `DemographyParams` の `φ_sat` での率）か閾値（`N_q` = 20）。乱数は年ごとの鍵の付いた流れ
  （`ctx.substream(年)`）で、出航のノードの番号の順。表 `sea_voyages`（出航・送った人・失われた人・戻った人・着いた人・加わった人・
  創始の人・創始した成分の数・創始に失敗した人）と事象 `sea_founding`。
- 結果の表は二つ：`ArcOutcomes`（上限の版 (c)：シナリオの渡海の弧のうち上限の内側で違う成分へ向かうものが確率 1 で着く）と
  `DriftOutcomes`（漂流の表、最も近い計算済みの段、最も良い月、`T_s` 以内の着岸の分布）。
- 実データでの候補の数（観測事実）：P7-3 が今読む `G_max` の表では 0・−50・−100・−120 m で違う成分への弧が 4,337・4,279・3,155・
  2,767 本（出発のノード 2,132・2,060・1,536・1,429）、時間の表（1.0 m/s・48 h）では 11,593・10,817・8,306・7,741 本。
- 着いた先のノードに住める陸が無い（表の段が違う）ときは失われたとする。海面の系の移し替え（沈んだノードの人を最も近い陸へ）は
  今のまま成分を越えうる（本物の人の移動で、小さな漏れではない）。

**漂流の追跡**（`src/eranshahr/ocean/drift.py`）：§10.2 の式を Euler–Maruyama（1 時間）で、変位を大円の一歩として進める。着岸は
刻みの中点と終点で 60″ の表の陸を調べる。乱数はタスク（出発・目標・月の 100 粒子）ごとの流れから全ての刻みの分を一度に引くので、
結果は束ね方に依らない（試験）。海流は `GridField`（15′ のセルの中心の間の双一次、値の無いセルを除いて正規化）、水は
`MaskGrid`（60″）。

**漂流の表**（`src/eranshahr/sealevel/drift_arcs.py`、`scripts/p7_sea.py`）：段ごとの 60″ の水の面（外洋＋切り離された海、表と同じ
規則、1 枚 29 MB）、出発と目標の組（時間の表 `crossings-e611f45d90d4ba37cb1c` の、違う成分を結ぶ有向の組：0・−50・−100・−120 m で
51,380・43,806・33,785・32,641 組）、出航の点（§10.2）、7 日まで追って 2・4・7 日以内の着岸を数える。行は（組・月・着いたノード）。

**ERA5**（`src/eranshahr/data/sources/era5.py`、`scripts/era5_winds.py`）：年ごとの 24 ファイルの取得（`uv run --with cdsapi`、鍵が無ければ
止まる、5 GB の見込み（上限 2.39 GB）を超えれば止まる、途中のファイルは `.part`）、12 か月の気候値、`GridField` の枠（中心が格子点）、出典の表記。`scripts/p7_sea.py table --alpha`
は気候値が無ければ止まる。

### 11.3 確かめた結果

**試験**（合成の場、`tests/ocean/test_drift.py`、`tests/sealevel/test_voyages.py`、`tests/scenarios/test_p7.py`、
`tests/data/test_era5.py`）：
- 追跡：赤道に沿った一様な流れは厳密（相対 1e−12）、北向きの一様な流れ、ジェット（各粒子がその緯度の速さで進む、相対 2e−3）、
  拡散だけの雲の分散が `2Kt`（1 万粒子で標準誤差の 4 倍以内）、束ね方に依らない、海岸への着岸の時刻（刻みの半分以内）、漕いで
  目標へ（`D` = 1・0.8 の周期を含めて刻み以内）、風圧流 `α W` の加算、`GridField` の双一次と欠けたセルと経度の周期。
- 案 E：弧が残ると移住が海の向こうの全てのノードに端数の人を置く（今の性質の再現）。`VoyageCrossings` では海の向こうはちょうど 0
  のまま、湾の弧は残る。航海は人の組を動かし、後 + 失われた人 + 創始に失敗した人 = 前（相対 1e−12）。同じシードで同じ結果。閾値の
  規則で 1 組（10 人 < 20）は絶え、同じ年の 2 組は創始する。分岐の規則の生き残りの割合が `1 − (d/b)^g` に合う（4 標準誤差以内）。
  戻る・失われる・加わる・住めない陸は失われる、`g` 未満のノードは出航しない。モデルの率で `d/b` = 0.7245、`g` = 10 で
  `P_est` = 0.960。
- P7 のシナリオ：既定（`voyages=None`）では系の並びも作用も今と同じ（`SeaCrossings`、`sea_voyages` 無し）。入れると
  `VoyageCrossings` と、移住と到達の間に `sea_voyages`。

**漂流ブイとの比較**（§10.3 の事前登録のとおり、`data/cache/runs/p7-sea/drifter.json`、6,000 粒子 × 4 つの `K`、29 秒）：

| `K`（m²/s） | 黒潮に運ばれた | 横切った（観測 4.4 %、許容 1.5–13.2 %） | 中・南琉球 20 km（2.6 %、0.9–7.9 %） | 北琉球 20 km（7.0 %、2.3–21.1 %） | 合う |
|---|---|---|---|---|---|
| 0（診断） | 1,981（33 %） | 15.2 % ✗ | 4.8 % ✓ | 3.0 % ✓ | ✗ |
| 2,000 | 2,477（41 %） | 28.1 % ✗ | 9.7 % ✗ | 4.6 % ✓ | ✗ |
| **5,000（主）** | 2,581（43 %） | 33.0 % ✗ | 16.3 % ✗ | 2.0 % ✗ | ✗ |
| 15,000 | 2,756（46 %） | 34.1 % ✗ | 21.0 % ✗ | 1.1 % ✗ | ✗ |

- **主の `K` = 5,000 は合わない**（三つとも許容の外）。どの `K` も合わない。事前登録のとおり `K` は替えず、所有者に報告する（§11.5）。
- 読み（観測事実）：モデルでは「横切る」が観測の 3.5–8 倍、中・南琉球への接近は `K` > 0 で多すぎ、北琉球は `K` が大きいほど少ない。
  「運ばれた」は 33–46 %（観測 114/122 = 93 %）。20 日のうちに陸に着いた粒子は `K` = 0 で 49 %、5,000 で 84 %。
- 漂流の表の小さな試し（0 m、`v_p` 0・0.25、1 月、300 組 × 50 粒子、診断）：出発の岸に戻る粒子は `K` = 0 で 1 時間以内 0.3 %・
  6 時間 1.3 %・4 日 12.8 %、`K` = 5,000 で 10.8 %・25.9 %・54.5 %。

**漂流の表**（`α` = 0、`K` = 5,000、`N_p` = 100、12 か月、7 日、`data/cache/p7-sea/drift-*.npz`、
報告は `data/cache/runs/p7-sea/table-*.json`）：

| 段（m） | `v_p`（m/s） | 出航できた組 / 組 | 粒子 | 分 | MB | 4 日：目標 / 出発 / 他 / 失われた（%） | 目標 2 日 / 7 日（%） | 最良の月の目標 4 日の中央値 / 90 % | 目標 > 0 / ≥ 0.5 の組 |
|---|---|---|---|---|---|---|---|---|---|
| -120 | 0 | 32,285/32,641 | 38.7 M | 18 | 26 | 2.3 / 60.1 / 3.9 / 33.7 | 1.3 / 3.4 | 0.00 / 0.11 | 11,988 / 220 |
| -120 | 0.25 | 32,285/32,641 | 38.7 M | 19 | 26 | 4.6 / 51.3 / 4.8 / 39.3 | 2.2 / 7.7 | 0.00 / 0.23 | 15,270 / 700 |
| -120 | 0.5 | 32,285/32,641 | 38.7 M | 16 | 26 | 9.0 / 41.7 / 6.5 / 42.8 | 3.9 / 16.0 | 0.01 / 0.44 | 18,776 / 2,634 |
| 0 | 0 | 50,838/51,380 | 61.0 M | 45 | 45 | 2.4 / 56.1 / 4.9 / 36.6 | 1.3 / 3.5 | 0.00 / 0.13 | 18,054 / 291 |
| 0 | 0.25 | 50,838/51,380 | 61.0 M | 51 | 45 | 4.6 / 48.1 / 5.6 / 41.7 | 2.2 / 7.7 | 0.00 / 0.23 | 23,406 / 1,247 |
| 0 | 0.5 | 50,838/51,380 | 61.0 M | 40 | 44 | 8.5 / 39.4 / 7.5 / 44.6 | 3.8 / 15.3 | 0.01 / 0.41 | 29,127 / 3,786 |

- 作ったのは 0・−120 m の 2 段 × `v_p` 3（6 枚、計 409 MB と水の面 117 MB）。−50・−100 m は時間のため止めた（§10.2 の「まず 4 段」の
  うち 2 段）。
- 組の 1 % ほど（0 m で 542 組）は出航の点に水が無い（線の上に 60″ の水のセルが無い、表に行無し、着く確率 0）。
- 時間（観測事実）：1 枚 18–51 分（1 プロセス、他の 2–3 プロセスと並行）、0 m は約 6,100 万粒子。メモリは 0.7 GB。1 枚 26–45 MB。
- 全段の外挿：151 段 × `v_p` 3 × `α` 3 = 1,359 枚 ≈ 50 GB 超・約 800–1,000 CPU 時間。**50 GB の線を超えるので作っていない**（§11.5 の 3）。
- 推進は効く：`v_p` 0 → 0.25 → 0.5 で 4 日以内に目標の成分に着く粒子は 2.4 → 4.6 → 8.5 %（0 m）。最良の月で半分以上が着く組は
  291 → 1,247 → 3,786。
- 風（`α`）の効き（0 m、`v_p` 0.25、1 月、1,000 組の試し）：目標 4 日は `α` 0・0.02・0.04 で 4.4・4.4・4.6 %、ほぼ効かない。
  `K` = 0・`v_p` 0 では `α` 0 → 0.04 で目標 0.3 → 0.5 %、失われた 87 → 70 %、出発の岸 12 → 28 %（風が岸へ押し戻す）。
- `DriftOutcomes` は実の表を読める（0 m、5,000 組で 21 秒、1 組 4 ms、組ごとに覚える）。P7 の実行での使用は試していない。

**同一性**：地域の 4 つ（`PYTHONHASHSEED=0 scripts/g4_identity.py`、`p7sea-id-regional` 対 `p7m-id-merged`）は IDENTICAL。
WorldModelled のシード 0（`g6_run.py --variant default --n 1`、`p7sea-id-world` 対 `p7m-id-world`）も IDENTICAL。

**`make check`**：`ruff check`・`ruff format --check`・`mypy`（343 ファイル）は通る。`pytest` は 1,446 通過（既定で除く 42）。
`tests/space/test_sphere.py::test_authalic_latitude_round_trip` は main で落ちる既知のもの（触っていない）で、この作業木では今回は通った。

### 11.4 仮説（確かめていない読み）

- ブイとの不一致の主な理由は二つと読む：(1) 24 年の月平均の黒潮は弱く狭く（§11.1）、ブイが乗る強い流れが少ないので「運ばれた」が
  少なく、流れの外へ出やすい；(2) 一定の `K` の乱歩は、ラグランジュの時間の尺度（0.7–3.7 日、Oh 2000）より短い時間で広がりを
  過大にし（1 時間の刻みの乱れの標準偏差は `K` = 5,000 で 6 km、実効の速さ 1.7 m/s）、岸から 5 km の出航の点から多くを岸へ戻し、
  流れを横切らせる。(2) は §10.3 の注意で事前に挙げた。加えて、「横切った」の操作的な定義（行の中の 0.5 m/s の端より東）が、
  月平均の狭い流れでは緩すぎる可能性。
- 15′ のセル値の場は海岸の法線の流れを 0 にしない（細格子の RT0 と違う）ので、岸へ向かう流れのある所では `K` = 0 でも着岸が
  多い（`K` = 0 で 20 日に 49 %）。
- これらは「漂流で渡れるか」の表を、戻る側・横切る側の両方に偏らせうる。表の数は「推進の仮定がどれだけ効くか」の比較の材料で、
  絶対の確率としては読まない。

### 11.5 所有者に決めてほしいこと

1. **ブイとの比較が通らないこと**：事前登録の主（`K` = 5,000）を含め、どの `K` も許容に入らない。推奨：(a) この結果をそのまま
   記録し、表は「物理の検証を通っていない」と印を付けて使う（到達年代の解釈はしない）；(b) 次の版として、ラグランジュの時間の
   尺度を持つ確率の模型（速さの揺らぎを Ornstein–Uhlenbeck 過程にする「random flight」、`K = σ_u² T_L`、`T_L` 0.7–3.7 日は
   Oh 2000）を、**新しい事前登録をコミットしてから**作り、同じ比較を同じ許容でやり直す；(c) 「横切った」の操作的な定義を所有者が
   決める（今の定義は緩すぎる疑い：§11.4）。(a)+(b) を推奨。値を結果に合わせて替えることはしない。
2. **主の推進の仮定**（§8.2 の 2、§10.2）：`v_p` ∈ {0, 0.25, 0.5}・`α` ∈ {0, 0.02, 0.04} の主。推奨：1 の (b) の検証が通るまで
   決めない。決めるときも到達年代を見ない（表の「目標の成分に着く割合」と §7 の物理の検証だけ）。
3. **全ての段の表**：1 枚 45 分（他の作業と並行、1 プロセス）・約 45 MB。全 151 段 × `v_p` 3 × `α` 3 = 1,359 枚は約 61 GB・約
   1,000 CPU 時間で、**50 GB の線を超える**ので作っていない。推奨：段を 10 m ごとの 16 段に間引く（§6.1 の案、144 枚・約 6.5 GB・
   約 110 CPU 時間）か、主の組（`v_p`・`α` 一つずつ）だけ全段（151 枚・約 6.8 GB）。Modal の CPU も使える（所有者の方針）。
   1 の (b) の後に決めるのがよい。
4. **案 E の主の結果の表**：上限の版 (c)（今の弧、確率 1）と漂流の表のどちらで P7 を流すか。推奨：まず (c) と、漂流の表の 2 段
   （0・−120 m、最も近い段で引く）で短い試しを 1 シードずつ（判定しない、`docs/p7-forage.md` と同じ扱い）。
5. **ERA5**：取得し気候値を作った（§11.1）。`α` > 0 の全 12 か月の表は作っていない（1 の後、試しでは `v_p` > 0 でほぼ効かない）。
6. **漂流の表の読み方**：`DriftOutcomes` は最も近い計算済みの段を使う（0 と −120 m だけなら −60 m より上は 0 m の表）。
   P7 で使うなら段を増やすか、段の間で弧を消す規則を決める。漂流の表は今の時間の表の組で作った：修正の段（`eranshahr-fix`）が
   渡海の弧を作り直したら、組が変わるので作り直す。


## 12. 漂流ブイとの比較の失敗と次の版：random flight（2026-12-19、ブランチ `p7-drift`）

所有者の決定（2026-12-19）：§11.5 の 1 の推奨 (a)+(b) を採用。(a) 失敗をそのまま記録し、今の漂流の表から到着を読まない。
(b) ラグランジュの時間の尺度 `T_L` を持つ random flight（速さに記憶のある確率の模型）を作り、値を文献で固定し、**同じ許容で**
比較をやり直す。「横切った」の定義は所有者が決める（§12.4）。主の `α`・`v_p` と全段の表は、比較が通ってから（§12.6）。

この節は**比較の実行の前に**コミットする。比較はまだ流していない（実装と合成の流れでの試験だけ）。到達年代は見ていない。

### 12.1 失敗の記録（観測事実、§11.3 のまま）

- 事前登録の主 `K` = 5,000 m²/s の乱歩は、三つの割合のどれも許容（観測の 1/3–3 倍）に入らなかった：横切った 33.0 %（観測
  4.4 %）、中・南琉球 16.3 %（2.6 %）、北琉球 2.0 %（7.0 %）。`K` = 0（拡散なし）でも横切った 15.2 %。黒潮に運ばれた粒子は
  33–46 %（観測 114/122 = 93 %）。値はどれも変えていない。
- **今の漂流の表**（`data/cache/p7-sea/drift-*.npz`、0・−120 m、`v_p` 0・0.25・0.5、乱歩 `K` = 5,000）は**物理の検証を通って
  いない**。P7 の実行に使わず、到着の確率・到達年代の解釈もしない。§11.3 の表の数は「この版の模型ではこう出た」という記録に
  とどめる。
- 作り直しの確認（実装の性質）：比較のコードを整理した後、同じ乱数で §11.3 の比較を再び流し、結果が一字一句同じことを確かめた
  （`data/cache/runs/p7-drift-repro/`）。

### 12.2 文献（この段で新しく読んだもの、DOI は Crossref で確認 2026-12-19）

| 出典 | 読んだ範囲 | 使う値・文 |
|---|---|---|
| Oh, Zhurbas & Park 2000, *JGR Oceans* 105(C3):6483–6492（10.1029/2000JC900002） | **要旨**（全文は出版社が閉じていて読めない） | WOCE/TOGA SVP の漂流ブイ（1991–1997）。日本海：拡散 (1.7–5.2)×10⁷ cm²/s、時間の尺度 0.7–1.7 日、空間の尺度 10–25 km。**北西太平洋**：「(2.3–15.1)×10⁷ cm2 s−1, 1.7–3.7 days, and 18–62 km」。「k∞ = u Ri, where u is the rms current velocity fluctuation」。指示の「0.7–3.7 日」は二つの海域を合わせた幅で、北西太平洋だけなら 1.7–3.7 日 |
| Zhurbas & Oh 2003, *JGR Oceans* 108(C5)（10.1029/2002JC001596） | **要旨**（全文の PDF は無料公開の印だが、取得は 403 で読めない） | 太平洋の 5°×5° の地図。「High values of K (about 1 × 10⁴ m2/s) are also observed in the Kusoshio/Kuroshio Extension area」、西太平洋の 21°N を中心とする高い `K` の舌。中緯度では `K = V²·Ri` の形 |
| Gillespie 1996, *Phys. Rev. E* 54:2084–2091（10.1103/PhysRevE.54.2084） | **全文**（Zenodo 1233795） | OU 過程とその積分の、どの刻みでも厳密な更新式（Eq. 3.5、係数は Eq. 3.3–3.4）。実装に使う |
| Taylor 1922, *Proc. London Math. Soc.* s2-20:196–212（10.1112/plms/s2-20.1.196） | 書誌のみ | 一粒子の分散 `2σ²T_L[t − T_L(1 − e^{−t/T_L})]`（短い時間で `σ²t²`、長い時間で `2Kt`）。式は Gillespie の Eq. 3.5 の分散と定常の初期値から導け（派生）、試験で確かめた |
| Griffa 1996（*Stochastic Modelling in Physical Oceanography*, 113–140、10.1007/978-1-4612-2430-3_5）、Thomson 1987（*J. Fluid Mech.* 180:529–556、10.1017/S0022112087001940）、Berloff & McWilliams 2002（*J. Phys. Oceanogr.* 32:797–830、10.1175/1520-0485(2002)032<0797:MTIOGP>2.0.CO;2）、LaCasce 2008（*Prog. Oceanogr.* 77:1–29、10.1016/j.pocean.2008.02.002） | 書誌のみ | 海の粒子の確率の模型（random walk・random flight）の総説・基準。「一様な `σ`・`T_L` では、よく混ざる条件のための補正の項が要らない」は Thomson 1987 の結果として知られるが、本文は読めていない（**要確認**） |
| Yang et al. 2015, *Oceanography* 28(4):74–83（10.5670/oceanog.2015.83） | **全文** | 台湾の東の黒潮（OKTV 2012–2015、船の ADCP など）：「the primary velocity core on the onshore side of the Kuroshio exhibiting a mean maximum velocity of ~1.2 m s–1. The two cores then merge and move at a single velocity maximum of ~1 m s–1 east of Taiwan. Standard deviations of both the directly measured poleward (v) and zonal (u) velocities are ~0.4 m s–1 in the Kuroshio main stream」（要旨）。最大の速さは 0.7–1.4 m/s、その位置は岸から 12–103 km（p. 74 の囲み） |
| Andres et al. 2015, *Oceanography* 28(4):84–95（10.5670/oceanog.2015.84） | **全文** | 平均の断面の速さの核：ルソンの東 0.9、I-Lan 海嶺（台湾の北東）1.0、ASUKA 線 1.0 m/s（pp. 87–88）。東シナ海の PN 線では表層の最大 0.6 m/s が 500 m の等深線の上（p. 88）。琉球の島々の南東側の琉球海流は別の流れで、渦は島の列を「generally do not appear to pass through」（p. 88） |
| Kaifu et al. 2020（§3.2、全文、再読） | **全文** | 「Among the 122 buoys drifted from Taiwan, 114 were transported northward by the Kuroshio … A drifting buoy must traverse the Kuroshio to approach the islands of Central and South Ryukyus, but most of the examined drifters (109/114) did not drift across the Kuroshio …: 14 dropped off from it and were stuck in the coastal water of Taiwan; 87 ended up drifting on the shallow waters west of the Kuroshio, or were still moving on it inside the Okinawa Trough; 8 traveled more than 1000 km and approached one of the islands of North Ryukyu」。黒潮は台湾の東で「fast (0.4–2.0 m/s), thick (< 1000 m), and wide (< 100 km)」 |

**食い違い（解かずに記す）**：Yang 2015 の黒潮の本流の速さの標準偏差 ~0.4 m/s（固定点のオイラーの値、蛇行と渦を含む）は、
Oh 2000 の北西太平洋の値から導く粒子の速さの揺らぎ `σ_u = √(K/T_L)` ≈ 0.13–0.21 m/s（派生：2,300/1.7 日、15,100/3.7 日）の
2–3 倍。量が違う（オイラーの固定点の分散とラグランジュの分散）ので、どちらかに合わせて値を選ぶことはしない。

### 12.3 random flight の設計（実装の性質）

**式**（`src/eranshahr/ocean/drift.py`、`DriftParams.lagrangian_time_s` = `T_L`、既定 0 で今の乱歩のまま）：

```
dx = [ Q + αW + χ v_p ĥ + u' ] dt
du' = −u'/T_L dt + √(2σ²/T_L) dB      （東・北の成分ごと、独立）
σ² = K / T_L                           （一様、所と時によらない）
u'(0) ~ N(0, σ²)                       （定常の分布から始める）
```

- **極限**（試験で確かめた）：一粒子の分散は Taylor の `2σ²T_L[t − T_L(1 − e^{−t/T_L})]`。`t ≪ T_L` で弾道的 `σ²t²`、
  `t ≫ T_L` で拡散的 `2K(t − T_L)` → `2Kt`。`T_L` → 0 で乱歩に戻る。
- **刻み**：`u'` とその刻みの間の積分（変位）を Gillespie 1996 Eq. 3.5 で**厳密に**引く（`OUStep`）。1 時間の刻みでも 6 時間の
  刻みでも、上の分散が誤差なく出る（試験）。最後の端数の刻みも同じ式。
- `u'` は刻みをまたいで東・北の成分を保つ（数 km の大円の一歩で局所の枠が回る分は無視）。
- 乱数：タスク（同じ出発・目標・月の粒子の組）ごとに、まず初めの速さ `(n, 2)`、次に `(刻み, n, 4)` を一度に引く。束ね方に
  依らない（試験）。`T_L` = 0 では乱数の引き方も結果も今と同じ（既存の試験はそのまま通る）。
- 着岸・出航・風・漕ぎの扱いは §10.2 と同じ。表の鍵（`scripts/p7_sea.py table`）は `T_L` > 0 のときだけ `T_L` を含むので、
  今の乱歩の表の鍵は変わらない。
- **短い時間の広がり**（派生、`K` = 5,000、`T_L` = 2.5 日）：1 軸の広がりの標準偏差は 1 時間で 0.55 km（乱歩 6.0 km）、6 時間で
  3.2 km（14.7 km）、1 日で 12.3 km（29.4 km）。岸から 5 km の出航の点から 6 時間で岸に戻る粒子（§11.3 で 25.9 %）を作る
  広がりが、乱歩より 4–5 倍小さい。

### 12.4 「横切った」の定義の候補（所有者が決める、推奨を先に）

Kaifu 2020 は線・軸を書いていない（§11.1）。本文から読める枠組み：(i)「運ばれた」は 0.5 m/s を超える流れ、(ii) 中・南琉球に
近づくには黒潮を横切らねばならない、(iii) 横切らなかった 109 本の行き先は、台湾の岸の水（14）、黒潮の西の浅い海か沖縄トラフの
中の黒潮の上（87）、北琉球（8）。よって「沖側」は、フィリピン海の側（中・南琉球のある側）で、東シナ海の陸棚・沖縄トラフ・
北琉球ではない、と読む。どの候補でも「運ばれた」（その月の場で位置の速さが 0.5 m/s を超えた）の後に沖側に出た粒子を数える。

1. **推奨：`line`（固定の線、模型の場に依らない）**。沖側＝次の多角形の中（`drifter_check.OFFSHORE_REGION`）：
   台湾の 0 m の 60″ の表の最も東の陸のセルから**東へ 100 km** の点（22.0・22.5・23.0・23.5・24.0°N）を結ぶ線（22°N から南は
   真南に 20°N まで）、そこから与那国・西表・石垣・宮古・沖縄・徳之島・奄美大島の陸のセルの重心を結ぶ線、奄美から真東に
   135°E まで、で囲まれた南東側（20°N まで）。
   - 根拠：100 km は黒潮の幅「< 100 km」（Kaifu 2020、全文）と、最大の速さの位置が岸から 12–103 km（Yang 2015、全文）。島の
     列を境にするのは、中・南琉球が沖側にあり（Kaifu 2020）、沖縄トラフの中の黒潮は横切っていない側に数えられ（同）、
     島の南東側の琉球海流は別の流れ（Andres 2015、全文）だから。頂点は私の作図【仮置】、100 km は**桁**。
   - 利点：今の不一致の仮説の一つ（24 年の月平均の黒潮が弱く狭い）に**定義が引きずられない**。月平均の 0.5 m/s の端（幅
     0.25–1°）を使わないので、狭い場で「すぐ横切った」になる緩さが無い。Kaifu の分類（台湾の岸・トラフ・北琉球・沖側）と
     同じ切り方。
   - 欠点：線は固定で、実際の黒潮の位置の揺れ（最大の位置 12–103 km）を表さない。島の列の間の水道（慶良間ギャップなど）を
     南東へ抜けた粒子も沖側に数える。

2. **`edge`（最初の比較の定義、§10.3 のまま）**：その月の場で、粒子の緯度の 15′ の行の中の 0.5 m/s を超える最も東のセルの
   東端より、さらに 1 セル（15′）以上東。
   - 利点：最初の比較と同じなので、変わったのが模型（乱歩 → random flight）だけになり、効きを比べやすい。
   - 欠点：§11.4 で緩すぎる疑いを挙げた定義（月平均の狭い流れの端から 1 セル）。東シナ海では黒潮が北東へ流れるので、行の
     東は流れの横切りの向きと一致しない。

3. **`core`（模型の核からの距離）**：その月の場で、行の中の 0.5 m/s を超えるセルのうち最も速いセルの中心から、緯線に沿って
   東へ **50 km** 以上（黒潮の幅 < 100 km の半分、Kaifu 2020：**桁**）。
   - 利点：0.5 m/s の端より核の位置の方が月平均でも安定（と読む：**仮説**）。幅は文献の桁。
   - 欠点：模型の場に依る。北東へ流れる所では行の東の距離が横切りの距離にならない（2 と同じ）。

**推奨の比べ方**：判定は所有者の選んだ一つだけ（主の `K`・`T_L`）。他の二つは同じ実行の診断として**判定に使わずに**併記する
（どの定義なら通るかで定義を選ばないため、選んだ定義をコミットしてから三つとも流す）。

### 12.5 事前登録（比較の値と判定、「横切った」の定義だけ未定）

| 値 | 主 | 帯（感度、判定しない） | 印 | 根拠 |
|---|---|---|---|---|
| 模型 | random flight（§12.3） | — | 実装の決定 | 所有者の決定（2026-12-19） |
| `K` | **5,000 m²/s**（§10.2 の主のまま、変えない） | 0（診断）、2,000、15,000 | 桁 | Oh 2000（要旨）。5,000 は北西太平洋の幅 2,300–15,100 の中。Zhurbas & Oh 2003（要旨）の黒潮域「about 1 × 10⁴」は帯 15,000 の側（主は結果を見る前の §10.2 の値を保つ） |
| `T_L` | **2.5 日**（北西太平洋の幅の幾何の中ほど √(1.7 × 3.7) = 2.51） | 1.7、3.7 日 | 桁 | Oh 2000（要旨）：北西太平洋 1.7–3.7 日。所有者の指示の 1–4 日の中。日本海の 0.7–1.7 日は比べる海域ではないので帯に入れない |
| `σ_u` | 0.152 m/s（派生：√(K/T_L)） | 0.096–0.264 m/s（帯の組から） | 派生 | 長さの尺度 `σ_u T_L` = 33 km は Oh 2000 の北西太平洋の 18–62 km の中（派生、整合の確かめ） |
| 刻み | 1 時間（厳密な更新） | — | 実装の決定 | §12.3 |

**変えないもの**（§10.3 のまま）：場（0 m の時代の場、ℓ = 200 km、15′ のセル値の双一次）、出航のセル（台湾の東岸の陸から
10 km 以内の 0 m の水のセル、台湾の中心 120.97°E より東）、12 か月 × 500 粒子、20 日、`α` = 0、`v_p` = 0、着岸の規則、
「運ばれた」の定義（位置の場の速さ > 0.5 m/s）、中・南琉球と北琉球の箱と 20 km、**許容**（三つの割合がどれも観測の 1/3 倍から
3 倍の中：4.4 % → 1.5–13.2 %、2.6 % → 0.9–7.9 %、7.0 % → 2.3–21.1 %）、乱数の種 0。

**判定**：主（`K` = 5,000、`T_L` = 2.5 日）で三つとも許容の中なら「通る」。帯の 9 組（`K` 3 × `T_L` 3）と `K` = 0 は感度として
報告し、通る組を主に選び直さない。通らなければ値を替えずにそのまま報告し、所有者が決める。

**他の仮説の扱い**（文献から、変更なし）：
- **24 年の月平均の黒潮が弱く狭い**（§11.4 の (1)）：文献の平均の最大の速さは台湾の東で ~1–1.2 m/s（Yang 2015、Andres 2015）、
  今の場の最大は 1 月 0.54–0.70・7 月 0.86–1.03 m/s（§11.1）。**場は変えない**。理由：(a) 場は P7 の全ての渡海の弧と表の
  共通の場で、比較のためだけに替えると検証の意味が無くなる；(b) 全球に使える文献の補正が無い；(c) 黒潮だけを観測に寄せるのは
  地域の当てはめ（所有者の規則に反する）。代わりに**診断**として、比較の実行で月ごとの場の最大の速さ（22–25°N、121–123°E）を
  記録し、文献の値と並べる（判定しない）。
- **岸への戻り**（§11.3 の 6 時間で 25.9 %）：random flight は短い時間の広がりを 4–5 倍小さくする（§12.3、派生）ので、これ自体が
  この仮説への手当て。出航の点・着岸の規則は変えない。**診断**として、6 時間と 1 日以内に着岸した粒子の割合を記録する（判定
  しない）。

**実行**（所有者が定義を決め、その定義をこの節にコミットした後）：

```
uv run python scripts/p7_sea.py drifter --K 0 2000 5000 15000 --TL 1.7 2.5 3.7 \
    --crossing <決めた定義> --reports runs/p7-drift --name drifter-flight-<定義>.json
```

（`--crossing` を替えて他の二つを診断として同じ値で流す。`K` = 0 は `T_L` によらず流れは決定的で、乱数は出航のセルの選び方だけ
（乱数の流れの名前が違うので §11.3 の `K` = 0 と同じ粒子ではない）。）

### 12.6 この後（比較が通ってから、今はしない）

- 主の `α`・`v_p`（§11.5 の 2）、全段の表（§11.5 の 3）、案 E の主の結果の表（§11.5 の 4）は、§12.5 の比較が通ってから所有者が
  決める。通らなければ、表は作らず、次の仮説（場、定義）を所有者と決める。

### 12.7 この段でしたこと（実装の性質）

- `DriftParams.lagrangian_time_s`（既定 0）と `OUStep`（`src/eranshahr/ocean/drift.py`）、「横切った」の三つの定義
  （`src/eranshahr/ocean/drifter_check.py`）、`scripts/p7_sea.py drifter --TL --crossing --reports --name` と
  `table --TL`。
- 試験（`tests/ocean/test_random_flight.py`）：OU の厳密な刻みの係数（分散・共分散、小さい刻みの `(2/3)σ²dt³/T_L`）、定常と
  記憶 `e^{−t/T_L}`、Taylor の分散（刻み 1・6 時間、`t` = 0.25・2・10 日）、弾道の極限（`σ²t²`、乱歩の `2Kt` の 3 % 未満）、
  拡散の極限（`2Kt`）、`T_L` ≪ 刻みで乱歩と同じ分散、一様な流れで雲の中心が流れに乗る・`K` = 0 で乱歩と一致、束ね方に
  依らない、定義の多角形の地理（放流の点・黒潮の中・与那国の水道・沖縄トラフ・北琉球・日本の南・陸棚は沖側でない、100 km の
  外・宮古の南・沖縄の南東は沖側）、行の端と核の位置。
- 合成の場（一様な北向き 0.6 m/s）での `drifter` の煙の試し（`data/cache/runs/p7-drift-smoke/`、比較ではない、数は意味を
  持たない）。
- **同一性**：地域の 4 つ（`PYTHONHASHSEED=0 scripts/g4_identity.py run`、`p7drift-id-regional` 対 `p7m-id-merged`）と
  WorldModelled のシード 0（`g6_run.py --variant default --n 1`、`p7drift-id-world` 対 `p7m-id-world`、メンバーと集計）は
  IDENTICAL。乱歩の比較（§11.3）も作り直しの後に同じ結果（`p7-drift-repro`）。
- **`make check`**：`ruff`・`mypy`・`pytest` 1,459 通過（既定で除く 42）。

### 12.8 所有者の決定と確定した事前登録（2026-12-19、比較の実行の前にコミット）

所有者の決定（2026-12-19）：§12.4・§12.5 の推奨をすべて採用。

- **「横切った」＝ `line`**（§12.4 の 1：台湾の東岸から 100 km 東の線と、与那国〜奄美の島の列で囲んだ南東側、
  `drifter_check.OFFSHORE_REGION`）。**判定はこの定義だけ**。`edge` と `core`（50 km）は同じ値で流し、**診断として併記するだけ**
  （判定に使わない、定義を選び直さない）。
- **「運ばれた」**：その月の場で位置の速さが 0.5 m/s を超えた（今のまま）。
- **`T_L`**：主 2.5 日、帯 1.7・3.7 日。`K`：主 5,000 m²/s、帯 2,000・15,000、診断 0。
- **許容**：最初の比較（§10.3）と同じ。三つの割合（横切った、中・南琉球 20 km、北琉球 20 km、分母は運ばれた粒子）がどれも観測
  （4.4 %・2.6 %・7.0 %）の 1/3 倍から 3 倍の中なら「通る」。判定は主（`K` = 5,000、`T_L` = 2.5 日、`line`）だけ。
- その他の条件は §12.5 のとおり（場、出航のセル、12 か月 × 500 粒子、20 日、`α` = 0、`v_p` = 0、種 0）。
- 通らなければ、値・定義を替えずにそのまま記録し、所有者が決める。通れば、`α`・`v_p` と全段の表は所有者に尋ねてから始める。

**実行**（出力は新しい run dir `data/cache/runs/p7-drift/`）：

```
for c in line edge core; do
  uv run python scripts/p7_sea.py drifter --K 0 2000 5000 15000 --TL 1.7 2.5 3.7 \
      --crossing $c --reports runs/p7-drift --name drifter-flight-$c.json
done
```

### 12.9 結果（2026-12-19、§12.8 のとおり、`data/cache/runs/p7-drift/drifter-flight-{line,edge,core}.json`）

各組 6,000 粒子（12 か月 × 500）、20 日。1 回 60–72 秒。値・定義は §12.8 から何も変えていない。

**判定（主：`K` = 5,000、`T_L` = 2.5 日、`line`）：通らない**。

| 割合（分母は運ばれた 2,858 粒子 = 48 %） | モデル | 観測 | 許容 | |
|---|---|---|---|---|
| 横切った（`line`） | 13.9 % | 4.4 % | 1.5–13.2 % | ✗（上限をわずかに超える） |
| 中・南琉球 20 km | 11.2 % | 2.6 % | 0.9–7.9 % | ✗ |
| 北琉球 20 km | 5.4 % | 7.0 % | 2.3–21.1 % | ✓ |

**感度（判定しない、主を選び直さない）**：横切った（`line`）/ 中・南琉球 / 北琉球、% 。

| `K` \ `T_L` | 1.7 日 | 2.5 日 | 3.7 日 |
|---|---|---|---|
| 0（診断、決定的） | 14.9 / 5.2 / 2.7 | 15.9 / 4.7 / 1.9 | 16.0 / 5.5 / 3.4 |
| 2,000 | 10.1 / 6.2 / 5.8（三つとも許容の中） | 9.3 / 6.1 / 6.4（同） | 9.8 / 5.3 / 6.0（同） |
| 5,000（主の行） | 15.0 / 12.0 / 4.3 | **13.9 / 11.2 / 5.4** | 13.0 / 10.5 / 5.8 |
| 15,000 | 27.3 / 25.4 / 3.3 | 24.0 / 22.6 / 3.5 | 21.7 / 22.3 / 4.5 |

**診断（判定しない）**：
- 横切った（主の組）：`edge` 35.8 %、`core` 51.1 %（`line` 13.9 %）。`K` = 0 でも `edge` 18.3 %、`core` 33.7 %。
- 運ばれた：`K` = 0 で 33 %、5,000 で 48 %、15,000 で 48 %（観測 93 %）。
- 着岸（主の組、全 6,000 粒子のうち）：6 時間以内 14.2 %、1 日以内 31.5 %、20 日以内 55 %。`K` = 0 では 9.1 %・19.5 %・49 %。
- 場の最大の速さ（22–25°N、121–123°E の 15′ のセル、月ごと）：0.86（12 月）〜1.34 m/s（7 月）。
- 乱歩（§11.3、`K` = 5,000、`edge`）との比べ：横切った（`edge`）33.0 → 35.8 %、中・南琉球 16.3 → 11.2 %、北琉球 2.0 → 5.4 %、
  運ばれた 43 → 48 %。

**読み**（観測事実と仮説を分けて）：
- 観測事実：主は二つの割合で許容の外。`K` = 2,000 の行は三つの `T_L` 全てで通るが、事前登録により主にしない。`K` を下げるほど
  横切りと中・南琉球が減り、`T_L` の効きは `K` の効きより小さい。
- 観測事実：`K` = 0（流れだけ）でも横切った 16 %・運ばれた 33 % で、多すぎる横切りと少なすぎる「運ばれた」の大きな部分は場その
  ものから来る。
- 仮説：(1) 月平均の場の黒潮は、最大の速さは文献の平均（~1–1.2 m/s）に近いが、0.5 m/s を超える帯が狭いか岸から離れていて、
  岸から 10 km の出航の点の多くが本流に入らない（運ばれた 33–48 %）；(2) 一様な `σ_u` は黒潮の中の揺らぎを過大にする（本流は
  強い流れで粒子を保つ：一様な拡散の模型に無い性質）；(3) 6 時間で 9 %（`K` = 0）の着岸は場の岸向きの流れから（§11.4 の 15′
  のセル値が岸の法線の流れを 0 にしない性質）。どれも確かめていない。
- この版の漂流の表も作らない。§12.1 のとおり、到着の確率は使わない。

### 12.10 所有者の決定（2026-12-19、§12.9 の後）

- **(1)** 失敗をそのまま記録する（§12.9）。この版でも漂流の表を作らず、到着の確率を使わない。`K` は変えない。
- **(3)** 漂流の版（案 (a)・(b)）は**保留**。案 E は上限の版 (c)（今の弧、到着の確率 1、`ArcOutcomes`）だけで進める。
- **(2)** 次の段：モデルの黒潮の構造の診断（§13、解析だけで、モデルのコードは変えない）。

## 13. モデルの黒潮の構造の診断（2026-12-19、ブランチ `p7-drift`、事前登録）

**目的**：§12.9 の不一致の仮説（§12.9 の読みの (1)・(3)）を、場の構造と文献の黒潮の断面を比べて確かめる。**解析だけ**で、場・
追跡・モデルのコードは変えない。変更を示す結果が出たら、選択肢を挙げて止まり、所有者に報告する（実装しない）。この節は
**計算の前に**コミットする。値・許容は結果を見て変えない。地域の当てはめはしない（結果は場の改良の材料として報告するだけ）。

### 13.1 文献の値（DOI は Crossref で確認、§12.2 と同じ読み）

| 記号 | 断面 | 量 | 値 | 印 | 出典と読んだ所 |
|---|---|---|---|---|---|
| L1 | KTV1（~23.75°N、台湾の東） | 平均の断面の最大の速さ | ~1 m/s（単一の核） | 支持 | Yang et al. 2015（10.5670/oceanog.2015.83、全文）p. 74 要旨・p. 76「Along KTV1, the mean velocity structure became a single velocity maximum of ~1 m s−1」。船の ADCP（上 500 m、16 m 以浅は外挿）、2012–2015 |
| L2 | KTV2（22.75°N）・KTV3（22°N） | 同（岸側の主の核） | ~1.2 m/s | 支持 | 同 p. 74・p. 76「primary velocity core on the onshore side … The mean maximum velocity was ~1.2 m s−1」 |
| L3 | 台湾の東（OKTV の観測） | 最大の速さの位置（岸からの距離） | 12–103 km | 範囲だけ | 同 p. 74 の囲み「the offshore distance of this maximum velocity position varied greatly from 12 km to 103 km」（個々の観測の幅で、平均の位置ではない） |
| L4 | KTV1 | 本流の幅 | 93–140 km（派生：A1–A3 の約 70 km が幅の 50–75 %） | 範囲だけ（定義は Jan et al. 2015 で**未読**） | 同 p. 75「spanning about 70 km and approximately 50%–75% of the width of the Kuroshio main stream (defined by Jan et al., 2015)」 |
| L5 | 台湾の東 | 速さと幅 | 0.4–2.0 m/s、幅 < 100 km | 範囲だけ | Kaifu et al. 2020（10.1038/s41598-020-76831-7、全文）「fast (0.4–2.0 m/s), thick (< 1000 m), and wide (< 100 km)」 |
| L6 | I-Lan 海嶺（PCM-1、東シナ海の入口 ~24°N） | 平均の断面の核の速さ | 1.0 m/s | 支持（ただし Johns 2001 の断面そのものは未読、Andres の要約から：二次） | Andres et al. 2015（10.5670/oceanog.2015.84、全文）pp. 87–88「single core with mean speeds of 0.9 m s−1, 1.0 m s−1, and 1.0 m s−1, respectively, (1) east of Luzon, (2) over I-Lan Ridge … (Johns et al., 2001, section not shown here), and (3) at the ASUKA Line」、表 1（p. 85）「PCM-1 Line East China Sea ~24°N」 |
| L7 | PN 線（東シナ海 ~28°N） | 13 か月の平均の表層の最大の速さと位置 | 0.6 m/s、500 m の等深線の上 | 支持 | 同 p. 88「the 13-month mean Kuroshio … exhibits a surface velocity maximum over the 500 m isobath (0.6 m s−1) and a slightly stronger subsurface maximum over the 1,200 m isobath (0.7 m s−1; Andres et al., 2008b)」 |
| L8 | 台湾の東 | 漂流ブイが 0.5 m/s 超の流れに運ばれた割合 | 114/122 = 93 % | 支持 | Kaifu 2020（§12.2） |

Johns et al. 2001（PCM-1、10.1175/1520-0485(2001)031<1031:TKEOTM>2.0.CO;2）は要旨だけ（輸送 21.5 ± 2.5 Sv）で、速さの断面は
読めていない（出版社が 403）。PN 線の位置・Jan et al. 2015 の幅の定義も読めていない。

### 13.2 モデルの量（実装の決定）

- **場**：§12.5 と同じ 0 m の時代の場（ℓ = 200 km、15′ のセル値の双一次、漂流の粒子が見るもの、15.81 m の層）。月ごとと、12 か月の
  場の平均（「年平均の場」）。文献の値は多年の平均なので、**判定は年平均の場**で行い、月ごとは幅として併記する。
- **断面**（1 km ごとに双一次で取る、60″ の 0 m の水の点だけ）：
  - KTV1・KTV2・KTV3：23.75・22.75・22.0°N に沿って、台湾の東岸の最初の水の点から 124.0°E まで（Yang 2015 の線の緯度、終点は
    【仮置】）。
  - PCM-1：24.45°N に沿って、台湾の東岸から 123.7°E（西表の西）まで【仮置】（Andres 2015 の「~24°N」「I-Lan 海嶺」から。正確な線は
    未読）。
  - PN：(124.5°E, 30.5°N) から (128.2°E, 27.5°N) の大円【仮置】（PN 線の座標は文献で確かめられていない。位置の判定は線の上の
    距離ではなく、核の下の水深で行うので、線の正確さの影響は小さいと読む：仮説）。
- **量**：速さ `|Q|` の断面の最大（核の速さ）、その位置（KTV と PCM-1 は台湾の岸の最初の水の点からの距離、PN は核の下の ETOPO
  60″ の水深）、0.5 m/s を超える区間の幅（最も岸側と最も沖側の端の間の距離、途切れていても端から端）と岸側の端の距離。
- **運ばれた（診断）**：§10.3 の出航のセル（台湾の東岸の陸から 10 km 以内の 0 m の水のセル、120.97°E より東）ごとに、月ごとの場で
  セルの位置の速さ > 0.5 m/s の割合と、同じ緯度で東へ向かって最初に 0.5 m/s を超える点までの距離の中央値。
- **岸の法線の流れ（診断、仮説 3）**：台湾の東岸（出航のセル）と中・南琉球・北琉球の箱（§10.3）の陸から 10 km 以内の水の 60″ の
  セルで、最も近い陸のセルへ向かう単位ベクトルと場の内積（岸向きの成分、正が岸向き）。月ごとの中央値、> 0.05 m/s の割合、
  岸向きの成分の平均と、沿岸の成分（速さとの差）の比。物理では岸で法線の流れは 0（運動学の条件）で、文献の値ではない（実装の
  性質との比べ）。

### 13.3 判定と許容（事前登録）

**判定する量**（年平均の場、それぞれ「合う / 合わない」）：

| 記号 | モデルの量 | 許容 | 印 |
|---|---|---|---|
| J1 | KTV1 の核の速さ | L1 の 0.7–1.4 倍（0.7–1.4 m/s） | 許容の幅は L3 の最大の速さの幅（0.7–1.4 m/s）を平均に当てた【仮置】 |
| J2 | KTV2・KTV3 の核の速さ | L2 の 0.7–1.4 倍（0.84–1.68 m/s） | 同【仮置】 |
| J3 | PCM-1 の核の速さ | L6 の 0.7–1.4 倍（0.7–1.4 m/s） | 同【仮置】 |
| J4 | PN の核の速さ | L7 の 0.7–1.4 倍（0.42–0.84 m/s） | 同【仮置】 |
| J5 | KTV1・2・3 の核の位置 | 岸から 12–103 km（L3） | 範囲だけ |
| J6 | PN の核の下の水深 | 200–1,200 m（L7 の表層の最大 500 m と亜表層の最大 1,200 m、陸棚の縁 200 m の間）【仮置】 | 範囲だけ |

**診断**（判定しない、報告だけ）：0.5 m/s の幅（KTV1 で L4 の 93–140 km・L5 の < 100 km と並べる。定義が違う）、岸側の端の距離、
月ごとの幅、運ばれた（L8 と並べる）、岸の法線の流れ。

**読み方の決まり**（事前に）：J1–J6 が合い、運ばれたの診断だけが低いなら、「場の黒潮の強さ・位置は文献と合い、出航の点と本流の
間（岸の近く）の構造か出航の規則の問題」と読む。J1–J4 が低いなら「場の黒潮が弱い」、J5–J6 が外れれば「位置が違う」と読む。
どの読みも仮説で、変更の選択肢として所有者に挙げるだけ。

**実行**：`uv run python scripts/p7_kuroshio.py --out runs/p7-kuroshio`（新しい run dir、1 プロセス）。

### 13.4 結果（2026-12-19、`data/cache/runs/p7-kuroshio-v2/diagnosis.json`、1 プロセス 4 秒）

**計画からのずれ（実装の誤りの直し）**：最初の実行（`runs/p7-kuroshio`、残してある）は、断面の起点を「122.3°E より西の最後の陸の
点の次」としていたため、KTV3（22.0°N）の起点が台湾ではなく**蘭嶼**（121.55°E）の東になった（核 0.27 m/s、0.5 m/s の帯なし）。
§13.2 の登録（台湾の東岸から）に合わせ、起点を「120°E から最初の陸の連なり（台湾）の後の最初の水の点」に直して `runs/p7-kuroshio-v2`
に流し直した。値・許容・他の断面は変えていない（KTV1・KTV2・PCM-1・PN の数は両方で同じ）。

**判定（年平均の場）**：

| 記号 | 断面 | モデル | 許容 | 文献 | 合う |
|---|---|---|---|---|---|
| J1 | KTV1 の核の速さ | 0.75 m/s | 0.7–1.4 | ~1 | ✓ |
| J2 | KTV2 の核の速さ | 0.82 m/s | 0.84–1.68 | ~1.2 | ✗（わずかに下） |
| J2 | KTV3 の核の速さ | 0.89 m/s | 0.84–1.68 | ~1.2 | ✓ |
| J3 | PCM-1 の核の速さ | 0.83 m/s | 0.7–1.4 | 1.0 | ✓ |
| J4 | PN の核の速さ | 0.90 m/s | 0.42–0.84 | 0.6 | ✗（上） |
| J5 | 核の位置（岸から） | KTV1 54・KTV2 21・KTV3 25 km | 12–103 km | — | ✓ |
| J6 | PN の核の下の水深 | 948 m | 200–1,200 m | 500（表層）・1,200（亜表層） | ✓ |

月ごとの幅（核の速さ）：KTV1 0.59–0.89、KTV2 0.60–1.01、KTV3 0.67–1.07、PCM-1 0.69–0.99、PN 0.80–1.04 m/s。

**診断**：
- 0.5 m/s の帯の幅（年平均）：KTV1 77 km（岸側の端 22 km）、KTV2 77 km（7 km）、KTV3 55 km（8 km）、PCM-1 99 km（10 km）、PN 76 km。
  月ごとの KTV1 は 49–100 km。文献の幅（< 100 km、KTV1 の本流 93–140 km：定義が違う）と桁は同じ。
- 運ばれた（出航の 1,782 セル）：セルの位置で 0.5 m/s を超える割合は年平均の場で **17 %**、月ごとに 6 %（1 月）〜33 %（7 月）。
  東へ最初に 0.5 m/s を超える点までの中央値は 19 km（月ごとに 6–29 km）、10 km 以内に帯があるセルは 30 %、300 km 以内に無い
  セルは 6 %。観測では漂流ブイの 93 % が運ばれた（L8）。
- 岸の法線の流れ（陸から 10 km 以内の水のセル、年平均の場、正が岸向き）：
  - 台湾の出航のセル：中央値 −0.03 m/s（沖向き）、岸向き > 0.05 m/s が 25 %、沖向き < −0.05 m/s が 40 %、岸から 3 km 以内でも
    岸向き > 0.05 m/s が 24 %。法線の成分の平均の大きさは沿岸の成分の 0.57 倍。
  - 中・南琉球：> 0.05 m/s は 6 %（流れ自体が弱い）。北琉球（トカラ・大隅）：岸向き 39 %、沖向き 39 %、比 0.87。
  - 月ごとの台湾の岸向き > 0.05 m/s は 22 %（冬）〜33 %（7 月）。

### 13.5 読み（事実と仮説を分けて）

- **観測事実**：場の黒潮の核の位置（J5・J6）は文献の幅に入る。核の速さは台湾の東で文献の平均の 0.68–0.75 倍（KTV1 0.75/1.0、
  KTV2 0.82/1.2、KTV3 0.89/1.2、PCM-1 0.83/1.0）で、許容の下の側（一つは外）。東シナ海の PN では逆に 1.5 倍（0.90/0.6）。
  「場の黒潮が一様に弱い」とは言えない（台湾の東はやや弱く、東シナ海はやや強い）。
- **観測事実**：出航のセル（岸から 10 km 以内）の大半は 0.5 m/s の帯の岸側（帯の岸側の端は岸から 7–22 km）にあり、セルの位置で
  帯の中にあるのは 17 %。
- **実装から直接導かれる性質**：15′ のセル値の双一次の場は岸で法線の流れを 0 にしない。台湾の出航のセルの 25 %、北琉球の岸の
  39 % で岸向きが 0.05 m/s を超える（物理の条件では岸で 0）。§11.4 の仮説 3 の前提（法線の流れが 0 でない）は、この量では
  確かめられた。
- **検証済みの因果関係**：無い（場の構造と比較の不一致の因果は、場を変えて比べないと確かめられない）。
- **未検証の仮説**：
  1. 「運ばれた」が少ない（33–48 % 対 93 %）のは、黒潮の強さより、出航の点と本流の間の岸側の遅い帯（7–22 km）による。
     Kaifu 2020 のブイは「released in or passed by the start areas」で、黒潮に乗って通り過ぎたブイも数えているので、観測の
     分母は本流の中のブイに偏りうる（標本の取り方の違い：§12.2 の Kaifu の文、全文）。
  2. 6 時間・1 日以内の早い着岸（`K` = 0 でも 9 %・20 %）は、岸の法線の流れ（上の性質）から来る。
  3. 横切りと中・南琉球への接近が多すぎるのは、15′ の場の岸近くと本流の縁の構造（岸側の遅い帯と法線の流れ）と一様な `σ_u` の
     組み合わせによる。

### 13.6 所有者に決めてほしいこと（モデルを変える方向を示すので、実装せずに止まる）

診断は「場の黒潮の位置と強さは文献の幅の端にあり、岸の近くの構造（法線の流れと遅い帯）と出航の規則が不一致の主な候補」を
示す。選択肢（推奨を先に）：

1. **(推奨) 岸で法線の流れを 0 にする追跡**：細格子の RT0 の流れ（`voyage.py`、`window_flow`、面の流束を保ち岸の法線の流れが
   0：`ocean-currents` ④、実装の性質）を漂流の追跡に使う新しい param（既定は切）。比較の窓（台湾〜琉球）だけなら重さは小さい
   見込み（未測定）。全段の表に使うには計算量を測る必要がある（§6.1 で「全球には重い」とした）。新しい事前登録の後に同じ比較を
   やり直す。
2. **出航の規則を観測の標本に近づける**：Kaifu 2020 の「in or passed by」に合わせ、出航の点を「岸から 10 km 以内を通った粒子」
   （上流から流した粒子のうち出航の区域を通ったもの）にする。比較の定義の変更で、モデルは変えない。ただし結果を見た後の
   定義の変更なので、所有者の判断と新しい事前登録が要る。
3. **場の解像度・製品を替える**（GLORYS の 1/12° を ℓ の補正なしで、または日別の場）：データの取得と `ocean-currents` の段の仕事に
   なる（日別は §5.3 で約 30 倍の大きさ）。黒潮の強さの差（台湾の東 0.7 倍、PN 1.5 倍）はこの方向の材料だが、地域の当てはめに
   ならないよう全球の規則で決める必要がある。
4. **何もしない**：漂流の版は保留のまま（§12.10 の (3)）、案 E は上限の版 (c) で進める。

どれも結果に合わせて値を選ぶことはしない。1 と 2 は組み合わせられる（1 はモデル、2 は比較の標本）。

## 14. 漂流の追跡を面の流れ（RT0）で読む（2026-12-19、ブランチ `p7-drift`、事前登録）

所有者の決定（2026-12-19、§13.6 の推奨 1）：**実装の直し**として、漂流の粒子が航海と同じ面の流れ（細格子の RT0、岸の面で
`Q·n` = 0）を読むようにする。§13.6 の推奨 2（出航の規則）は**承認されていない**：出航の規則は今のまま。

### 14.1 実装（実装の性質）

- `eranshahr.ocean.drift.FaceFlowField`：`voyage.FaceFlow` を包むだけの場。速さは `FaceFlow.velocity` そのもの（東の成分は
  西・東の面の間で一次、北の成分は南・北の面の間で一次）。新しい補間は書いていない。水でないセル・窓の外・値の無い水では 0
  （`GridField` と同じ扱い）。
- 面の流れは `globalfield.window_flow` で作る（`scripts/ocean7_straits.py` と同じ入力：キャッシュの全球の系と `phi`、GLORYS の
  参照、15″ の海の mask）。0 m の era、`ℓ` = 200 km、月ごと。窓は 118–136°E、19–36°N（15′ のセルの整数倍、`p7_sea.FACE_BOX`）。
  黒潮の箱（§10.3）と出航・接近の区域を含む。
- `scripts/p7_sea.py drifter --field faces`（既定は `cells`：今の 15′ のセル値の双一次で、結果は前と同じ）。粒子の流れ・
  「運ばれた」の判定の速さは面の流れから読む。`edge`・`core` の行（`kuroshio_rows`）と場の最大の速さの診断は前と同じ 15′ の
  セルの場から取る（診断だけ）。
- 着岸の規則は今のまま（刻みの中点か終点が 60″ の mask で陸）。60″ の mask と 15″ の面の流れの水は一致しないことがある。
  面の流れで水でない点では流れは 0（乱れだけで動く）。その割合を出航のセルについて月ごとに記録する（診断）。
- 試験（`tests/ocean/test_face_drift.py`）：岸の面で法線の速さが 0（岸の手前 `ε` セルで速さ ≤ `ε` × 最大）、同じ東向きの流れで
  セル値なら着岸し面の流れなら岸の手前で止まる、一様な流れを再現（追跡も一様な流れの場と 1e-12° で一致）、航海の流れ
  （`FaceFlow.velocity` と RT0 の式）と標本の点で一致。

**計算量（実測、1 プロセス）**：

| 項目 | セル値（`GridField`） | 面の流れ（`FaceFlowField`） |
|---|---|---|
| 場を読む（1 点） | 121 ns | 152 ns |
| 追跡の 1 粒子・1 刻み（`K` = 5,000、`T_L` = 2.5 日、100,000 粒子、24 刻み） | 0.43 µs | 0.44 µs |
| 準備 | — | 全球の系の組み立てと参照の読み込み 37 秒（1 海面に 1 回）、窓 1 か月 14–15 秒、RSS 1.9 GB |

- 比較（§12.8 の 6,000 粒子 × 12 組）なら、準備は 1 回 37 秒 + 12 か月 × 15 秒（12 か月の窓を全部持つ：約 3.5 GB）。粒子の
  追跡は前と同じ 1 組 60–70 秒の桁。
- **全段の表の見積もり**（未実施、所有者に尋ねてから）：今の表（0 m、`K` = 5,000）は 6,100 万粒子 × 168 刻み ≈ 1.0 × 10¹⁰
  粒子・刻みで 2,709 秒。粒子の費用はほぼ同じ（+2 %）。重いのは場：15″ の全球は 86,400 × 43,200 セルで、1 か月の面の流れは
  float64 で約 60 GB、メモリに載らない。窓（18° × 17°、約 1,800 万セル、14 秒、約 0.3 GB）に分けると全球で約 210 窓、海だけで
  約 140 窓 → 1 か月約 35–50 分、12 か月 × 4 era 海面で約 28–40 時間（1 プロセス）。保存すると float32 で 1 か月約 30 GB、全体で
  約 1.4 TB（作らずに窓ごとに追跡するなら保存は要らないが、粒子が窓を出る扱い（重なりのある窓、窓の切り替え）と日付変更線を
  またがない窓の制限（`window_flow`）を新しく作る必要がある）。

### 14.2 事前登録（§12.8 と同じ、場の読み方だけが違う）

- 比較・許容・定義は §12.8 のまま：判定は `line` だけ、`edge`・`core`（50 km）は診断。「運ばれた」は粒子の位置の速さが
  0.5 m/s を超えた（速さは粒子が読む場、つまり面の流れから）。`K` 主 5,000、`T_L` 主 2.5 日（帯 1.7・3.7）、感度の `K` は
  {0, 2,000, 5,000, 15,000}。三つの割合（横切った・中・南琉球 20 km・北琉球 20 km、分母は運ばれた粒子）がどれも観測
  （4.4 %・2.6 %・7.0 %）の 1/3 倍から 3 倍の中なら「通る」。判定は主（`K` = 5,000、`T_L` = 2.5 日、`line`）だけ。
- 出航のセル、12 か月 × 500 粒子、20 日、`α` = 0、`v_p` = 0、種 0、刻み 1 h、0 m の era の場（`ℓ` = 200 km）：§12.5 のまま。
  乱数の流れも同じ鍵（場だけが違う）。
- 通らなければ、値・定義・場を替えずにそのまま記録し、何も変えない。通れば、`α`・`v_p` と全段の表は所有者に尋ねてから。

**予想**（実行の前に書く、未検証の仮説）：

1. 早い着岸（主の組、6 時間以内）は 14.2 % から下がる（岸向きの法線の流れが無くなるため）。`K` = 0 の 6 時間以内（9.1 %）は
   大きく下がる（目安：半分未満）。
2. 「運ばれた」は大きくは変わらない（48 % 前後、±10 ポイント）。岸側の遅い帯（7–22 km、§13.4）は場の形で、面の流れでも
   残る。岸の近くでは面の流れのほうが遅い（法線の成分が岸へ 0 に落ちる）ので、少し下がるかもしれない。
3. 横切った（`line`）と中・南琉球への接近は少し下がるが、主は**通らない**見込み（中・南琉球が 7.9 % を超えたまま）。
   §13.5 の仮説 3 のうち、岸の法線の流れの寄与は小さく、遅い帯と一様な `σ_u` の寄与が大きいと見る。

**実行**（新しい run dir `data/cache/runs/p7-drift-face/`、メモリのため 1 プロセスずつ順に）：

```
for c in line edge core; do
  uv run python scripts/p7_sea.py drifter --K 0 2000 5000 15000 --TL 1.7 2.5 3.7 \
      --crossing $c --field faces --reports runs/p7-drift-face --name drifter-face-$c.json
done
```

### 14.3 結果（2026-12-19、§14.2 のとおり、`data/cache/runs/p7-drift-face/drifter-face-{line,edge,core}.json`）

各組 6,000 粒子（12 か月 × 500）、20 日。1 回 330–380 秒（準備 39 秒、月の窓 16–21 秒 × 12）。値・定義・場は §14.2 から何も
変えていない。

**判定（主：`K` = 5,000、`T_L` = 2.5 日、`line`、面の流れ）：通らない**。

| 割合（分母は運ばれた 3,054 粒子 = 51 %） | 面の流れ | セル値（§12.9） | 観測 | 許容 | |
|---|---|---|---|---|---|
| 横切った（`line`） | 14.8 % | 13.9 % | 4.4 % | 1.5–13.2 % | ✗ |
| 中・南琉球 20 km | 10.9 % | 11.2 % | 2.6 % | 0.9–7.9 % | ✗ |
| 北琉球 20 km | 5.1 % | 5.4 % | 7.0 % | 2.3–21.1 % | ✓ |

**感度（判定しない、主を選び直さない）**：横切った（`line`）/ 中・南琉球 / 北琉球、%。

| `K` \ `T_L` | 1.7 日 | 2.5 日 | 3.7 日 |
|---|---|---|---|
| 0（診断） | 13.5 / 5.1 / 2.0 | 14.2 / 5.4 / 1.4 | 14.2 / 5.7 / 2.3 |
| 2,000 | 11.1 / 5.6 / 6.0（三つとも許容の中） | 10.7 / 5.7 / 6.0（同） | 10.7 / 5.3 / 5.5（同） |
| 5,000（主の行） | 15.8 / 11.4 / 4.6 | **14.8 / 10.9 / 5.1** | 13.8 / 9.7 / 5.8 |
| 15,000 | 26.8 / 22.9 / 3.3 | 24.2 / 20.4 / 3.6 | 22.0 / 20.8 / 4.9 |

**診断（判定しない）**：
- 横切った（主の組）：`edge` 35.9 %（セル値 35.8 %）、`core` 47.6 %（51.1 %）。`K` = 0：`edge` 20.5 %、`core` 29.4 %。
- 運ばれた：`K` = 0 で 41 %（セル値 33 %）、2,000 で 48 %、5,000 で 51 %（48 %）、15,000 で 51 %（48 %）。観測 93 %。
- 着岸（全 6,000 粒子のうち）：主の組で 6 時間以内 14.1 %（セル値 14.2 %）、1 日以内 33.9 %（31.5 %）、20 日以内 58 %（55 %）。
  `K` = 0 では 6 時間以内 5.5 %（9.1 %）、1 日以内 12.6 %（19.5 %）、20 日以内 38 %（49 %）。
- 出航のセル：面の流れで水でない点 1.1 %（全月）。位置の速さが 0.5 m/s を超える割合は面の流れで 12–26 %、セル値で 6–33 %
  （月ごと、平均 17.7 % 対 17.1 %）。

**予想との照合**（§14.2 の予想、事前に書いたもの）：
1. 早い着岸：`K` = 0 では 9.1 → 5.5 %（下がったが、目安の「半分未満」には届かない：0.60 倍）。主の組では 14.2 → 14.1 % で
   **下がらなかった**（予想は外れ）。
2. 運ばれた：48 → 51 %（±10 ポイントの中、予想どおり）。
3. 主は通らない（予想どおり）。ただし横切ったは 13.9 → 14.8 % と**上がった**（「少し下がる」は外れ）。中・南琉球は 11.2 →
   10.9 %。

**読み**（観測事実と仮説を分けて）：
- **観測事実**：場を面の流れに替えても、主の三つの割合の変化は 1 ポイント以内で、判定は変わらない。`K` を替えたときの変化
  （2,000 と 5,000 の間で横切った 4 ポイント、中・南琉球 5 ポイント）より小さい。
- **観測事実**：`K` = 0 では、面の流れで早い着岸が減り（6 時間 9.1 → 5.5 %、20 日 49 → 38 %）、運ばれたが増えた（33 → 41 %）。
  `K` = 5,000 ではこの差がほぼ消える。
- **検証済みの因果関係**（場だけを替えた比べなので、この比べの中で）：岸の法線の流れを 0 にすると、乱れの無い（`K` = 0）粒子の
  早い着岸は約 4 割減る。主の組（`K` = 5,000）の比較の失敗は、セル値の岸の法線の流れによるものではない。
- **実装から直接導かれる性質**：乱れ（`σ_u` = 0.15 m/s、`K` = 5,000・`T_L` = 2.5 日）は岸の近くでも一様なので、岸の法線の流れ
  （0.05 m/s を超えるのは出航のセルの 25 %、§13.4）より大きく、主の組の早い着岸は乱れが決める。
- **未検証の仮説**：§13.5 の仮説 1（岸側の遅い帯と観測の標本の違い）と、一様な `σ_u` が黒潮の中で大きすぎること（§12.9 の (2)）が
  残る候補。どちらもこの比べでは確かめていない。

§14.2 のとおり、値・定義・場を何も替えず、このまま記録する。漂流の表は作らない。面の流れの param は既定で切のまま残す。

### 14.4 同一性と検査

- `make check`：1,494 passed（42 deselected）。
- 地域の 4 つ（`data/cache/runs/p7drift2-id-regional`、`PYTHONHASHSEED=0`）：`p7m-id-merged` とも、main の新しい基準
  `p7fix-id-regional` とも IDENTICAL。
- 全球の種 0（`data/cache/runs/p7drift2-id-world`）：main の新しい基準 `p7fix-id2-world`（`p7-fix.md` §9.7 の決定）と
  members/seed-0・aggregate とも IDENTICAL。`p7m-id-world` とは違う（全ての表）。main（5045388）を取り込んだことで p7-fix の
  場の鍵の変更が入ったため。取り込む前のコード（§12.7）では `p7m-id-world` と IDENTICAL だった。

## 15. 一様な乱れを curl noise に替える（2026-12-19、ブランチ `p7-drift`、事前登録）

所有者の決定（2026-12-19、設計は書かれたとおり承認）：一様な乱れ（random flight）を、発散の無い curl noise の場に替える
param（既定は切）。**同じ漂流ブイのデータ（Kaifu et al. 2020）への 3 回目の試み**である（1 回目 §11.3 の乱歩、2 回目 §12.8 の
random flight とセル値、§14 は同じ random flight で場を面の流れに替えたもの）。試みを重ねるほど、たまたま通る見込みは
上がる。判定はこの節の事前登録だけで行い、結果を見た後で値を動かさない。

### 15.1 文献（DOI は Crossref で確認 2026-12-19）

| 文献 | 読んだ所 | この節で使うこと | ラベル |
|---|---|---|---|
| Perlin 2002, *ACM TOG* 21(3):681–682（10.1145/566654.566636） | 全文（著者の公開 PDF、2 頁）§2・§3 | 格子点の勾配を置換 `P` で選ぶ雑音。補間の重みを `6t⁵−15t⁴+10t³` に（§3：「has zero first and second derivatives at both t=0 and t=1」）。勾配は立方体の中心から辺への 12 方向、「chosen by using the result of P, modulo 12」。16 方向への水増しは速さのため | 支持（作り方） |
| Bridson, Hourihan & Nordenstam 2007, *ACM TOG* 26(3):46（10.1145/1276377.1276435、Crossref の著者名は "Houriham"） | 全文（著者の公開 PDF）§2.1・§2.2・§2.4 | 2 次元の流れ `v = (∂ψ/∂y, −∂ψ/∂x)`（式 2）は発散が無い（§2.1：「No sources or sinks」）。境界では `ψ` を距離 `d` の ramp で 0 へ（式 3）。ramp は `15/8 r − 10/8 r³ + 3/8 r⁵`（式 4）。幅は「when using noise with length scale L, it makes sense to set d0 = L」（§2.4）。振幅を変えたいときは速さではなく `ψ` に掛ける（§2.3） | 支持（作り方）。海の物理としては【仮置】（映像の手法） |
| Oh, Zhurbas & Park 2000, *JGR Oceans* 105:6483–6492（10.1029/2000JC900002） | 要旨（Crossref） | 北西太平洋：拡散 (2.3–15.1)×10⁷ cm²/s、時間の尺度 1.7–3.7 日、空間の尺度 18–62 km（「integral timescale and space scale」）。`L ≈ Ri`、`k = u Ri` | 範囲だけ |

**矛盾・注意（解かずに書く）**：
- Oh 2000 の尺度は漂流ブイから取った**ラグランジュ**の積分の尺度である。この節の雑音は**オイラー**の場で、平均の流れに運ばれ
  ない（所有者の設計）。オイラーの `L`・`T` をラグランジュの値に置くのは【仮置】で、文献の支持は無い。
- 主の組は互いに合う：`σ_u T` = 0.152 m/s × 2.5 日 = 32.9 km。これは 18–62 km の幾何の中 33.4 km に近い（`k = u Ri` の形）。

### 15.2 実装（実装の性質）

- `eranshahr.ocean.curlnoise`。
  - `improved_noise`：Perlin 2002 の雑音を 3 次元で（2 つは空間、1 つは時間）。値と微分を**解析的に**返す（差分は使わない）。
    差分との差は 1e-8 以下（試験）。勾配は `P` modulo 12。16 方向に水増しすると、`y` の微分の分散が `x` より 4 % 大きくなった
    （測定）ので、水増しはしない。
  - `CurlNoise`：球面の流れ関数 `ψ` から `u = (1/R)∂ψ/∂φ`、`v = −(1/(R cos φ))∂ψ/∂λ`。どんな `ψ` でも球面の発散は 0 になる。
    雑音は基準の緯度 `φ0` = 27.5°（面の流れの窓の中央）で縮めたメルカトルの座標で読むので等方である。長さの尺度は
    `ℓ cos φ / cos φ0`（19–36°N で ±9 %）。速さの振幅は `ψ` に `cos φ / cos φ0` を掛けて緯度によらず一定にする（その微分も式に
    入れる）。
  - `CoastRamp`・`coast_ramp`：60″ の mask（着岸の判定と同じ）のセルの中心に `r = ramp(d / d0)`（Bridson 式 4）を置き、双一次で
    読む（微分も双一次の式から）。
    - `d` は水のセルの中心から最も近い陸のセルの中心までの距離から √2 セルを引いた値。陸と、陸の 8 近傍は `r` = 0。窓の端までの
      距離のほうが小さければそれを使う（場は窓の外で 0、面の流れも 0）。
    - このため陸のセルとその縁で `ψ` は**ちょうど 0** になり、そこで雑音の速さは 0、岸の法線の速さも 0 になる。面の流れ
      （`--field faces`）と足すと、岸で `Q·n` = 0 が全体で成り立つ。
    - 代わりに、岸から 1 セル強（約 2.6 km）の帯では雑音が全く無い。Bridson の ramp は岸で 0 を横切るだけで、接線の速さは残る。
      格子の mask で厳密に 0 にするための違いである。
- 定数（`NOISE_SIGMA` 0.7060、`NOISE_LENGTH` 0.5172、`NOISE_TIME` 0.5193、格子の単位）は 256 個の置換 × 40,000 点で測った
  （シード 20261219）。
  - `L` は縦の積分の長さ `∫₀² f(r) dr`（`f` は東の速さの東向きのずれの相関。2 格子以上離れると角の共有が無く 0）。`T` は定点の
    積分の時間。
  - 2 次元の非圧縮の場では横の相関の積分は 0 になるので、縦を使う。
  - 置換ごとの `T` のばらつきは大きい（標準偏差 9 %）。時間の軸は最後に `P` に入るので、隣の時間の格子点が `P` の隣り合う項を
    使うためである。`L` は 1.3 %。
  - 最初に 12 置換で測った `T` 0.541 は標本の偏りだった（256 置換で 0.519）。この測定は比較の前で、結果は見ていない。
- 試験（`tests/ocean/test_curl_noise.py`、8 件）：
  - 解析の微分；
  - 定数の再測定（32 置換）；
  - 場の `σ_u`・`L`・`T` が目標と合う（24 実現、3 %・6 %・8 % 以内）；
  - 発散：ramp の格子線を除く点で `σ/L` の 1e-6 未満。格子線をまたぐ小さな正方形の正味の流束は総流束の 1e-4 未満（求積の誤差）；
  - 陸のセルの内と縁で速さがちょうど 0；
  - 面の流れとの和も陸で 0；
  - 一様な流れ 0.5 m/s と雑音で、雲の中心は 5 日で `U t` の 5 % 以内；
  - 空間で振幅が変わっても（島のある閉じた海盆）一様な雲は一様のまま（分散指数 < 1.5）。速さそのものに ramp を掛けた場
    （発散あり）は 2 倍超に偏る。
- **時間の刻み**：
  - 陽的 Euler（今の追跡）は渦の中で外へらせんを描き、粒子を渦の縁に集める（積分の誤差）。
  - 主の組の値（`σ_u` 0.152、`L` 33.4 km、`T` 2.5 日）で、閉じた海盆に一様に置いた雲を 1 時間刻みで 20 日追うと、分散指数は
    Euler で 1.83・1.17（2 実現）、陽的中点法（RK2）で 0.87・0.94（600 秒の RK2 で 0.78・1.05）。
  - そこで curl noise の実行は、平均の流れと雑音の和を**陽的中点法**で 1 時間ごとに進める。着岸の規則は同じ（その刻みの変位の
    中点か終点が 60″ の mask で陸）。
  - 刻みの方法を替えたことの効きを分けるため、雑音 0（`σ_u` = 0）・中点法の組を診断として流す（§14 の `K` = 0 は Euler）。
- `scripts/p7_sea.py drifter --curl`（既定は切）。設定は `CURL_SETTINGS`。
  - 出航の点は §12.8・§14 の主の組と同じ乱数の流れ（`drifter-flight`、`K=5000`、`TL=2.5`、月）から取る。続けて同じ流れから
    10 個の実現（置換と、3 つの軸のずれ）を引く。各実現に 50 粒子。
  - どの設定も同じ出航の点と同じ実現を使う（共通の乱数）。結果は 6,000 粒子をまとめて数える（12 か月 × 10 実現の平均と同じ重み）。

- 動作の確かめ（比較ではない）：20 粒子・2 実現・1 日・2 設定で 1 回流した（`data/cache/runs/p7-drift-smoke/curl-smoke.json`）。
  出力の形だけを見た。割合は見ていない。

### 15.3 事前登録

- **条件**：§12.8・§14.2 のまま。
  - 判定は `line` だけ。`edge`・`core`（50 km）は診断。
  - 「運ばれた」＝平均の流れ（面の流れ）の速さが 0.5 m/s を超えた。
  - 出航の規則・12 か月 × 500 粒子・20 日・`α` = 0・`v_p` = 0・種 0・刻み 1 h・0 m の era の場（`ℓ` = 200 km）・**面の流れは入**。
  - 許容：三つの割合（横切った・中・南琉球 20 km・北琉球 20 km、分母は運ばれた粒子）がどれも観測（4.4 %・2.6 %・7.0 %）の
    1/3 倍から 3 倍の中なら「通る」。
- **値**（`CURL_SETTINGS`）：

| 量 | 主 | 帯（感度だけ、判定しない） | ラベル |
|---|---|---|---|
| `σ_u`（1 成分の rms） | √(5,000 / 2.5 日) = 0.1521 m/s（前の主と同じ） | √(2,000 / 2.5 日) = 0.0962、√(15,000 / 2.5 日) = 0.2635 m/s（前の `K` の帯） | 範囲だけ（Oh 2000 の `K` と `T` から √(K/T) = 0.085–0.32 m/s）、主の値は【仮置】 |
| `L`（縦の積分の長さ） | √(18 × 62) = 33.41 km | 18、62 km | 範囲だけ（Oh 2000、ラグランジュの値をオイラーに置くのは【仮置】） |
| `T`（定点の積分の時間） | 2.5 日（前の主と同じ） | 1.7、3.7 日 | 範囲だけ（Oh 2000、同上） |
| ramp の幅 `d0` | `L`（各設定の `L`） | — | Bridson 2007 §2.4 の勧め（作り方として支持、海としては【仮置】）。合わせて動かさない |
| 実現の数 | 1 か月に 10（各 50 粒子） | — | 【仮置】 |
| 診断 | `σ_u` = 0（雑音なし、中点法） | — | — |

  帯は一つずつ端に動かす（他は主のまま）。`T` の帯では `σ_u` を固定するので、同等の `K = σ_u² T` は 3,400・7,400 m²/s になる。
- **判定**：主（`σ_u` 0.1521 m/s、`L` 33.41 km、`T` 2.5 日、`line`、面の流れ）だけ。
- 通らなければ、値・定義・場を替えずにそのまま記録し、何も変えない。通れば、`α`・`v_p` と全段の表は所有者に尋ねてから。

**予想**（実行の前に書く、未検証の仮説）：
1. 黒潮（~1 m/s）に乗った粒子は `L` の大きさの渦を数時間で通り過ぎる。そのため本流を横切る実効の拡散は `σ_u² L / U` ≈
   0.023 × 33,400 / 1 ≈ 800 m²/s の桁に落ちる（random flight の 5,000 の数分の一）。本流の外の遅い所（`U` ~0.2 m/s）では
   一様な乱れに近い。
2. よって主の横切った（`line`）と中・南琉球は §14 の主（14.8 %・10.9 %）より下がり、`K` = 2,000 の行（10.7 %・5.7 %・6.0 %）に
   近づく。目安：横切った 8–13 %、中・南琉球 4–9 %、北琉球 3–8 %。**通るか通らないかは五分五分**と見る（中・南琉球が 7.9 % の
   上限の近く）。
3. 岸から `L` の幅で雑音が弱まるので、早い着岸（6 時間以内）は §14 の主（14.1 %）より大きく下がり、雑音 0 の値（§14 の
   `K` = 0 で 5.5 %）に近づく（目安 8 % 未満）。
4. 出航の点（岸から 10 km 以内）では雑音が弱いので、「運ばれた」は §14 の主（51 %）と雑音 0（41 %）の間（目安 42–50 %）。
5. 雑音 0・中点法の診断は §14 の `K` = 0（Euler）と 2 ポイント以内で同じ（刻みの方法の効きは小さい）。

**実行**（新しい run dir `data/cache/runs/p7-drift-curl/`、1 プロセスずつ順に）：

```
for c in line edge core; do
  uv run python scripts/p7_sea.py drifter --curl --crossing $c --field faces \
      --reports runs/p7-drift-curl --name drifter-curl-$c.json
done
```

### 15.4 結果（2026-12-19、§15.3 のとおり、`data/cache/runs/p7-drift-curl/drifter-curl-{line,edge,core}.json`）

各組 6,000 粒子（12 か月 × 10 実現 × 50 粒子）、20 日、8 組。1 回 545–655 秒。値・定義・場・刻みは §15.3 から何も変えていない。

**判定（主：`σ_u` 0.1521 m/s、`L` 33.41 km、`T` 2.5 日、`line`、面の流れ）：通る**。ただし北琉球は下限のすぐ上。

| 割合（分母は運ばれた 3,163 粒子 = 52.7 %） | curl noise | §14（random flight、面） | 観測 | 許容 | |
|---|---|---|---|---|---|
| 横切った（`line`） | 9.6 %（303） | 14.8 % | 4.4 % | 1.5–13.2 % | ✓ |
| 中・南琉球 20 km | 3.5 %（110） | 10.9 % | 2.6 % | 0.9–7.9 % | ✓ |
| 北琉球 20 km | 2.40 %（76） | 5.1 % | 7.0 % | 2.33–21.1 % | ✓（下限は 73.8 粒子：差は 2 粒子） |

北琉球の 76 粒子の二項の標準誤差は約 ±9 粒子（±0.27 ポイント）で、下限との差（0.07 ポイント）はその 1/4 である。

**感度（判定しない、主を選び直さない）**：横切った（`line`）/ 中・南琉球 / 北琉球 %、運ばれた %。

| 設定 | 横切った / 中・南 / 北 | 運ばれた | 許容 |
|---|---|---|---|
| 雑音 0（診断、中点法） | 12.9 / 5.5 / 2.0 | 41.5 | 北が外 |
| `σ_u` 0.0962（`K` 2,000 相当） | 11.3 / 4.6 / 2.3 | 47.5 | 北が外（2.3 < 2.33） |
| **主** | **9.6 / 3.5 / 2.4** | **52.7** | **三つとも中** |
| `σ_u` 0.2635（`K` 15,000 相当） | 8.4 / 3.3 / 1.8 | 61.6 | 北が外 |
| `L` 18 km | 10.9 / 3.5 / 1.9 | 50.4 | 北が外 |
| `L` 62 km | 9.1 / 4.0 / 3.1 | 54.4 | 三つとも中 |
| `T` 1.7 日 | 10.1 / 3.8 / 2.8 | 52.9 | 三つとも中 |
| `T` 3.7 日 | 9.9 / 3.7 / 2.1 | 52.6 | 北が外 |

**診断（判定しない）**：
- 横切った（主）：`edge` 14.4 %、`core` 21.7 %（§14 の主は 35.9 %・47.6 %）。雑音 0 では `edge` 20.1 %、`core` 29.2 %。
- 着岸（主、全 6,000 粒子のうち）：6 時間以内 4.3 %（§14 の主 14.1 %）、1 日以内 10.3 %（33.9 %）、20 日以内 30 %（58 %）。
  どの設定でも 6 時間以内 4.2–4.5 %、1 日以内 9.9–10.5 % で、雑音の強さによらない。
- 雑音 0・中点法 対 §14 の `K` = 0（Euler）：横切った 12.9 対 14.2 %、中・南 5.5 対 5.4 %、北 2.0 対 1.4 %、運ばれた 41.5 対
  41.2 %、6 時間以内の着岸 4.5 対 5.5 %。

**予想との照合**（§15.3）：
1. 本流の中の実効の拡散が落ちるという仕組みは、この比較では確かめていない（粒子ごとの分散を測っていない）。
2. 横切った 9.6 %：目安 8–13 % の中で当たり。中・南琉球 3.5 % は目安 4–9 % より下（外れ）。北琉球 2.4 % は目安 3–8 % より
   下（外れ）。「五分五分」は通る側に出たが、北琉球が下限のすぐ上である。
3. 早い着岸 4.3 %（目安 8 % 未満）：当たり。
4. 運ばれた 52.7 %：目安 42–50 % より上（外れ）。
5. 刻みの方法の効き：横切った 1.3 ポイント、北 0.6 ポイント、着岸 1.0 ポイントで、2 ポイント以内（当たり）。

**読み**（観測事実と仮説を分けて）：
- **観測事実**：主は三つの割合が許容の中。同じデータへの 3 回目の試みである。北琉球は下限の 2 粒子上で、標本の誤差の中にある。
  感度の 7 組のうち 3 組（主・`L` 62 km・`T` 1.7 日）で三つとも中。外れる組は全て北琉球が下限の下（1.8–2.3 %）。
- **観測事実**：random flight（§14）と比べ、横切った・中・南琉球・早い着岸がどれも大きく下がった（14.8 → 9.6、10.9 → 3.5、
  14.1 → 4.3 %）。北琉球も下がった（5.1 → 2.4 %）。運ばれたは少し上がった（51 → 53 %）。
- **観測事実**：雑音の強さ（`σ_u` 0.096–0.264）を替えても、早い着岸はほぼ同じ（4.2–4.5 %）。雑音 0 とも同じ。
- **実装から直接導かれる性質**：
  - 岸から約 2.6 km は雑音が 0 で、`L` の幅で弱まる。そのため岸の近くの粒子の動きは平均の流れが決め、雑音は岸へ粒子を押さない
    （速さが岸の法線で 0）。早い着岸が雑音によらないのはこの形のとおりである。
  - 粒子は 10 実現 × 12 か月の場を共有し、出航の点も設定の間で同じ（共通の乱数）。設定の間の差は、同じ粒子を違う場で動かした
    差である。
- **検証済みの因果関係**（主と雑音 0 の比べで、同じ出航の点の中で）：雑音を足すと、「運ばれた」は 41.5 → 52.7 % に増え、横切ったは
  12.9 → 9.6 %、中・南琉球は 5.5 → 3.5 % に下がった。random flight（§14）からの差は、乱れの形（岸での扱いと空間の構造）を替えた
  ことと、刻みの方法を替えたことを合わせたもの。刻みの方法だけの効きは診断から 1–2 ポイントで、差の大部分は乱れの形による。
- **未検証の仮説**：
  1. 中・南琉球への接近が減ったのは、岸近くで乱れが粒子を岸へ押さなくなったため。
  2. 本流の中で実効の拡散が落ちる（`σ_u² L / U`）ため、本流から外へ出る粒子が減った。
  3. 北琉球が少ないのは、20 km の接近の判定が、本流の東へ流れる粒子の数に敏感なため。

**計算量（実測、1 プロセス）**：
- 1 粒子・1 刻み（中点法、面の流れ＋curl noise、100,000 粒子をまとめて）：1.73 µs。面の流れだけの Euler は 0.35 µs、random flight
  （§14.1）は 0.44 µs。curl noise の場を読むのは 1 点 1.1 µs で、中点法なので 2 回読む。
- 比較では 50 粒子ずつ実現ごとに読むので、呼び出しの費用で遅い（1 点 5.9 µs）。
- ramp の作成：窓（18° × 17°、60″、110 万セル）で 4 秒。
- **全段の表の見積もり**（未実施、所有者に尋ねてから）：
  - 今の表は 1.0 × 10¹⁰ 粒子・刻みで、0.44 µs なら 45 分。1.73 µs なら約 4.8 時間（1 海面・1 組）。
  - これに §14.1 の面の流れの窓（全 era 海面で 28–40 時間、メモリに載らないので窓ごと）が加わる。
  - さらに全球の ramp：60″ で 2.3 億セル、1 海面・1 `L` で約 15 分、float32 で約 0.9 GB。
  - 窓をまたぐ粒子の扱いは §14.1 のとおりまだ無い。

§15.3 のとおり、通ったので `α`・`v_p` と全段の表は所有者に尋ねてから始める。今は何も始めない。値・定義は替えない。

### 15.5 同一性と検査

- `make check`：1,502 passed（42 deselected）。
- 地域の 4 つ（`data/cache/runs/p7drift3-id-regional`、`PYTHONHASHSEED=0`）：`p7m-id-merged` と IDENTICAL。
- 全球の種 0（`data/cache/runs/p7drift3-id-world`）：`p7fix-id2-world` と members/seed-0・aggregate とも IDENTICAL。

### 15.6 所有者の決定（2026-12-19、§15.4 の後）

- §15.4 の結果を**通ったと受け入れる**。種を替えた再現の比較はしない。乱れの値の細かい調整もしない（所有者：ここで細かく合わせても
  益が無い）。
- **curl noise ＋ 面の流れの漂流**を次の段（`α`・`v_p` と全段の表）の漂流の模型にする。コードでは表ができるまで既定は切のまま。
- 次の版の候補として記録だけする（今は何もしない）：
  1. 岸から約 2.6 km の帯では接線の雑音も消える（Bridson の ramp は岸で 0 を横切るだけで、接線の速さは残る）。
  2. 北琉球の割合は許容の下限の端にある（2.40 % 対 2.33 %）。

## 16. 全段の漂流の表の計画（2026-12-19、ブランチ `p7-drift`、重い実行はまだしない）

所有者の指示（2026-12-19）：`α`・`v_p` と全段の表の前に、窓をまたぐ粒子の扱い（または 15″ の全球の面の流れを避ける代わりの形）、
各案の時間・メモリ・ディスク、§10 の海面・`α`・`v_p`、案 E が要る表をまとめた計画をコミットし、推奨つきで報告する。

### 16.1 表に要るもの（§10・§11.5 から、新しい値は置かない）

- **設定の格子**（§10.2）：`α` ∈ {0, 0.02, 0.04}・`v_p` ∈ {0, 0.25, 0.5} の 9 組。乱れは §15 の主（`σ_u` 0.1521 m/s、`L` 33.41 km、
  `T` 2.5 日、`d0` = `L`）だけ（§15.6：帯は表にしない）。粒子 100（出発・目標・月ごと）、7 日、2・4・7 日の区切り、出航は線の
  最初の水から 5 km 沖：§10.2 のまま。
- **主の `α`・`v_p`** は所有者が表（目標の成分に着く割合）と §10.3 の検証を見て決める。到達年代では選ばない（§10.2、§11.5 の 2）。
- **案 E が読む表**（`DriftOutcomes`）：計算した海面ごとに 1 枚（1 設定）、段は最も近い計算済みの海面。意図した航海には主
  （`α*`、`v_p*`）。偶然の漂流の版（`λ_acc`、§10.1）には `v_p` = 0 の表（`α*`）。
- **海面**：§10.2 は「まず 0・−50・−100・−120 m」。§11.5 の 3 は全 151 段の重さを示し、10 m ごとの 16 段か、主の組だけ全段を
  候補にした（未決）。
  - 15″ の海の mask と全球の解（面の流れの元）があるのは、この 4 海面だけである。
  - 他の段は、最も近い era 海面の面の流れと、その段の 60″ の岸（着岸と ramp）を使うことになる。この場合 `Q·n` = 0 は era の岸で
    成り立ち、その段の岸では成り立たない（今のセル値の表と同じ近似）。
- 漂流の表は今の渡海の弧の組で作る。修正の段が弧を作り直したら、作り直す（§11.5 の 6）。

### 16.2 測った量（2026-12-19、1 プロセス、出力は `data/cache/runs/p7-drift-tiles/check.json`）

- **7 日の到達**（代わりの粗い追跡：0 m の 50,838 組 × 10 粒子、7 月、15′ のセル値＋乱歩 `K` 5,000、陸で止まる）：出航点からの最大
  距離は中央 57 km、99.9 % で 543 km、最大 821 km。`v_p` 0.5 m/s で目標へ漕ぐと 131・564・806 km。
  - 通った 5° の区画：911 個（−120 m で 769–860）。1° の区画では 12,428 個。
  - 日付変更線の帯（窓が作れない 180° の両側 0.25°）に入る粒子：0.4–0.6 %。
- **区画の面の流れ**（`p7_sea.era_face_tiles`、5° = 15′ のセル 20 × 20、`window_flow` そのもの）：
  - 1 区画 0.75 秒（25 区画の平均）、float64 で 24.5 MB。era 海面ごとの準備 36–40 秒、月の入力 1–2 秒。RSS 1.4 GB。
  - 隣の区画と共有する面の値は**ビット単位で同じ**（東西 6 組・南北 6 組。窓は 1 セルの halo 付きで作られるため）。
  - §14/§15 の大きな窓との差は最大 1.5e-13 m/s（各区画が自分の角から位置を測る丸め）。
- **読む費用**（1 点）：区画の場 0.50 µs（区画ごとに並べ替えるため）、一つの窓 0.19 µs、curl noise 1.1 µs。
- **1 粒子・1 刻み**：中点法・一つの窓・curl noise で 1.73 µs（§15.4）。区画の場では約 2.35 µs（見積もり：+2 × 0.31）。
- **今の表の大きさ**：0 m は 50,838 組 × 100 × 12 か月 × 168 刻み = 1.02 × 10¹⁰ 粒子・刻み、−120 m は 32,285 組で 0.65 × 10¹⁰。
  1 枚約 45 MB。

### 16.3 窓をまたぐ粒子：作ったもの（実装の性質、既定は切）

- `eranshahr.ocean.drift.TiledFaceField`：区画ごとの `FaceFlow` を、粒子が初めて入ったときに作る。
  - 最も使われていない区画から捨てる（`max_tiles`）。
  - 区画の外（作れない帯）は `fallback`（15′ のセル値）を使う。水の無い区画は 0。
  - 共有する面は同じ値なので、法線の流れは区画の境で連続である。
- 試験（`tests/ocean/test_tiled_flow.py`、4 件）：
  - 区画を読んでも一枚の場と同じ（1e-12）；
  - 捨てて作り直す順序；
  - 帯の外は `fallback`；
  - 区画をまたぐ漂流が一枚の場と同じ（1e-9°）。
- `scripts/p7_sea.py`：`era_face_tiles`（全球の区画、180° の帯はセル値）。`era_face_flows` は同じ入力の関数に分けた（計算は同じ）。

### 16.4 案（推奨を先に）

| 案 | 中身 | 場を作る時間 | メモリ（1 プロセス） | ディスク |
|---|---|---|---|---|
| **A（推奨）区画を必要なときに作る、保存しない** | `TiledFaceField`。同じ era 海面に属する段と設定を、月ごとに一度の走りでまとめて流す。組を出航点の区画の順に並べ、近い区画だけを持つ | 1 か月 911 区画 × 0.75 秒 ≈ 11 分。1 era 海面 12 か月で約 2.3 時間、作り直しを見込んで 4 海面で 9–14 時間（設定・段の数によらない） | 約 5 GB（準備 1.4 GB＋区画 80–160 個 2–4 GB） | 表だけ（1 枚約 45 MB） |
| B 区画を一度作ってディスクに置く | A の区画を `/Volumes/Transcend/eranshahr-data/` に保存し、何度でも読む（並列・Modal にも渡せる） | 一度だけ約 9 時間 | 約 3 GB | float64 で 1 か月約 22 GB → 4 海面 × 12 か月で約 1.0 TB（float32 なら約 0.5 TB、値が変わる）。**50 GB を超えるので承認が要る**（空きは 1.4 TB） |
| C 回廊だけ（出航点と弧のまわり） | 代わりの追跡で通った区画だけを先に作り、外はセル値 | A とほぼ同じ（A も通った区画しか作らない） | A と同じ | A と同じ |
| D 岸の帯だけ面、沖はセル値 | 継ぎ目で流束が保たれない。§15 で通った模型と違う | 小さい | 小さい | 小さい |

C は A の近似で、得が無い。D は通った模型を替えるので勧めない。

**粒子の時間**（どの案でも同じ、約 2.35 µs/粒子・刻み、1 プロセス）：1 枚（1 段・1 設定）は 0 m で約 6.7 時間、−120 m で約
4.2 時間、平均約 5.5 時間。

| 段階 | 中身 | 時間（1 プロセス） | 2 プロセス（p7-win の後） | ディスク |
|---|---|---|---|---|
| **1（推奨）選ぶための試し** | 0 m、9 組、組の 10 %（固定の種で無作為）、12 か月 | 約 6 時間＋場 2–3 時間 ≈ 9 時間 | 約 5 時間 | < 0.1 GB |
| **2（推奨）** | 所有者が選んだ（`α*`、`v_p*`）と（`α*`、0）、4 era 海面 | 8 枚 × 5.5 ≈ 44 時間＋場 9–14 時間 ≈ 55 時間 | 約 28 時間 | 約 0.4 GB |
| 2' 16 段（10 m ごと） | 同じ 2 組 | 32 枚 ≈ 176 時間＋場 ≈ 190 時間 | 約 95 時間 | 約 1.5 GB |
| 2'' 151 段 | 同じ 2 組 | 302 枚 ≈ 1,660 時間 | — | 約 14 GB。手元では無理、Modal（B が要る） |
| 9 組 × 4 海面（§10.2 の格子の全部） | — | 36 枚 ≈ 200 時間＋場 | 約 100 時間 | 約 1.6 GB |

### 16.5 表の前に要る実装（小さい〜中くらい、既定は切、同一性は変えない）

1. **追跡に curl noise と中点法を入れる**：`DriftParams` の param で、`drift()` と `build_drift_table` が使えるようにする。
   - 実現は「タスクの束 × 月」ごとに 1 つ（束の全タスクが一つの全球の場を共有する）。事前登録で決める。
2. **全球の ramp**：区画ごとに、`L` ＋ 2 セル以上の halo 付きの 60″ の mask から作る。端の絞りは無し。区画の間で 1 セル重ねて、
   双一次が連続になるようにする。隣の区画との一致を試験する。
3. **雑音の長さの尺度の緯度依存**：今は基準の緯度 27.5° のメルカトルで、長さの尺度は `cos φ / cos φ0` に比例する（60° で 0.56 倍）。
   - 全球では、10° の緯度帯ごとに基準の緯度を置く。隣の帯の雑音を滑らかな重みで混ぜ、`√(Σ w²)` で割って振幅を保つ。どんな
     滑らかな `ψ` でも発散は 0 なので、混ぜても発散は 0 のままである。長さの尺度は ±4 % の中に入る。
   - 経度の周期：格子の数を 360° に整数で合わせ、`P` の添字をその数で回す（ℓ の調整は 1/n 以下）。これで 180° に継ぎ目ができない。
   - §15 の比較の場はこの変更で実現の作りが変わる（統計の `σ_u`・`L`・`T` は試験で同じと確かめる）。比較はやり直さない。
4. 組を出航点の区画の順に並べ、同じ era 海面の段・設定を一度の走りでまとめる（A の作り直しを減らす）。
5. 180° の帯（0.4–0.6 % の粒子）はセル値を使う（`Q·n` = 0 は成り立たない）。記録する。

### 16.6 推奨

- **案 A**（区画を必要なときに作る、保存しない）。
- **段階 1 → 所有者が `α*`・`v_p*` を選ぶ → 段階 2（4 era 海面、2 組）**。
- 段を増やすか（16 段・151 段）は段階 2 の後に決める。151 段は手元では無理で、Modal と案 B が要る。
- 先に 16.5 の 1–5 を実装と試験で用意する（重い実行は無し）。段階 1 の前に事前登録（実現の単位、試しの組の種）をコミットする。

### 16.7 同一性と検査

- `make check`：1,506 passed（42 deselected）。
- 地域の 4 つ（`data/cache/runs/p7drift4-id-regional`）：`p7m-id-merged` と IDENTICAL。全球の種 0（`data/cache/runs/p7drift4-id-world`）：
  `p7fix-id2-world` と members/seed-0・aggregate とも IDENTICAL。

### 16.8 所有者の決定（2026-12-19）と実装

**決定**（推奨のとおり）：

1. 案 A（区画を必要なときに作る、保存しない）。順は段階 1 → 所有者が `α*`・`v_p*` を選ぶ → 段階 2（4 era 海面）。
2. 海面の段の数（4・16・151）は段階 2 の後に決める。
3. 緯度帯の雑音（16.5 の 3）で §15 の比較はやり直さない。統計が変わらないことを試験で示す。

**実装**（すべて既定は切。既定の経路の計算は変えない）：

1. **中点法と乱れ**：`DriftParams.midpoint`（既定 False）。`drift(..., turbulence=...)`（既定 None）は粒子の番号つきで読む速度を
   海流に足す。中点法では海流・風・漕ぎ・乱れの合計の速度を中点で読み直す（§15 と同じ）。
   - 16.5 の 1 からの変更：乱れは `DriftParams` の値ではなく、`build_drift_tables` の `noise(month, batch)` で渡す（場は月と束で
     変わるので、数の param にできない）。
   - 実現の単位は §17 で決める（16.5 の 1 の「束 × 月に 1 つ」では、`K` = 0 のとき 1 タスクの 100 粒子が同じ道を通る。§17.2 を参照）。
2. **全球の ramp**：`curlnoise.TiledCoastRamp`。5° の区画ごとに、`L` ＋ 2 セルより広い halo つきの mask で ramp を作り、区画の
   まわり 1 セルを持つ。端の絞りは無し（`coast_ramp(..., edge=False)`）。極の外の行は水とする。経度は回る。
3. **緯度帯の雑音**：`curlnoise.BandedCurlNoise`、帯の中心は `band_centres`。
   - 経度：帯ごとに格子の数 `n_x` を 360° に整数で合わせ、`P` の添字を `n_x` で回す（`improved_noise(..., period_x)`）。
   - 帯の間はメルカトルの `y` で `cos²`・`sin²` の重みで混ぜ、`√(a0² + a1²)` で割る。重みの微分も速度に正確に入れる。
   - 16.5 の 3 からの変更（試験で見つけた）：帯の間隔は一律 10° ではない。
     - 帯の中の長さの尺度のずれ `cos φ / cos φ_k` が約 6 % 以内になるように、赤道から極へ間隔を狭める（最大 10°）。
     - ただし帯の幅は格子の長さ ℓ（= `L` / 0.5172 ≈ 64.6 km）の 5 倍より狭くしない。狭い帯（最初の作りの 49 帯）では、重みの
       微分が北向きの微分に足され、70° で `σ_u` が 6 % 大きくなった（試験が落ちた）。5 ℓ では足される分の分散は約 1 % 以下。
     - 中心は ±75° まで（35 帯）。その外は外側の帯だけで、長さの尺度は `cos φ` で縮む（試験は 74° まで）。
4. **まとめて流す**：`sealevel.drift_arcs.build_drift_tables`。月 → タスクの束（出航点の 5° 区画の順）→ 設定の順に回す。
   各設定の粒子の乱数の鍵は `build_drift_table` と同じ（`noise` が無ければ表は一つずつ作った表とビット単位で同じ、試験）。
5. **180° の帯**：`p7_sea.era_face_tiles` は窓の作れない両側 0.25° でセル値（`era_currents`）を使う。そこでは `Q·n` = 0 は
   成り立たない。粒子の 0.4–0.6 %（16.2）。

**試験**（`tests/ocean/test_global_noise.py`、`tests/sealevel/test_drift_tables.py`）：

- 統計（決定 3）：緯度 0・27.5・45・60・70・74° の ±1.5° で、`σ_u`・`σ_v` が §15 の目標の ±4 %、東向きと北向きの積分の長さが
  `L` の ±7 %、積分の時間が `T` の ±10 %（§15 の試験と同じ幅）。
  - `σ`・`L` は 10 実現 × 8,000 点、`T` は 40 実現 × 2,000 点。1 実現の 3° 帯の `T` は約 20 % ばらつくので（40 実現で測った）、
    10 実現では幅に対して検出力が足りなかった。
- 発散：帯の混ぜ・ramp・180° をまたいで、差分の発散 < 1e-6 `σ/L`。
- 180° に継ぎ目が無い。陸の上で 0。区画の ramp が全体の mask の ramp と同じ（相対 1e-12）。
- 中点法が手で書いた中点法と同じ。中点法を切ると Euler（今まで）のまま。
- アンサンブル（§17）：実現ごとの `σ` が同じ、別の実現どうしは相関しない、継ぎ目が無い。
- `build_drift_tables`：一つずつ作った表と同じ（3 設定、並べ替えあり・なし）。`noise` は月と束ごとに 1 回、粒子の実現はタスクの
  中の番号。

**同一性と検査**：`make check` 1,521 passed（42 deselected）。地域の 4 つ（`data/cache/runs/p7drift5-id-regional`）：`p7m-id-merged`
と IDENTICAL。全球の種 0（`data/cache/runs/p7drift5-id-world`）：`p7fix-id2-world` と members/seed-0・aggregate とも IDENTICAL。

## 17. 段階 1 の事前登録（2026-12-19、実行の前にコミット）

目的：所有者が主の `α*`・`v_p*` を選ぶための表を作る（§16.8 の決定 1）。§10.2 は `α`・`v_p` に通る・落ちるの規則を置いていない
（所有者が表と §10.3 の検証を見て決める）。ここでも置かない。私は `α*`・`v_p*` を選ばない。

### 17.1 固定するもの（§10.2・§15 のまま、新しい値は置かない）

| 項目 | 値 | 出どころ |
|---|---|---|
| 海面 | 0 m（era 海面 0 m） | §16.4 の段階 1 |
| 組 | 0 m の渡海の弧の組（`table_inputs`、50,838 組）の 10 %：`np.random.default_rng(0).choice(n, round(0.1 n), replace=False)` を並べたもの（`table --limit` と同じ引き方）→ 5,084 組 | §16.4 |
| 設定 | `α` ∈ {0, 0.02, 0.04} × `v_p` ∈ {0, 0.25, 0.5} m/s の 9 組 | §10.2 |
| 海流 | 時代の月別の場（ℓ = 200 km）の面の流れ（RT0）を 5° の区画で必要なときに作る（`era_face_tiles`）。180° の両側 0.25° はセル値 | §14、§16.8 |
| 風 | ERA5 の 10 m の風の月の気候値（`era5-wind-clim-07c4e25f8f9125151fd7.npz`）、月の中は一定 | §10.2 |
| 乱れ | curl noise の主（`σ_u` 0.1521 m/s、`L` 33.41 km、`T` 2.5 日）、緯度帯つき（`BandedCurlNoise`）、0 m の 60″ の mask の ramp（`d0` = `L`、区画ごと）。`K` = 0（乱れが置き換える） | §15、§15.6、§16.8 |
| 刻み | 1 時間、中点法（合計の速度） | §15.2 |
| 漕ぐ | `D` 0.8、24 時間の周期、向きは目標のノードへの大円の初めの向き | §10.2 |
| 粒子・時間 | 1 組・1 月に 100 粒子、7 日。着岸の時刻で 2・4・7 日に分ける | §10.2 |
| 出航・着岸 | §10.2 のまま（線の最初の水から 5 km 沖、60″ の陸のセル、最も近い陸のノード） | §10.2 |
| 月 | 1–12 | §10.2 |

### 17.2 実現の単位と種

- **乱れの実現**：月ごと、タスクの束（1,000 組、出航点の 5° 区画の順に並べた組を前から）ごとに 1 つの `BandedCurlNoise` を作り、
  その中に **100 の実現**を持たせる（実現は格子のずらし `offsets` だけが違う。どれも同じ定常な雑音の平行移動なので統計は同じ、
  試験）。タスクの `k` 番目の粒子は実現 `k` を読む。
  - 16.5 の 1 の「束 × 月に 1 つ」からの変更（実行の前に見つけた）：`K` = 0 なので、実現が 1 つだと 1 タスクの 100 粒子が同じ出航点から
    同じ道を通り、数が 0 か 100 になる。§10.3/§15 のブイの比較は粒子ごとに出発のセルが違い、10 実現を 50 粒子ずつ使った。表では
    出発点が一つなので、粒子ごとに実現を変える。
  - 種：`RngStreams(0).stream("drift-curl", "0", 月, 束の番号)`。
  - 9 設定は同じ実現を使う（共通の乱数。設定の差に乱れの違いが混ざらない）。
- `K` = 0 なので粒子の乱数（設定の鍵 `vp=…`、`alpha=…`、`curl`）は使われない。
- 結果は月の分け方によらない（束と種は月ごとに決まる）。2 プロセスで奇数月と偶数月に分ける（`p7_sea.py stage1 --months … --tag
  …`）。最後に `stage1-merge` で合わせる。
- 出力：`data/cache/runs/p7-drift-stage1/`（部分の表、合わせた表 `table-<i>.npz`、`summary.json`、ログ）。
- 時間の見積もり：小さな試し（`data/cache/runs/p7-drift-stage1-smoke/`、206 組・7 月・9 設定、時間だけを見た）で、区画の作り
  0.73 秒/区画、粒子は約 5 µs/粒子・刻み（束が小さく割高）。本番は 9.2 × 10⁹ 粒子・刻みで、2 プロセスで約 6–10 時間。

### 17.3 測るもの（設定ごと、`summarise` のまま）

- 粒子のうち、目標の成分・出発の成分（戻る）・他の成分に着いた割合と、どこにも着かない割合。2・4・7 日まで。
- 組ごとの「最もよい月の、4 日以内に目標の成分に着く割合」の分位（10・25・50・75・90 %）。それが 0.5 以上の組の数、0 より大きい組の数。
- 実行の記録：時間、作った区画の数、RSS。

### 17.4 所有者に見せるもの

- 9 設定の上の量の表（`α` の行 × `v_p` の列）。
- 文献の値（§10.2）：
  - `α`：Breivik et al. 2011 の実測は物体で 0.8–2 %（コンテナ 1.4 %、ドラム缶 0.8 %、機雷 2 %）。Bird et al. 2019 の 4 % は「筏や
    丸木舟に適当」とした仮定。
  - `v_p`：Bird et al. 2019 の 0.25 m/s（0.5 ノット）は仮定の前進の速さ。上の帯 0.5 m/s は筏の実測 0.79–0.83 m/s（Kaifu 2019）より下。
- §10.3 の検証（§15、通った）は `α` = 0・`v_p` = 0 の場と乱れの検証で、`α`・`v_p` を選ぶ材料にはならない（ブイは風も漕ぎも無い）。
- **私の推奨（結果を見る前に書く）**：`α*` = 0.02、`v_p*` = 0.25 m/s。
  - `α`：§10.2 の推奨のまま。物体の実測の上の端（2 %）で、Bird 2019 の 4 % は測っていない仮定のため。
  - `v_p`：Bird 2019 の値そのもの。0.5 は帯（筏の実測の速さを一日中保つ値より下だが、§10.2 で文献の主ではない）。
  - 結果を見てこの推奨は変えない。表で目につく違いがあれば、それは事実として並べるだけにする。

### 17.5 通る・落ちる

- 置かない（§10.2 に無い）。
- 実行が正しく終わったことの確認だけ：9 設定すべてで 12 か月の行があり、どこにも着かない割合が 0 以上、合わせた部分の月が重ならない。

### 17.6 実行前の訂正と実装の変更（2026-12-19、結果はまだ無い）

- 最初の起動（2 プロセス）は 40 分で止めた。最初の束も終わっていなかった（部分の表は無く、結果は何も見ていない）。
  - 原因（測った）：1,000 組の束の粒子は 7 日で 5° の区画を 160 個より多く通る。区画の場は最大 160 個しか持たないので、設定ごとに
    区画を作り直していた（1 区画約 0.75 秒）。1,000 組・12 刻みで 132 区画を作り、時間の 70 % がそれだった。
  - 直し：`build_drift_tables(..., chunk_tasks=100)`。束（乱れの実現の単位、1,000 組）はそのままで、束を 100 組ずつに分けて、
    分けた中で 9 設定を流す。粒子は互いに関わらないので、表は変わらない（試験：分けても分けなくてもビット単位で同じ）。100 組の
    分け目は 7 日で 38 区画を通る（測った）。
- **組の数の訂正**：17.1 の「50,838 組 → 5,084 組」は誤り。0 m の弧の組は **51,380 組**で、10 % は **5,138 組**（引き方は 17.1 の
  とおりで変えない）。そのうち出航点（最初の水）があるのは 5,083 組。50,838 は §16.2 の別の数え方の値を写し間違えた。
- 時間の見直し：100 組・7 日で約 5.5 µs/粒子・刻み（1 プロセス、混んだ機械）、区画の作りは 1 区画約 1.1 秒（場 0.85 秒＋ramp 0.29 秒）。
  1 か月約 1.5–2 時間、2 プロセスで約 10–12 時間。

### 17.7 中断とやり直し（2026-12-20、結果はまだ見ていない）

- **観測事実**：2026-12-20 00:56 に macOS がカーネルの watchdog の時間切れで落ちた。メモリの圧迫が最も疑わしい（16 GB の機械で、
  段階 1 の 2 プロセス（各約 5 GB）と p7-burn の 3 つが同時に走っていた）。段階 1 は約 10,400 秒で、両プロセスとも 0 m・
  月 7/8・束 3（3,300/5,083 組前後）まで進んでいた（`data/cache/runs/p7-drift-stage1/log-{odd,even}.txt`）。
- 最初の実行は月ごとの表を保存していなかった（表は全部の月の後に書く作り）。続きからは再開できないので、**新しい dir**
  `data/cache/runs/p7-drift-stage1-r2/` でやり直す。古い dir とログはそのまま残す。
- 事前登録（17.1–17.5）は変えない。実装の設定だけ変える：
  - **1 プロセス**で 12 か月を順に流す（所有者の割り当て：p7-burn が 2）。月の分け方は結果を変えない（17.2）。
  - 月ごとに 9 枚の表と記録（`part-mMM.json`、最後に書く）を保存する。記録のある月は飛ばすので、また止まっても続きから同じ結果で
    再開できる（月は互いに独立：種と束は月ごとに決まる）。`stage1-merge` は 12 か月の部分を合わせる。
  - 面の流れの区画を同時に持つ数を 160 → **80**（メモリのため。100 組の分け目は 7 日で約 40 区画を通る、17.6）。値は変わらず、作り
    直しが増えうるだけ。
  - 最大 RSS は `/usr/bin/time -l` で測り、記録する。

### 17.8 段階 1 の結果（2026-12-20、`data/cache/runs/p7-drift-stage1-r2/`）

**実行**：1 プロセス、12 か月で 21,746 秒（約 6.0 時間）。1 か月 1,680–2,070 秒、作った区画は 1 か月 846–872。最大 RSS は
`/usr/bin/time -l` で **6.50 GB**（月ごとの記録では 2.6 GB から 6.1 GB へ増えた。ramp の区画は最大 400 を持ち、月をまたいで
残る）。目安の約 6 GB を少し超えたが、落ちずに終わった。合わせる処理（`stage1-merge`）は 1.7 GB。

**確認（17.5）**：9 設定すべてで 12 か月の行がある。どこにも着かない割合は 0 以上。部分の月は重ならない。組 5,138（出航点の
ある 5,083、水の無い 55 は分母に入る）。

**表**（割合は粒子のうち、全部の組・月で。「最良月」は組ごとの 12 か月のうち、4 日以内に目標の成分に着く割合が最も高い月の値）：

| `α` | `v_p` (m/s) | 目標 2/4/7 日 % | 出発 4 日 % | 他 4 日 % | 着かない 7 日 % | 最良月 4 日の分位 10/25/50/75/90 % | 最良月 ≥ 0.5 の組 | 最良月 > 0 の組 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.02 / 0.04 / 0.11 | 4.51 | 0.12 | 93.58 | 0 / 0 / 0 / 0 / 0 | 2 | 135 |
| 0 | 0.25 | 0.54 / 2.22 / 5.44 | 16.50 | 1.38 | 73.26 | 0 / 0 / 0 / 0 / 4 | 118 | 802 |
| 0 | 0.5 | 1.99 / 6.50 / 13.50 | 17.07 | 3.80 | 62.52 | 0 / 0 / 0 / 0 / 31 | 403 | 1,118 |
| 0.02 | 0 | 0.18 / 0.34 / 0.69 | 18.12 | 0.47 | 75.78 | 0 / 0 / 0 / 0 / 0 | 24 | 388 |
| 0.02 | 0.25 | 0.55 / 2.34 / 5.70 | 16.41 | 1.63 | 72.73 | 0 / 0 / 0 / 0 / 6 | 154 | 881 |
| 0.02 | 0.5 | 2.05 / 6.65 / 13.71 | 17.03 | 3.76 | 62.33 | 0 / 0 / 0 / 0 / 40 | 459 | 1,183 |
| 0.04 | 0 | 0.31 / 0.66 / 1.47 | 24.36 | 1.10 | 67.18 | 0 / 0 / 0 / 0 / 1 | 44 | 532 |
| 0.04 | 0.25 | 0.64 / 2.62 / 6.10 | 17.15 | 2.13 | 70.78 | 0 / 0 / 0 / 0 / 12 | 225 | 958 |
| 0.04 | 0.5 | 2.17 / 6.85 / 13.91 | 17.16 | 4.10 | 61.53 | 0 / 0 / 0 / 0 / 53 | 535 | 1,284 |

**観測事実**：

- 目標に着く割合は `v_p` で大きく変わる（4 日：`v_p` 0 で 0.04–0.66 %、0.25 で 2.2–2.6 %、0.5 で 6.5–6.9 %）。`α` の差は `v_p` > 0 では
  小さい（同じ `v_p` で 4 日の差は 0.4 ポイント以下）。
- `v_p` = 0 では `α` が出発の成分に戻る割合を上げる（4 日：4.5 → 18.1 → 24.4 %）。
- `v_p` > 0 では出発の成分に戻る割合が `α` によらず約 16–17 % で、`v_p` = 0・`α` = 0 の 4.5 % より大きい。
- どの設定でも、組の半分以上は最良の月でも 4 日以内に目標へ 1 粒子も着かない（分位の 75 % が 0）。

**実装から直接導かれる性質**：

- 9 設定は同じ乱れの実現を使うので（17.2）、設定の間の差は乱れの引き方の違いを含まない。
- `K` = 0 で乱れは curl noise だけなので、`v_p` = 0・`α` = 0 は海流と乱れだけの漂流である。

**未検証の仮説**（調べていない）：

- `v_p` > 0 で出発の成分に戻る割合が増えるのは、ノードの中心を結ぶ線の向きに漕ぐと、湾や半島では出発の島の岸へ向かう組があるため
  かもしれない。
- `α` の効果が `v_p` > 0 で小さいのは、7 日の多くを漕ぐ（`D` 0.8）ので、0.25–0.5 m/s の前進が風圧流（10 m の風 5–10 m/s の 2–4 % =
  0.1–0.4 m/s）と同じか大きいためかもしれない。

**所有者が選ぶ `α*`・`v_p*`**：17.4 の推奨（結果の前に書いた）のまま、**`α*` = 0.02、`v_p*` = 0.25 m/s** を勧める。表はこの推奨を
変える理由にしない。選ぶのは所有者（§10.2）。

### 17.9 所有者の決定（2026-12-20、§17.8 の後）

- **`α*` = 0.02、`v_p*` = 0.25 m/s**（推奨どおり）。
- ramp の区画の上限を下げる（実装の設定、値は変わらない）。前と後の RSS を測って記録する（§18.3）。
- 窓の面積の検査を相対の許容にして、漂流を Modal で回せるようにする。既定は今の結果をビット単位で変えない。変更は事前登録する（§18.2）。
- 段階 2（4 era 海面、`α*`・`v_p*`）は Modal で回す（§18）。

## 18. 段階 2 と Modal（2026-12-20）

### 18.1 前提

- main 4926c6f を取り込んだ（p7-modal の `plugins/eranshahr-modal`、使い方は `docs/p7-modal.md` §6）。
- **観測事実**（`docs/p7-modal.md` §4.4）：漂流の小さな束は Modal（x86_64）の両方の容器で、最初の区画で
  `window_flow` の検査（窓の成分の面積がキャッシュの全球の系と**ビット単位で**同じ）に落ちた。キャッシュの全球の系は手元（arm64）で
  作った。同じ種類の差として、P7 の `mass.npy`（ノードの面積）は手元と Modal で 3.9e-15 違った。

### 18.2 面積の検査の許容（事前登録、実装の前にコミット）

- `window_flow(..., area_rtol=None)`：`None`（既定）は今のまま**ビット単位の等しさ**を求める。数を与えると、窓の内側の成分の面積が
  全球の系と相対 `area_rtol` 以内（`|a − b| ≤ area_rtol·|b|`、絶対の許容は 0）なら通す。成分の対応（`comp_cell`）の検査はビットの
  等しさのまま。
- 漂流の表（段階 2）は **`area_rtol` = 1e-12** で回す。根拠：観測された CPU の間の面積の差は 3.9e-15（上）。1e-12 はその約 250 倍で、
  対応の取り違え（別の成分の面積は桁で違う）は通さない。数は【仮置】（実装の決定、文献の値ではない）。
- 窓の流れは窓自身の面積で計算する（全球の系の面積は検査にだけ使う）。だから許容を変えても、手元の計算は何も変わらない。
- **確かめ**（通る・落ちる）：
  1. 既定のまま：地域の 4 つ・全球の種 0 の同一性（新しい run の場所）が `p7m-id-merged`・`p7fix-id2-world` と IDENTICAL。
  2. 試験：面積を相対 1e-14 ずらした系は、既定で落ち、`area_rtol` = 1e-12 で通る。1e-9 ずらすと 1e-12 でも落ちる。
  3. 手元で `area_rtol` = 1e-12 にしても、段階 1 の表（0 m、月 1・2）が `p7-drift-stage1-r2` とビット単位で同じ（18.3 と同じ実行）。
  4. Modal で同じ小さな束を 2 回：表がビット単位で同じ（同じ backend の中の決定性）。落ちたら段階 2 は出さずに報告する。
- **backend をまたいだ比べはしない**：手元（arm64）と Modal（x86_64）の表は最後のビットから違いうる（`docs/p7-modal.md` §7 の 1）。
  段階 2 の表どうしの比べは Modal の中だけで行い、段階 1（手元）の表と混ぜない。

### 18.3 ramp の区画の上限（事前登録）

- `TiledCoastRamp(max_tiles=…)`：段階 1 は 400。段階 2 は **100** にする（実装の設定）。
- **実装の性質**：1 区画の ramp は 302 × 302 の float64 で約 0.73 MB。400 区画で約 0.29 GB なので、下げて減る RSS は多くて約 0.2 GB。
  段階 1 で RSS が 2.6 → 6.1 GB と月ごとに増えたのは、ramp の区画の数だけでは説明できない（**未検証の仮説**：区画の場を作り
  直すたびの割り当ての断片化）。
- **測り方**：段階 1 と同じ台本で、0 m の月 1・2 だけを手元で 1 プロセスで回す（新しい場所 `data/cache/runs/p7-drift-stage1-cap/`、
  ramp 100、`area_rtol` 1e-12、他は段階 1 と同じ）。月ごとの RSS（`part-mMM.json`）と最大 RSS（`/usr/bin/time -l`）を、
  `p7-drift-stage1-r2` の月 1・2（2.57・3.15 GB）と比べて記録する。表は r2 とビット単位で同じでなければならない（落ちたら報告して
  止まる）。

### 18.4 段階 2 の事前登録（2026-12-20、実行の前にコミット）

目的：案 E が読む表（§16.1）を 4 era 海面で作る。§10.2 は表の値に通る・落ちるを置いていないので、ここでも置かない（実行が正しく
終わったかだけを判定する）。

| 項目 | 値 | 出どころ |
|---|---|---|
| 海面 | 0・−50・−100・−120 m（それぞれ自分の era 海面の場と 60″ の mask） | §10.2、§16.1 |
| 組 | 各海面の渡海の弧の組の**全て**（`table_inputs`） | §16.4 の段階 2 |
| 設定 | 0：`α*` 0.02・`v_p*` 0.25 m/s（意図した航海）。1：`α*` 0.02・`v_p` 0（偶然の漂流、§10.1 の `λ_acc`） | §16.1、§17.9 |
| 海流・風・乱れ・刻み・漕ぐ・粒子・出航・着岸・月 | §17.1 のまま（乱れの ramp は各海面の 60″ の mask） | §17.1 |
| 実現と種 | §17.2 のまま：束 1,000 組（出航点の 5° 区画の順）、分け目 100 組、束 × 月に 1 つの雑音で 100 実現、粒子 `k` は実現 `k`。種は `RngStreams(0).stream("drift-curl", 海面, 月, 束)`。2 設定は同じ実現 | §17.2 |
| 実装の設定 | 面の流れの区画 80、ramp の区画 100（§18.3）、`area_rtol` 1e-12（§18.2） | §17.7、§18.2、§18.3 |

- 台本：`scripts/p7_sea.py stage2 --level L --months M`（表 `part-L<L>-mMM-<i>.npz` と記録 `part-L<L>-mMM.json`）。合わせるのは
  `stage2-merge --from <run の場所…> --reports runs/p7-drift-stage2-merged`（手元、軽い）。`summary.json` に §17.3 の量。

### 18.5 Modal での実行（§16.4 からの逸脱）

- **逸脱**：§16.4 は段階 2 を手元の 1–2 プロセス（約 28–55 時間）で回す計画だった。所有者の決定（2026-12-20、§17.9）で Modal に
  移す。コードと値は同じ。違うのは CPU（x86_64）と、そのために要る 18.2 の許容だけ。
- 仕事：海面 × 月 = **48 の仕事**。1 仕事 = 1 容器（1 物理コア、8,192 MiB、12 時間で打ち切り、プリエンプトあり、環境 `staging`）。
  `uv run --group modal python -m eranshahr_modal spawn --backend modal --source <commit（コードはこの事前登録の commit と同じ、記録する）> --name p7drift-s2-L<L>-m<MM>
  --memory 8192 script --script scripts/p7_sea.py --output runs/p7-drift-stage2 -- stage2 --level L --months M`。
- 見積もり（実装の性質から）：1 仕事は 2 設定 × 約 5 万組 × 100 粒子 × 168 刻み ≈ 1.7 × 10⁹ 粒子・刻み。手元の 2.35 µs/粒子・刻み
  と区画の作り（約 850 区画 × 0.75 秒）で約 1.3 時間、Modal は約 1.7 倍で約 2.2 時間。48 仕事で約 $10–15。
- **入力**：Volume には 0 m の漂流の入力しかない（`docs/p7-modal.md` §3）。−50・−100・−120 m の入力は、手元の `local` 実行器の小さな
  試し（`stage2 --share 0.001 --months 1`、各海面 1 本、新しい場所 `p7drift-s2-reads-L<L>`）で読んだファイルを記録し、
  `plan-upload` で確かめて上げる（Reba と `cache/hyde35` は上げない、50 GB を超えたら止まる）。
- **Modal の中の決定性**（18.2 の 4、48 仕事の前）：0 m・7 月・`--share 0.002` を 2 回（`p7drift-s2-smoke-a`・`-b`）。
  `eranshahr_modal compare` で表がビット単位で同じなら通る。落ちたら 48 仕事は出さずに報告する。−50・−100・−120 m の小さな試しも
  Modal で 1 本ずつ回す（入力が足りるかだけを見る、比べない）。
- **自分で終わる集め手**：手元の切り離したプロセス（`nohup`）が 10 分ごとに `collect` を呼ぶ。48 仕事が全て集まったら
  `stage2-merge` を 1 回回して終わる。36 時間で、集まっていなくても終わる。失敗した仕事があれば合わせずに記録して終わる。ログは
  `data/cache/runs/p7drift-s2-collector/`。

### 18.6 比べは一つの backend の中だけ

- 段階 2 の表どうし（海面の間、2 設定の間）の比べは、全て Modal で作った表の中で行う。
- 段階 1 の表（手元、arm64）とは比べない。0 m・(0.02, 0.25) は両方にあるが、組の数（10 % と全て）と束の分け方（種）も違う。
  並べるときは「backend と組が違う」と書き、判断には使わない。

### 18.7 通る・落ちる（実行の確認だけ）

1. 18.2 の 1–4 が通る（4 は 48 仕事の前）。
2. 48 仕事が全て返り値 0 で終わる（プリエンプトの回し直しは Modal が行う。回し直しても同じ値：Modal の中の決定性）。
3. 8 枚の表（4 海面 × 2 設定）に 12 か月の行があり、月が重ならず、どこにも着かない割合が 0 以上。
4. 表の値（着く割合）には通る・落ちるを置かない。所有者に表を見せ、段の数（4・16・151、§16.8 の 2）を決めてもらう。

### 18.8 逸脱：許容 1e-12 は Modal で落ちた（2026-12-20、段階 2 の表はまだ無い）

- **観測事実**：Modal の決定性の小さな試し（18.5、`p7drift-s2-smoke-a`・`-b`、commit 1327620）は、両方とも約 30 秒で
  `the window's component areas differ from the global system's` で止まった（許容 1e-12 でも）。表は一枚もできていない。
- **測った**（`scripts/p7_area_probe.py`、流れは計算しない。Modal `p7drift-area-probe-L0b`、commit fc94df9、0 m の水のある
  5° の窓 2,021 個の全て）：
  - 成分の対応（`comp_cell`）は全ての窓で同じ。面積がビット単位で同じ窓は 135 個、違う窓は 1,886 個。
  - 窓ごとの最大の相対差：中央 2.3e-14、90 % 点 5.3e-13、99 % 点 4.1e-12、最大 **9.2e-12**（80–85°N の窓）。1e-12 を超える窓は
    150 個。1e-10 を超える窓は 0 個。
  - 緯度の帯ごとの最大は、赤道付近で 1e-14 程度、高緯度ほど大きい（60–85°で 2–9e-12）。85–90°の帯は差 0。
- **実装から直接導かれる性質**：面積は 15″ の行ごとに `R² Δλ (sin φ₂ − sin φ₁)`（`SphericalGeometry.cell_area`）。`sin` の最後の
  1 ビット（相対 ε ≈ 1.1e-16）の違いは、差を取ると `ε / (cos φ · Δφ)`（Δφ = 15″ = 7.3e-5 rad）に増える：45°で約 2e-12、
  80°で約 9e-12。観測の大きさと緯度の傾きはこれと合う。18.2 の「3.9e-15」は P7 のノード（大きな面積）の差で、15″ の行の
  差の取り方による増え方を見落としていた（**私の見積もりの誤り**）。
- **変更**（段階 2 の結果を見る前、表は一枚も無い）：段階 2 の `area_rtol` を **1e-9** にする（観測の最大の約 100 倍。別の成分の
  取り違えは `comp_cell` の検査が捕まえ、面積も桁で違う）。数は【仮置】（実装の設定）。許容は検査にだけ使い、窓の流れは窓自身の
  面積で計算するので、表の値は許容によらない（18.2）。
- **追加の確かめ**（48 仕事の前）：−50・−100・−120 m の窓でも同じ probe を Modal で回し、全ての窓の最大が **1e-10 以下**（許容の
  1/10）なら通る。超えたら段階 2 は出さずに報告する。その後に 18.5 の決定性の試しをやり直す（新しい名 `p7drift-s2-smoke-c`・`-d`）。
- 18.2 の 1–3（既定のまま同一性、試験、手元の表が r2 と同じ）は変わらない。試験の 1e-12 は「1e-14 のずれは通り、1e-9 のずれは
  落ちる」を確かめるもので、段階 2 の値とは別。

### 18.9 ramp の上限の結果（18.3、2026-12-20、`data/cache/runs/p7-drift-stage1-cap/`）

- **観測事実**：手元 1 プロセス、0 m・月 1・2、ramp 100、`area_rtol` 1e-12。3,598 秒。
  - 表（月 1・2 の 9 設定 × 2 = 18 枚）は `p7-drift-stage1-r2` と**ビット単位で同じ**（全ての配列）。18.2 の 3 は通る。
  - RSS（月の終わりの最大 RSS）：月 1 **2.94 GB**（r2 は 2.57）、月 2 **3.05 GB**（r2 は 3.15）。`/usr/bin/time -l` の最大は
    **3.27 GB**（3,270,950,912 B）。r2 の 12 か月の最大は 6.50 GB。
  - ramp の区画を作った数：月 1 775（r2 742）、月 2 までに 1,558（r2 1,489）。上限が小さいので作り直しが少し増えた。時間は月 1
    1,781 秒（r2 1,951）、月 2 1,761 秒（r2 1,901）（機械の混み具合が違うので比べない）。
- **実装から直接導かれる性質**：ramp 400 区画は約 0.3 GB なので、上限を下げて減るのは多くてそれだけ。2 か月では違いは RSS の
  揺れ（±0.4 GB）の中で、測れる減りは見えなかった。
- **未検証の仮説**：r2 の RSS が 12 か月で 2.6 → 6.1 GB と増えたのは、ramp の区画では説明できない（区画の場の作り直しによる
  割り当ての断片化など）。段階 2 は 1 仕事 = 1 か月 = 1 プロセスなので、月をまたぐ増え方は段階 2 には効かない。

### 18.10 逸脱：決定性の小さな試しを 10 % の組に替える（2026-12-20、表はまだ無い）

- **観測事実**：`p7drift-s2-smoke-c`・`-d`（commit 02dd294、0 m・7 月・組の 0.2 % = 103 組）は Modal で 50 分たっても終わらなかった。
  手元の同じ試し（`p7drift-s2-smoke-local`）も、入力の読み込み（34 秒）の後 6 分で最初の束が終わらなかった。3 つとも止めた
  （Modal は `FunctionCall.cancel`、手元は kill。場所は消していない）。
- **実装から直接導かれる性質**（未計測）：組を 0.2 % に間引くと、100 組の分け目の出航点が世界中に散らばり、面の流れの区画
  （上限 80）をはるかに超える区画を毎刻み巡回で読む。LRU では巡回の読みは毎回外れるので、刻みごとに区画を作り直す
  （§17.6 と同じ種類のつまずき）。全ての組（段階 2）と 10 %（段階 1）では分け目の組が近く、こうならない（段階 1 は 1 分け目
  約 40 区画）。
- **変更**：18.5 の決定性の試しを、0 m・7 月・**組の 10 %**（段階 1 と同じ引き方、`--share 0.1`）で 2 回（`p7drift-s2-smoke-e`・
  `-f`、commit は同じコード）にする。通る・落ちるは 18.5 のまま（表がビット単位で同じ）。

### 18.11 面積の probe：4 海面（18.8 の追加の確かめ、2026-12-20）

| 海面 | run の場所（Modal） | 水のある窓 | ビットが違う窓 | 対応の違い | 窓ごとの最大の相対差：中央・99 %・最大 | 1e-12 を超える窓 |
|---|---|---|---|---|---|---|
| 0 m | `p7drift-area-probe-L0b` | 2,021 | 1,886 | 0 | 2.3e-14・4.1e-12・**9.2e-12** | 150 |
| −50 m | `p7drift-area-probe-L-50` | 1,948 | 1,820 | 0 | 2.3e-14・3.4e-12・**6.4e-12** | 99 |
| −100 m | `p7drift-area-probe-L-100` | 1,910 | 1,780 | 0 | 2.3e-14・3.5e-12・**8.8e-12** | 105 |
| −120 m | `p7drift-area-probe-L-120` | 1,903 | 1,770 | 0 | 2.3e-14・3.4e-12・**6.4e-12** | 88 |

- 全ての海面で最大は 1e-10 以下：18.8 の確かめは**通る**。`area_rtol` 1e-9 は観測の最大の 100 倍以上。
- 入力：−50・−100・−120 m の入力（手元の `local` 実行器の小さな試し `p7drift-s2-reads-L{-50,-100,-120}` の読んだファイル）、4 海面の
  15″ の mask の区画の全て（`sea_<L>/`、1,152 ファイル）、4 海面 × 12 か月の全球の解（96 ファイル）を Volume に上げた
  （`data/cache/runs/p7drift-s2-upload/`。新しく上げたのは 1,123 + 1,781 ファイル、4.5 GiB。Reba・`hyde35` は無い。`verify` は通る）。
- probe は commit fc94df9/02dd294 の版で回した。その後、公開の API の試験のため `_sub_geometry` を同じ式の書き下しに替えた
  （計算は同じ）。

### 18.12 Modal の中の決定性（18.2 の 4、18.10、2026-12-20）

- `p7drift-s2-smoke-e`・`-f`（commit 02dd294、0 m・7 月・組の 10 % = 5,138 組、2 設定）：`eranshahr_modal compare` で
  **identical**（表の 2 枚とも全ての配列が同じ）。**通る**。
- 1 本 1,206・1,267 秒（月の計算 1,181・1,149 秒、区画 776 個・399 秒）、最大 RSS 6.2 GB（手元の 1 か月の約 3 GB より大きい。
  理由は調べていない）、費用の下限 1 本 $0.04。
- これで 18.7 の 1 が通った（18.2 の 1–3：§18.9・同一性、4：ここ。18.8 の probe：§18.11）。48 仕事を commit 02dd294 で出す
  （コードは 18.4 の事前登録と同じ。違いは 18.8 の許容の定数だけ）。見積もり：1 本約 2.3 時間、合計約 $13。

### 18.13 段階 2 の投入（2026-12-20 18:36–19:22 JST）

- 48 仕事を Modal（環境 `staging`、commit 02dd294、1 物理コア、8,192 MiB）に出した：`data/cache/runs/p7drift-s2-L<L>-m<MM>/`
  （L ∈ {0, −50, −100, −120}、MM 01–12。`pending.json` に call の ID）。出した記録は `data/cache/runs/p7drift-s2-collector/spawn-log.txt`。
- 自分で終わる集め手（`scripts/p7_stage2_collect.py`、`nohup` で切り離し）：10 分ごとに集め、48 が全て返り値 0 なら
  `stage2-merge --reports runs/p7-drift-stage2-merged` を 1 回回して終わる。失敗が一つでもあれば合わせずに終わる。36 時間で終わる。
  状態は `p7drift-s2-collector/status.json`、ログは `log.txt`・`merge-log.txt`・`nohup2.txt`（最初の起動は引数の渡し方の誤りで
  すぐ落ちた：`nohup.txt`）。
- 見積もり：1 仕事約 2.3 時間（全てが同時に走れば数時間で終わる）、合計約 $13。

### 18.14 段階 2 の結果（2026-12-21、`data/cache/runs/p7-drift-stage2-merged/`）

所有者の決定（2026-12-20）：18.8 の許容 1e-9 への変更は推奨どおり認める。

**実行（観測事実）**：48 仕事は全て返り値 0。1 仕事 0.81–1.71 時間（合計 61.2 容器時間）、最大 RSS 6.29 GB、作った区画は
1 仕事 830–1,133、費用の下限の合計 **$6.80**。集め手は 2026-12-20 21:56 に 48 を集め終え、`stage2-merge` を回した（5.5 秒、
最大 RSS 1.9 GB、返り値 0）。

**18.7 の判定**

| 項目 | 判定 | 根拠 |
|---|---|---|
| 1. 18.2 の 1–4、18.8 の probe | 通る | §18.9・§18.11・§18.12、同一性（`p7drift6-id-*`） |
| 2. 48 仕事が返り値 0 | 通る | 各 `meta.json` |
| 3. 8 枚に 12 か月、月が重ならない、どこにも着かない割合 ≥ 0 | 通る | 8 枚とも月 1–12、組 × 月の着いた数 ≤ 100、`stage2-merge` の重なりの検査、lost は 69.8–74.8 % |
| 4. 表の値 | 判定しない | 18.7 の 4 |

**表**（粒子の割合 %、全ての組と月の平均。分位は組ごとの「最もよい月の 4 日以内に目標の成分に着く割合」）

| 海面 | 設定 | 組 | 目標 2/4/7 日 | 戻る 4 日 | 他 4 日 | 着かない 7 日 | 分位 10/25/50/75/90 | 組 ≥ 0.5 | 組 > 0 |
|---|---|---|---|---|---|---|---|---|---|
| 0 m | `v_p` 0.25 | 51,380 | 0.51 / 2.34 / 5.62 | 16.99 | 1.76 | 72.08 | 0 / 0 / 0 / 0 / 0.07 | 1,541 | 8,855 |
| 0 m | `v_p` 0 | 51,380 | 0.13 / 0.28 / 0.64 | 19.01 | 0.47 | 74.84 | 0 / 0 / 0 / 0 / 0 | 185 | 3,985 |
| −50 m | `v_p` 0.25 | 43,806 | 0.60 / 2.73 / 6.43 | 17.52 | 2.03 | 70.41 | 0 / 0 / 0 / 0 / 0.10 | 1,736 | 8,086 |
| −50 m | `v_p` 0 | 43,806 | 0.14 / 0.37 / 0.92 | 22.04 | 0.71 | 71.16 | 0 / 0 / 0 / 0 / 0 | 238 | 3,959 |
| −100 m | `v_p` 0.25 | 33,785 | 0.75 / 2.98 / 6.85 | 16.50 | 1.71 | 71.55 | 0 / 0 / 0 / 0 / 0.11 | 1,424 | 6,245 |
| −100 m | `v_p` 0 | 33,785 | 0.22 / 0.49 / 1.04 | 23.36 | 0.63 | 69.77 | 0 / 0 / 0 / 0 / 0 | 244 | 2,920 |
| −120 m | `v_p` 0.25 | 32,641 | 0.68 / 2.79 / 6.63 | 15.45 | 1.72 | 72.89 | 0 / 0 / 0 / 0 / 0.10 | 1,351 | 5,784 |
| −120 m | `v_p` 0 | 32,641 | 0.19 / 0.45 / 0.99 | 23.36 | 0.65 | 69.84 | 0 / 0 / 0 / 0 / 0 | 209 | 2,720 |

（全て `α` 0.02。比べは Modal の表どうしだけ（18.6）。0 m・`v_p` 0.25 の値は段階 1 の手元の 10 % の表（0.55 / 2.34 / 5.70）と
近いが、backend と組が違うので比べに使わない。）

**隣の海面の間の組ごとの違い**（観測事実、結果の後に見た記述で、規則ではない。`v_p` 0.25、組ごとの最もよい月の 4 日の割合）

| 海面の対 | 共通の組 | 片方だけの組 | 「> 0」が変わる組 | 差の平均・99 % 点 | 差 ≥ 0.2 の組 |
|---|---|---|---|---|---|
| 0 → −50 m | 23,855 | 27,525 / 19,951 | 7.4 % | 0.026・0.60 | 4.0 % |
| −50 → −100 m | 24,173 | 19,633 / 9,612 | 6.2 % | 0.022・0.56 | 3.2 % |
| −100 → −120 m | 27,868 | 5,917 / 4,773 | 3.8 % | 0.012・0.26 | 1.3 % |

- **実装から直接導かれる性質**：組は海面ごとの「成分の違うノードの組」なので、海面が変わると組の集合そのものが変わる（0 m と
  −50 m で共通は約半分）。4 海面の表だけでは、計算していない段で現れる組は、最も近い海面の表に行が無いことがある。案 E がその
  組をどう扱うかは、まだ見ていない（**要確認**）。
- 計算していない段の海流は、どの案でも最も近い era 海面の場（§16.1）。段を増やして変わるのは岸（着岸・ramp）と組の集合だけ。

**未検証の仮説**：`v_p` 0 で「戻る」が海面が下がると増える（19 → 23 %）のは、大陸棚が陸になり出航点の近くの岸が増えるため
かもしれない。

### 18.15 段の数（4・16・151）について

- **事前に決めた規則は無い**。§16.8 の 2 と 18.7 の 4 は「段階 2 の後に所有者が決める」とだけ書き、判断の規則を置かなかった
  （私の事前登録の抜け）。だから結果から規則を作って当てはめることはしない。
- 費用（観測された 1 仕事平均 1.27 時間・$0.14 から）：16 段は 192 仕事で約 $27、151 段は 1,812 仕事で約 $260。
- **推奨**：今は 4 段のまま使う。16 段にするかは、新しい漂流を回さずに測れる量で先に規則を決めて（事前登録）から判断する。
  例：151 段の各段の組のうち、最も近い計算済み海面の表に行が無い組の割合（渡海の弧の表だけで数えられる）が閾値を超えたら
  16 段。閾値は所有者が決める。151 段は勧めない（海流は 4 つしか無く、増えるのは岸と組だけで、費用が 16 段の約 10 倍）。
