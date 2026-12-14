# Euklidischer Steinerbaum – wann ein freier Punkt den Baum verkürzt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-euklidischer-steinerbaum-demo.streamlit.app/)**

Stück der **Spannbäume: vom Kruskal bis zum Zufallsbaum** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Der Quelltext liegt unter [github.com/sebastianhanisch-net/euklidischer-steinerbaum-demo](https://github.com/sebastianhanisch-net/euklidischer-steinerbaum-demo). Bisher verliefen die Kanten zwischen den gegebenen Punkten. Hier dürfen **zusätzliche Punkte frei in der Ebene** gesetzt werden, die **Steinerpunkte**, und der Baum wird dadurch manchmal kürzer. Abgrenzung: Die Demo `steiner-tree-demo` rechnet im **Graphen**, dort liegen die Zwischenpunkte (Steinerknoten) auf den Kreuzungen eines gegebenen Plans; hier liegen sie frei in der Ebene (Steinerpunkte).

## Warum dieses Problem

**Ein Steinerpunkt verkürzt drei Punkte nur dann, wenn alle drei Winkel des Dreiecks unter 120° liegen.** Die **13,4 %**, die man oft als allgemeine Ersparnis liest (eine Erwartung des Lesers, keine Aussage über die Literatur), gelten exakt für das gleichseitige Dreieck (V = <!--c:v_equi-->0,8660<!--/c-->; bei drei Punkten nur dort, auch gebaute Mengen wie die Zickzack-Kette erreichen sie). Die Kernfrage der Demo: Was spart ein freier Steinerpunkt bei **zufälligen** Punkten wirklich, wo bleibt die Ersparnis aus, und wann reicht eine einfache Heuristik? Alle Daten sind erfunden; die Demo ist ein Anwendungsbeispiel für das Verfahren, keine Beratung.

## Modell

* **Terminals** sind die gegebenen Punkte der Ebene, **Steinerpunkte** frei setzbare Zusatzpunkte; die Kantenlänge ist der euklidische Abstand.
* **V = Länge des kürzesten Baums ÷ Länge des MST** über die Terminals allein. V = 1: nichts gespart.
* Im kürzesten Baum hat jeder Steinerpunkt genau drei Kanten, die paarweise 120° bilden; bei n Terminals gibt es höchstens n − 2 Steinerpunkte.
* **Zufallsmengen:** n Punkte gleichverteilt im Quadrat [0, 1]² oder im Streifen [0, 5] × [0, 1] (SplitMix64, Zufalls-Seed). Gebaute Mengen: gleichschenkliges Dreieck, Rechteck, Raute, Zickzack-Kette aus gleichseitigen Dreiecken, eine Menge aus einer Hügelsuche (nur nachgerechnet).
* Formeln im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Exakt bis n = 8.** Zu jeder vollen Topologie (jedes Terminal ein Blatt) berechnet die **Melzak-Konstruktion** (gleichseitige Dreiecke über Terminal-Paaren) die Länge; das Maximum über die Seitenwahlen ist die Länge des vollen Baums, falls er existiert (jede Seitenwahl ist eine Untergrenze). Nur Topologien, die kürzer sind als der MST ihrer Teilmenge, werden zurückverfolgt: Die Steinerpunkte entstehen als zweiter Schnitt der Geraden mit dem Umkreis, danach werden Kantenlängen und alle 120°-Winkel geprüft. Ein **Teilmengen-DP** setzt volle Komponenten und einzelne Strecken zum kürzesten Baum zusammen. (Der Plan sah einen Newton-Löser je Topologie vor; er wurde durch diese Konstruktion ersetzt, siehe „Befunde und Korrekturen“.)
* **Zählweise der Topologien:** Terminals beschriftet, Steinerpunkte unbeschriftet, ungewurzelt; volle Topologien: das Produkt der ungeraden Zahlen 1 · 3 · 5 ⋯ (2n − 5), die doppelte Fakultät, = <!--c:topo_4_8-->3 / 15 / 105 / 945 / 10395<!--/c--> für n = 4 bis 8.
* **Heuristik („MST plus Dreiereinfügung plus Politur“):** Start mit dem MST, dann so lange den besten Steinerpunkt an einem Terminal mit zwei Nachbarn einfügen (Fermat-Punkt des Dreiecks, nur wenn alle drei Winkel unter 120° liegen), wie es kürzer wird (höchstens 6n Züge); am Ende werden die Steinerpunkte durch Weiszfeld-Schritte geglättet. Die Aussagen über die Heuristik gelten für diese Umsetzung.
* **Zuschlag je Steinerpunkt:** nachträglich gerechnet, ohne die Steinerpunkte neu zu setzen. Gepoolt: Σ Ersparnis ÷ Σ (Zahl der Steinerpunkte × mittlere MST-Kante der Menge). Das ist die Zuschlagsgrenze, bei der die gepoolte Ersparnis nach Zuschlag null ist.
* **Eine Ersparnis zählt** ab V < 1 − 10⁻⁹ (Gleitkomma, exakte Rechnung ohne Glättung).
* **Stichproben:** eingefroren in `est_tables.json`, erzeugt von `tools/est_make_tables.py` (Zufalls-Seed der i-ten Menge der Zelle z: 600000 + 10000 · z + i); `--check` rechnet alles neu und vergleicht im Band.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `tests/claims_values.py` und werden von `tests/test_claims.py` gegen die Messung geprüft. Die Voraussetzung steht jeweils dabei.

**Geschlossene Formen (Handrechnung, im Test nachgerechnet):**

| Fall | V | Ersparnis |
|---|---|---|
| gleichseitiges Dreieck | <!--c:v_equi-->0,8660<!--/c--> | <!--c:sav_equi-->13,4<!--/c--> % |
| Quadrat (zwei Steinerpunkte) | <!--c:v_quad-->0,9107<!--/c--> | <!--c:sav_quad-->8,9<!--/c--> % |
| Raute mit 60° | <!--c:v_rhomb-->0,8819<!--/c--> | <!--c:sav_rhomb-->11,8<!--/c--> % |
| Rechteck 1 : 5 | <!--c:v_rect5-->0,9617<!--/c--> | <!--c:sav_rect5-->3,8<!--/c--> % |
| rechtwinkliges gleichschenkliges Dreieck | <!--c:v_90-->0,9659<!--/c--> | <!--c:sav_90-->3,4<!--/c--> % |

* **Zufall spart wenig.** Im Quadrat spart der kürzeste Baum im Mittel <!--c:q_saving_lo-->2,8<!--/c--> bis <!--c:q_saving_hi-->3,1<!--/c--> % (Mittel über n = 4 bis 7, je Zelle; <!--c:q_total-->6500<!--/c--> Mengen in den Zellen n = 4 bis 8, N je Zelle <!--c:q_cells_n-->3000 / 2000 / 1000 / 400 / 100<!--/c-->). Das **Stichprobenminimum** von V über alle diese Mengen ist <!--c:q_min_v-->0,8822<!--/c-->, also eine größte Ersparnis von <!--c:q_max_saving-->11,8<!--/c--> % in einer einzigen Menge: Die 13,4 % erreicht keine der <!--c:q_total-->6500<!--/c--> gemessenen Mengen. Das kleinste V ist ein Stichprobenminimum und kein Minimum über alle Mengen.
* **Oft gar keine Ersparnis bei vier Punkten.** Im Quadrat hat bei n = 4 ein Anteil von <!--c:q4_share-->0,866<!--/c--> der Mengen eine echte Ersparnis (V < 1 − 10⁻⁹), bei <!--c:q4_zero_pct-->13<!--/c--> % hilft kein Steinerpunkt; ab n = 5 haben mindestens <!--c:q58_share_lo-->0,962<!--/c--> der Mengen eine Ersparnis. Mittlere Zahl der Steinerpunkte: <!--c:q_k_lo-->1,14<!--/c--> (n = 4) bis <!--c:q_k_hi-->3,06<!--/c--> (n = 8).
* **Streifen 5:1 spart weniger:** im Mittel <!--c:s_saving_lo-->0,7<!--/c--> bis <!--c:s_saving_hi-->1,3<!--/c--> % (n = 4 bis 7, <!--c:s_total-->2740<!--/c--> Mengen in den Zellen n = 4 bis 8); kleinstes V <!--c:s_min_v-->0,9020<!--/c-->.
* **Die Heuristik reicht oft, aber nicht immer.** Im Quadrat ist die Heuristik („MST plus Dreiereinfügung plus Politur“) in <!--c:h_nonopt_lo-->4,0<!--/c--> bis <!--c:h_nonopt_hi-->18,5<!--/c--> % der Mengen nicht optimal (je Zelle n = 4 bis 7, mit n steigend; bei n = 8 in <!--c:h_n8_nonopt-->28<!--/c--> von 100). Der mittlere Fehler gegenüber dem kürzesten Baum liegt je Zelle bei <!--c:h_gap_mean_lo-->0,11<!--/c--> bis <!--c:h_gap_mean_hi-->0,22<!--/c--> %, der größte Fehler einer Menge bei <!--c:h_gap_max-->11,8<!--/c--> % (diese Menge: Quadrat, n = 4; die Heuristik hat den MST dort kaum verbessert, V 0,9988 statt 0,8937 beim kürzesten Baum). Preset „Heuristik verfehlt das Optimum“: Quadrat, n = 5, Zufalls-Seed <!--c:p1_seed-->67<!--/c-->, Fehler <!--c:p1_gap-->4,0<!--/c--> %.
* **Große Mengen (nur Heuristik, exakt nicht mehr gerechnet):** im Quadrat n = 10, 20, 40 (N = <!--c:big_n-->100 / 60 / 30<!--/c-->) spart die Heuristik im Mittel <!--c:big_lo-->2,6<!--/c--> bis <!--c:big_hi-->2,8<!--/c--> %. Das ist eine **Untergrenze** der wahren Ersparnis (die Heuristik ist nie kürzer als der kürzeste Baum); bei n = 40 setzt sie im Mittel <!--c:big_n40_k-->15,4<!--/c--> Steinerpunkte.
* **Gegenfall: gebaute Mengen.** Die Zickzack-Kette aus gleichseitigen Dreiecken mit fünf Punkten (und mit sieben) erreicht genau √3/2, also die 13,4 % des einzelnen Dreiecks mit mehreren verschiedenen Punkten; mit sechs Punkten ist V = <!--c:v_chain6-->0,8718<!--/c-->. Die Suchmenge mit fünf Punkten aus der Hügelsuche des Plans hat V = <!--c:v_suchmenge-->0,8664<!--/c--> (hier nur nachgerechnet, nicht neu gesucht). Wird jede Koordinate der Kette n = 5 um höchstens ε verschoben (je <!--c:chain_n-->100<!--/c--> Mengen), sinkt die Ersparnis: ε = 0,01: <!--c:chain_sav_001-->13,04<!--/c--> %, ε = 0,05: <!--c:chain_sav_005-->11,7<!--/c--> %, ε = 0,2: <!--c:chain_sav_02-->7,0<!--/c--> %, ε = 1: <!--c:chain_sav_10-->3,1<!--/c--> % (ähnlich viel wie bei Zufallsmengen im Quadrat mit n = 5, 3,0 %).
* **Zuschlag je Steinerpunkt (nachträglich, Quadrat).** Die Zuschlagsgrenze, bei der die gepoolte Ersparnis nach Zuschlag null ist, liegt im Quadrat bei <!--c:be_q_lo-->7,6<!--/c--> bis <!--c:be_q_hi-->7,8<!--/c--> % der mittleren MST-Kante (n = 4 bis 7); im Streifen 5:1 niedriger: <!--c:be_s_lo-->3,1<!--/c--> bis <!--c:be_s_hi-->4,4<!--/c--> %. Beispiel Quadrat, n = 5: ohne Zuschlag spart der Baum gepoolt <!--c:z0_pooled_n5-->3,2<!--/c--> %; bei 8 % Zuschlag bleibt er in <!--c:z8_share_n5-->40<!--/c--> % der Mengen kürzer als der MST, gepoolt ergibt sich <!--c:z8_pooled_n5-->-0,1<!--/c--> %. Die Grenze gilt nur für das Quadrat und die gemessenen n.
* **Standardfall der App** (Quadrat, n = 5, Zufalls-Seed 35): V = <!--c:std_v-->0,9698<!--/c-->, Ersparnis <!--c:std_saving-->3,0<!--/c--> % mit <!--c:std_k-->1<!--/c--> Steinerpunkt; die Heuristik findet denselben Baum. Preset „Zufallsmenge ohne Ersparnis“: Quadrat, n = 4, Zufalls-Seed <!--c:p0_seed-->34<!--/c-->.
* **Bewiesene Schranke (aus der Literatur, Lesestufe K: Kurzfassung gelesen):** V ≥ 1 ÷ 1,2134 = <!--c:cg_v-->0,824<!--/c-->, eine Ersparnis von höchstens <!--c:cg_sav-->17,6<!--/c--> % (Chung und Graham 1985). Die Vermutung von Gilbert und Pollak (1968), V ≥ √3/2, gilt als offen: Ein Beweis von Du und Hwang wurde nach Ivanov und Tuzhilin (2012) als lückenhaft beurteilt (Lesestufe K).

Erzeugte Tabellen (Zelle = Menge und n; Mittel V mit Standardfehler in Klammern; „kleinstes V“ ist ein Stichprobenminimum; „Anteil mit Ersparnis“: V < 1 − 10⁻⁹):

**Zufallsmengen**

<!--t:zufall-->
| Menge | n | Mengen N | Mittel V | kleinstes V | Anteil mit Ersparnis | Steinerpunkte (Mittel) |
|---|---|---|---|---|---|---|
| Quadrat | 4 | 3000 | 0,9720 (0,0005) | 0,8836 | 0,866 | 1,14 |
| Quadrat | 5 | 2000 | 0,9697 (0,0005) | 0,8822 | 0,962 | 1,61 |
| Quadrat | 6 | 1000 | 0,9702 (0,0007) | 0,9092 | 0,986 | 2,00 |
| Quadrat | 7 | 400 | 0,9689 (0,0010) | 0,9087 | 0,998 | 2,46 |
| Quadrat | 8 | 100 | 0,9689 (0,0015) | 0,9230 | 0,990 | 3,06 |
| Streifen 5:1 | 4 | 1000 | 0,9929 (0,0004) | 0,9020 | 0,538 | 0,61 |
| Streifen 5:1 | 5 | 1000 | 0,9906 (0,0004) | 0,9277 | 0,720 | 0,96 |
| Streifen 5:1 | 6 | 500 | 0,9883 (0,0006) | 0,9285 | 0,874 | 1,33 |
| Streifen 5:1 | 7 | 200 | 0,9871 (0,0008) | 0,9340 | 0,930 | 2,00 |
| Streifen 5:1 | 8 | 40 | 0,9866 (0,0015) | 0,9630 | 1,000 | 2,17 |
<!--/t-->

**Heuristik gegen exakt** (Fehler = (Heuristik − exakt) ÷ exakt)

<!--t:heuristik-->
| Menge | n | Mengen N | Heuristik optimal | Fehler Mittel (%) | Fehler größter (%) |
|---|---|---|---|---|---|
| Quadrat | 4 | 3000 | 2880 von 3000 | 0,113 | 11,76 |
| Quadrat | 5 | 2000 | 1803 von 2000 | 0,214 | 10,40 |
| Quadrat | 6 | 1000 | 862 von 1000 | 0,220 | 7,20 |
| Quadrat | 7 | 400 | 326 von 400 | 0,222 | 5,67 |
| Quadrat | 8 | 100 | 72 von 100 | 0,300 | 5,37 |
| Streifen 5:1 | 4 | 1000 | 996 von 1000 | 0,003 | 1,70 |
| Streifen 5:1 | 5 | 1000 | 983 von 1000 | 0,026 | 5,37 |
| Streifen 5:1 | 6 | 500 | 486 von 500 | 0,011 | 1,16 |
| Streifen 5:1 | 7 | 200 | 182 von 200 | 0,084 | 2,54 |
| Streifen 5:1 | 8 | 40 | 38 von 40 | 0,065 | 2,60 |
<!--/t-->

**Große Mengen** (Quadrat, nur Heuristik)

<!--t:viele-->
| n | Mengen N | Ersparnis der Heuristik, Mittel (%) | Standardfehler (Prozentpunkte) | kleinste (%) | größte (%) | Steinerpunkte (Mittel) |
|---|---|---|---|---|---|---|
| 10 | 100 | 2,78 | 0,16 | 0,07 | 6,80 | 3,52 |
| 20 | 60 | 2,78 | 0,13 | 0,80 | 5,22 | 7,73 |
| 40 | 30 | 2,65 | 0,10 | 1,53 | 3,78 | 15,43 |
<!--/t-->

**Störreihe der Kette n = 5**

<!--t:kette-->
| Störung ε | Mengen N | Mittel V | Standardfehler | Ersparnis (%) |
|---|---|---|---|---|
| 0,00 | 100 | 0,8660 | 0,0000 | 13,4 |
| 0,01 | 100 | 0,8696 | 0,0001 | 13,0 |
| 0,05 | 100 | 0,8833 | 0,0007 | 11,7 |
| 0,10 | 100 | 0,9027 | 0,0014 | 9,7 |
| 0,20 | 100 | 0,9302 | 0,0020 | 7,0 |
| 0,50 | 100 | 0,9619 | 0,0024 | 3,8 |
| 1,00 | 100 | 0,9695 | 0,0022 | 3,1 |
<!--/t-->

**Zuschlagsgrenze** (Ersparnis je Steinerpunkt, gepoolt)

<!--t:zuschlag-->
| Menge | n | Ersparnis je Steinerpunkt (% der mittleren MST-Kante) |
|---|---|---|
| Quadrat | 4 | 7,7 |
| Quadrat | 5 | 7,8 |
| Quadrat | 6 | 7,6 |
| Quadrat | 7 | 7,8 |
| Streifen 5:1 | 4 | 3,1 |
| Streifen 5:1 | 5 | 3,7 |
| Streifen 5:1 | 6 | 4,4 |
| Streifen 5:1 | 7 | 3,9 |
<!--/t-->

## Rechenzeit

Lokal gemessen (Windows, ein Kern, 2026-12-14), exakter Baum je Menge im Quadrat: n = 4: <!--c:t4_ms-->0,6<!--/c--> ms, n = 5: <!--c:t5_ms-->1,9<!--/c--> ms, n = 6: <!--c:t6_ms-->6,1<!--/c--> ms, n = 7: <!--c:t7_ms-->21,6<!--/c--> ms, n = 8: <!--c:t8_s-->0,33<!--/c--> s. Die Heuristik braucht auf n = 10 / 20 / 40 Punkten im Median etwa <!--c:h10_ms-->3<!--/c--> / <!--c:h20_ms-->14<!--/c--> / <!--c:h40_ms-->50<!--/c--> ms (zwei Messläufe: 2 bis 3 / 8 bis 14 / 31 bis 48 ms; je Menge stark streuend). Die Live-Stichprobe der App rechnet je Klick <!--c:live_sets-->400 / 300 / 100 / 30 / 4<!--/c--> Mengen (n = 4 bis 8); bei n = 8 dauert das lokal etwa <!--c:live8_s-->1,4<!--/c--> s, in der Cloud länger. **Es gibt keinen Newton-Löser**, der für n ≥ 8 zu messen wäre: Der Kern braucht keinen. Mehr als n = 8 rechnet die Demo exakt nicht (Rechenzeit des Teilmengen-DP und der Topologien wächst mit dem Produkt der ungeraden Zahlen bis 2n − 5 und mit 2ⁿ).

## Ehrliche Grenzen

* **Nur die Ebene mit euklidischem Abstand**, Steinerpunkte frei. Mit rechtwinkligen Wegen oder Plänen mit festen Kreuzungen gelten andere Regeln (Graph: `steiner-tree-demo`).
* **Zufallspunkte gleichverteilt** im Quadrat oder Streifen. Gruppen, Punkte entlang einer Linie oder andere Verteilungen wurden nicht gemessen.
* **Exakt nur bis n = 8**; darüber nur die Heuristik, deren Ersparnis eine Untergrenze ist. Spezialisierte exakte Löser (zum Beispiel GeoSteiner, nur als Name genannt) sind nicht eingebunden und nicht verglichen.
* **Heuristik-Aussagen gelten für diese Umsetzung** („MST plus Dreiereinfügung plus Politur“); eine andere Heuristik kann besser oder schlechter sein. Sie ist keine Aussage über Heuristiken überhaupt.
* **Stichprobenminimum:** Das kleinste V einer Stichprobe ist nicht das kleinste V überhaupt. Die Vermutung von Gilbert und Pollak ist unbewiesen; bewiesen ist nur V ≥ 1 ÷ 1,2134.
* **Zuschlag:** nachträglich, Steinerpunkte nicht neu gesetzt und keiner weggelassen; die Grenze gilt für das Quadrat und die gemessenen n, im Streifen liegt sie niedriger.
* **Gleitkomma:** Ersparnisse unter 10⁻⁹ (relativ) zählt die Demo nicht.
* **Ein negativer Befund steht gleichberechtigt:** Die 13,4 % gibt es in den gemessenen Zufallsmengen nicht, die Heuristik reicht oft und verfehlt das Optimum in einem Teil der Mengen, und die Ersparnis ist klein.

## Befunde und Korrekturen gegenüber dem Plan

* **Kernsatz 1 korrigiert:** Der Plan sagte „eine Ecke unter 120°“; das ist leer. Richtig: Ein Steinerpunkt kann drei Punkte nur dann verkürzen, wenn **alle drei** Winkel des Dreiecks unter 120° liegen; die 13,4 %, die man oft als allgemeine Ersparnis liest, gelten exakt für das gleichseitige Dreieck (bei drei Punkten nur dort; die „oft genannten 13,4 %“ sind als Erwartung des Lesers formuliert, nicht als Behauptung über die Literatur). Das ist als Verdikt und im Einführungstext umgesetzt.
* **Erwartung nicht erfüllt (Kriterium K4):** Vorab war festgelegt, dass die Heuristik im Quadrat in jeder Zelle n = 4 bis 7 in 5 bis 25 % der Mengen nicht optimal ist. Bei n = 4 sind es <!--c:h_n4_nonopt-->4,0<!--/c--> %, knapp unter dem Kriterium; der Wert steht so in der Tabelle, die Aussage der Demo ist „in einem Teil der Mengen“ mit den gemessenen Zahlen.
* **Messung gegen die Zahlen des Plans:** Die Mittel von V im Quadrat (n = 4: <!--c:q4_mean-->0,9720<!--/c--> statt 0,97237 im Plan) liegen im Rahmen; die Zahlen der Demo stammen aus eigenen Zufalls-Seeds und größeren Stichproben, der Plan ist nur Erwartung. Die Heuristik des Plans war eine andere Umsetzung (größter Fehler bei n = 4: 4,35 % im Plan, <!--c:h4_gap_max-->11,8<!--/c--> % hier); darum gelten die Heuristik-Zahlen nur für diese Umsetzung.
* **Kern anders als im Plan:** Melzak-Längen mit Rückverfolgung und Teilmengen-DP statt Newton-Löser je Topologie; dadurch ist n = 8 live möglich (<!--c:t8_s-->0,33<!--/c--> s je Menge).
* **Zuschlagsgrenze nur fürs Quadrat:** Der Plan nannte eine Schwelle für alle Mengen; sie gilt nur für das Quadrat, die Werte im Streifen sind niedriger (gepoolte Definition oben).
* **„Minimum“ ist ein Stichprobenminimum**, mit der Zahl der Mengen genannt (<!--c:q_total-->6500<!--/c--> Mengen im Quadrat).
* **Experimente 1 und 2 zusammengelegt** zum Abschnitt „Warum 120°“ mit zwei Reitern (Dreieck; Rechteck und Raute).
* **Presets in der Seitenleiste** (DEMO-PLAYBOOK §2), nicht in der Hauptfläche; die Hauptansicht nennt, wo das aktive Preset wirkt. Die Standardwerte der Regler sind so gewählt, dass kein Preset dem Standard gleicht.
* **Die Hügelsuche** der Suchmenge wird nicht neu gesucht, die Menge nur nachgerechnet.

## Verifikation

- **Kern gegen Handrechnung:** gleichseitiges Dreieck, Quadrat, Rechtecke, Raute, Zickzack-Ketten, regelmäßiges Sechseck (V = 1), Terminal im Fermat-Punkt (`tests/test_algorithm.py`, Mini-Instanzen in `tests/conftest.py`).
- **Orakel** (`tests/test_oracle_euklidischer_steinerbaum.py`): MST nach Prim gegen die Aufzählung aller Spannbäume (Prüfer-Folgen); eigene Aufzählung aller Topologien durch Einfügen von Blättern mit scipy je Topologie (Glättung mit Fortsetzung); Zählung der vollen Topologien auf drei Wegen; Ergebnisbaum optimal für die eigene Topologie (n = 7, 8); Eigenschaften (V ≥ 1 ÷ 1,2134, V ≤ 1, Invarianz gegen Reihenfolge, Drehung, Verschiebung); eingebaute Fehler (MST statt Steinerbaum, nur eine Topologie, Simpson ohne Winkelabfrage, falsche Topologiezählung) fallen auf. Einmalig außerhalb der Suite: 860 Prüfungen mit n = 4 bis 6, 0 Fehler, größter Abstand des scipy-Werts über dem Wert der Demo 1,8·10⁻⁵ (relativ).
- **Aussagen:** `tests/test_claims.py` prüft jede markierte Zahl der README und die erzeugten Tabellen gegen die Messung, die Aussagen als Ungleichungen und ausgewählte eingefrorene Zellen gegen eine Neuberechnung.
- **Verdikte:** jede Zahl und Schwelle der Texte an von Hand gesetzten Werten (`tests/test_verdicts.py`).
- **Presets:** vollständig, Werte in den Reglergrenzen, keins gleicht einem anderen oder dem Standard, jedes zeigt, was es verspricht (`tests/test_presets.py`).
- **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben), Footer.
- **Kopie:** `est_rng.py` ist die unveränderte Kopie der Vorlage (SHA-256-Test).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `est_algorithm.py` | Kern: MST, Fermat-Punkt, Melzak-Längen, Rückverfolgung, exakter Baum, Heuristik, Prüfer |
| `est_constants.py` | Regler-Grenzen, feste Annahmen, Zellen der Stichproben, Farben, Presets |
| `est_evaluation.py` | Kennzahlen, Stichproben, Zuschlag, eingefrorene Tabellen, Verdikt-Logik |
| `est_layout.py` | Fester Kopf (Stylesheet) |
| `est_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `est_rng.py` | SplitMix64, unveränderte Kopie der Vorlage |
| `est_scenario.py` | Zufallsmengen und gebaute Mengen |
| `est_tables.json` | eingefrorene Stichproben |
| `est_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tools/est_make_tables.py` | Erzeuger der eingefrorenen Stichproben, vorab festgelegte Kriterien im Kopf, `--check` |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (nur Orakel) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Mini-Instanzen, Kern, Randfälle, Orakel, Verdikte, Presets, Aussagen, Layout, AppTest-Smoke-Test, Footer, Laufzeit-Importe, Kopier-Test |

## Bewusst nicht umgesetzt

* **Exakte Rechnung für n > 8** und eine Anbindung von GeoSteiner: nicht eingebunden, nicht verglichen.
* **Rechtwinklige Wege** (Manhattan) und Graphen mit festen Kreuzungen: andere Aufgaben.
* **Beweise** der Vermutung von Gilbert und Pollak: Die Demo behandelt sie als Vermutung.
* **Neu-Optimierung der Steinerpunkte bei Zuschlag:** Der Zuschlag wird nachträglich gerechnet.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Spannbäume: vom Kruskal bis zum Zufallsbaum](https://sebastianhanisch.net/konzepte-spannbaum.html).
