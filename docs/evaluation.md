# Evaluarea ocupării pe PKLot

Comenzile se rulează din rădăcina proiectului în PowerShell. Pune perechile
originale JPG–XML sub `data/raw/PKLot/UFPR05/Cloudy/<dată>/` sau indică
folderul care conține directoarele camerelor prin `--dataset-root`.
Arhiva completă are 4,6 GB. Dacă ai subsetul folosit la INT-02, îl poți reutiliza.
[PKLot, Universitatea Federală din Paraná](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/)

Manifestul din proiect are 106 perechi pentru `train`, 18 pentru `validation`
și 56 pentru `test`, cu zile distincte de captură. Pentru o rulare rapidă a
baseline-ului pe 5 imagini de validare:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --split validation --limit 5 --output-dir outputs/eval_baseline
```

Calibrează pe întregul split `validation`, cu rezoluția de inferență pe care
vrei să o evaluezi. Exemplul folosește setările detectorului din INT-02.
Pentru rezoluția implicită din GUI, folosește `--imgsz 1920` la calibrare.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --calibrate --model models/yolo11n.pt --conf 0.25 --imgsz 640 --device cpu --output-dir outputs/eval_validation
```

Tabelul din `summary.csv` compară baseline-ul `overlap 0.15`, pragurile
`0.10`, `0.20`, `0.30` și regula centrului. Pentru toate variantele se
folosesc aceleași imagini și se calculează o singură dată detecțiile YOLO pe
imagine. Câștigă cel mai mare F1 micro pentru `OCCUPIED`, apoi precizia în
caz de egalitate. Dacă și precizia este identică, câștigă prima regulă în
ordinea din tabel. Baseline-ul apare primul.

După ce ai fixat configurația din `selection.json`, rulează o singură dată
evaluarea finală pe întregul split `test`:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --final-test outputs/eval_validation/selection.json --output-dir outputs/eval_test
```

Comanda citește regula, pragul și setările YOLO selectate. Verifică hashurile
manifestului și modelului. Dacă ai mutat greutățile, poți indica noua cale cu
`--model`. Fiecare rulare scrie într-un director nou.

- `per_image.csv` include TP, TN, FP și FN, metricile, timpii de predicție și
  ID-urile locurilor marcate greșit sau excluse pentru lipsa unei etichete valide.
- `summary.csv` adună numărătorii înainte de calculul metricilor și afișează
  rezultate globale și pe cameră și vreme, împreună cu numărul de imagini,
  sesiuni, locuri evaluate și locuri excluse. Timpul de predicție este
  detecția plus geometria. Încărcarea modelului apare separat în `run.json`.
- `error_cases.csv` arată câte un cadru cu cele mai multe FP și FN, dacă
  există, pentru fiecare regulă. Folosește imaginea, XML-ul și ID-urile din
  tabel pentru inspectare. Perechile care nu pot fi procesate apar cu eroare în
  `per_image.csv`. O calibrare cu erori sau fără locuri evaluate nu scrie o selecție.

Metricile măsoară ocuparea locurilor, cu `OCCUPIED` drept clasă pozitivă.
Manifestul din proiect acoperă doar camera UFPR05 în condiții
`cloudy`. Cadrele din aceeași zi sunt corelate, iar scorurile acestui
subset descriu acea cameră și vreme. Pentru o comparație pe mai multe camere
și condiții meteo, construiți un manifest extins cu `scripts.build_manifest`
și recalibrați pe splitul de validare al acelui manifest.

## Rezultatele pe manifestul din proiect

Rularea a folosit `yolo11n.pt`, `conf=0.25`, `imgsz=640` și CPU,
în acord cu configurația INT-02. Pentru arhiva extrasă local, adaugă
`--dataset-root data/raw/PKLot/PKLot/PKLot` la comenzile de mai sus.

| Regulă | Prag | TP | TN | FP | FN | F1 ocupat pe validation |
|---|---:|---:|---:|---:|---:|---:|
| Overlap (baseline) | 0.15 | 493 | 5 | 0 | 222 | 0.8162 |
| Overlap | 0.10 | 520 | 5 | 0 | 195 | 0.8421 |
| Overlap | 0.20 | 484 | 5 | 0 | 231 | 0.8073 |
| Overlap | 0.30 | 417 | 5 | 0 | 298 | 0.7367 |
| Centru | | 410 | 5 | 0 | 305 | 0.7289 |

Pragul `0.10` a obținut cel mai bun F1 și a recuperat 27 de locuri ocupate
față de baseline. Validarea a avut 715 locuri ocupate și doar 5 libere din 720
de observații, deci oferă puține date despre riscul de a marca locuri libere
ca ocupate.

Evaluarea finală cu `overlap 0.10` a procesat 56 de imagini și 2.240 de
observații de ocupare, cu zero etichete excluse. A obținut TP 350, TN 1.814,
FP 73, FN 3, Accuracy 96,61%, Precision 82,74%, Recall 99,15% și F1 90,21%.
Timpul mediu de predicție a fost 50,5 ms pe imagine. Rezultatele sunt pentru
camera UFPR05, vreme înnorată, într-o singură zi de test.

În cadrul de validare `2013-04-12_15_40_10.jpg`, baseline-ul a ratat
16 locuri ocupate, iar pragul selectat a ratat 15. În test, cadrul
`2013-04-14_09_40_04.jpg` are patru locuri libere marcate ca ocupate
(5, 16, 20 și 32), iar `2013-04-14_10_50_05.jpg` are un loc ocupat
marcat ca liber (29).

Ca verificare suplimentară locală, am repetat calibrarea pe aceleași 18 imagini
cu `imgsz=1920` și `conf=0.15`. A câștigat `overlap 0.15` (F1 `99,86%` pe
validarea dominată de locuri ocupate). Pe cele 56 imagini de test UFPR05/Cloudy
deja folosite în experimentul precedent, a obținut TP `345`, TN `1.868`, FP
`19`, FN `8` și F1 `96,23%`. Acesta este un experiment local pe un test deja
inspectat, nu testul pe trei camere de mai jos.

## Validare extinsă pe trei camere

Manifestul [eval_expanded_validation.csv](../configs/eval_expanded_validation.csv)
conține 216 imagini din 24 de zile distincte, cu 24 de imagini pentru fiecare
combinație cameră–vreme. Pentru fiecare combinație am ales trei sesiuni și am
eșantionat opt cadre la intervale regulate în ordinea fișierelor. Zilele din
manifestul inițial au fost excluse. Pentru UFPR04 pe vreme înnorată, am
înlocuit sesiunea din 28 decembrie 2012, cu contururi incomplete, cu cea din
27 decembrie 2012.

Toate configurațiile folosesc aceleași cadre, greutățile `yolo11n.pt` și CPU.
Sunt 12.066 observații de ocupare evaluate și 30 excluse din cauza etichetelor
lipsă sau invalide. Tabelul arată regula cu cel mai mare F1 pentru fiecare
configurație a detectorului.

| Dimensiune YOLO | Încredere | Regulă | FP | FN | F1 ocupat pe validation |
|---:|---:|---|---:|---:|---:|
| 640 | 0.25 | Overlap 0.10 | 146 | 3.724 | 56,04% |
| 1280 | 0.25 | Overlap 0.30 | 30 | 2.545 | 73,90% |
| 1280 | 0.15 | Centru | 2 | 2.056 | 80,07% |
| 1920 | 0.15 | Centru | 2 | 682 | 94,15% |

Configurația selectată este `imgsz=1920`, `conf=0.15` și regula centrului.
Are 94,33% acuratețe pe validare și un timp mediu de predicție de aproximativ
203 ms pe imagine pe CPU. F1 pe cameră este 86,88% pentru PUCPR, 99,83% pentru
UFPR04 și 99,67% pentru UFPR05. Pe vreme înnorată este 95,20%, pe ploaie
92,89%, iar pe vreme însorită 94,41%.

GUI-ul pornește cu `imgsz=1920`, `conf=0.15` și regula centrului, configurația
selectată în acest benchmark. Regula de acoperire rămâne disponibilă pentru
comparație. CLI-ul `main.py` păstrează regula de acoperire ca valoare implicită;
pentru configurația selectată se folosește `--method center --conf 0.15
--imgsz 1920 --device cpu --model models/yolo11n.pt`.

PUCPR concentrează 666 dintre cele 682 de locuri ocupate ratate. În
`PUCPR/Sunny/2012-11-20/2012-11-20_10_24_40.jpg`, regula centrului ratează
77 de locuri ocupate. Testul de mai jos folosește zile care lipsesc din ambele manifeste.

Pentru a reproduce calibrarea, folosește un director de ieșire nou și
repetă comanda pentru fiecare pereche de dimensiune și încredere din tabel:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --dataset-root data/raw/PKLot/PKLot/PKLot --manifest configs/eval_expanded_validation.csv --calibrate --imgsz 1920 --conf 0.15 --output-dir outputs/eval_expanded_repro
```

## Test pe zile noi din cele trei camere

Manifestul [eval_expanded_final.csv](../configs/eval_expanded_final.csv) combină
cele 216 imagini de validare de mai sus cu 72 imagini de test: câte opt cadre
dintr-o zi nouă pentru fiecare combinație cameră–vreme. Generatorul folosește
seed `42`, exclude zilele din validarea extinsă și din manifestul inițial și
verifică înainte de inferență că fiecare cadru selectat are cel puțin 90% din
locuri etichetate valid. Criteriul de calitate nu folosește predicțiile.

Prima selecție automată a inclus `PUCPR/Sunny/2012-11-07`, unde aproape toate
locurile din XML erau fără atributul `occupied`: 792 de observații au fost
excluse pe testul inițial de 72 de imagini (F1 `92,57%` pe 3.240 de observații
evaluate). După această verificare de calitate, generatorul a ales
`PUCPR/Sunny/2012-10-27`. Restul celor opt zile au rămas identice. Raportăm
ambele rulări pentru transparență; selecția revizuită a avut loc după prima
rulare de test și nu trebuie prezentată ca un test complet neatins.

Am repetat calibrarea cu același split de validare și manifestul combinat.
Regula centrului a rămas câștigătoare, cu F1 `94,15%` pe 12.066 de observații
evaluate și 30 excluse. `selection.json` a fixat greutățile, pragul de
încredere `0.15`, dimensiunea `1920` și regula centrului pentru test.

| Set de test revizuit | Imagini | Locuri evaluate | Excluse | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 ocupat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trei camere, trei vremi, nouă zile | 72 | 4.028 | 4 | 1.078 | 2.788 | 0 | 162 | 95,98% | 100,00% | 86,94% | 93,01% |

F1 pe cameră: PUCPR `87,33%`, UFPR04 `99,88%`, UFPR05 `99,09%`.
F1 pe vreme: înnorat `99,01%`, ploaie `90,89%`, soare `97,25%`.
Timpul mediu de predicție a fost `917 ms` pe imagine pe CPU, fără încărcarea
modelului. Acesta este un timp observat pe sistemul de test, dependent de
rezoluția imaginilor și de hardware.

Toate cele 72 de perechi au fost procesate fără eroare. Cadrul
`PUCPR/Rainy/2012-10-26/2012-10-26_19_30_05.jpg` a avut 58 de locuri ocupate
prezise ca libere; el este un exemplu util pentru analiza ratărilor.
Cele nouă zile nu surprind toată variația PKLot, iar cadrele aceleiași zile
sunt corelate. Nu folosim acest rezultat pentru a pretinde generalizare la
orice parcare sau cameră.

Reproducere, din rădăcina proiectului, cu folderul ce conține `PUCPR`,
`UFPR04` și `UFPR05`:

```powershell
$datasetRoot = 'D:\path\to\PKLot'
.\.venv\Scripts\python.exe -m scripts.build_holdout_manifest --dataset-root $datasetRoot --output configs/eval_expanded_final.csv
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --dataset-root $datasetRoot --manifest configs/eval_expanded_final.csv --calibrate --model models/yolo11n.pt --conf 0.15 --imgsz 1920 --device cpu --output-dir outputs/final_validation
.\.venv\Scripts\python.exe -m scripts.evaluate_dataset --dataset-root $datasetRoot --manifest configs/eval_expanded_final.csv --final-test outputs/final_validation/selection.json --output-dir outputs/final_test
```

Rapoartele locale includ `summary.csv`, `per_image.csv`, `error_cases.csv`,
`run.json` și `selection.json` pentru calibrare. Imaginile, greutățile și
rapoartele generate rămân în afara Git; manifestul și rezultatele agregate
sunt versionate aici.
