# Bilderzeugung und Datensaetze vorbereiten

Dieses Runbook ist die gemeinsame Arbeitsanweisung fuer alle Teammitglieder.
Es beschreibt die Soll-Pipeline und die spaeter zu protokollierenden Schritte;
es bestaetigt nicht, dass die Downloads oder Skripte bereits ausgefuehrt wurden.

## Status und Freigabe vor Datenzugriff

**FFHQ vorerst nicht fuer Identity-Matching laden oder auswerten.** Die
offizielle FFHQ-Seite sagt ausdruecklich, dass der Datensatz nicht fuer die
Entwicklung oder Verbesserung von Gesichtserkennungstechnologie bestimmt ist.
Die geplante Auswertung mit Identitaets-Embeddings faellt moeglicherweise
darunter. Holt vor Nutzung eine schriftliche Klaerung der Rechteinhaber und
die Freigabe der Betreuung ein. Wenn diese Freigabe ausbleibt, FFHQ aus der
Vergleichsstudie weglassen oder eine rechtlich freigegebene Alternative waehlen;
nicht still auf einen Mirror ausweichen. Siehe [Lizenzuebersicht](LICENSES.md).

Die Pipeline ist noch nicht ausfuehrbar: `notebooks/00_setup.ipynb`,
`requirements.txt`, `configs/default.yaml`, `src/generate.py`,
`src/data/celeba_subset.py`, ein FFHQ-Subset-Downloader und `src/align.py`
muessen erst erstellt und getestet werden. Bis dahin keine Voll-Laeufe starten.

## Gemeinsame Regeln

1. Verwendet dieselbe private, nur fuer das Team freigegebene Drive-Ablage
   `P6_data/`. Keine Links mit allgemeinem Zugriff. Legt dort an:

   ```text
   P6_data/
   |-- checkpoints/
   |-- celeba/
   |-- ffhq/
   |-- synth/
   |-- aligned/
   |-- embeddings/
   `-- private_qualitative/
   ```

2. Tragt den tatsaechlichen Drive-Pfad in `P6_DATA_ROOT` bzw. in
   `configs/default.yaml` ein. Bei geteilten Drives kann der Colab-Pfad anders
   als `/content/drive/MyDrive/P6_data` sein. Nicht in `src/` oder ins Git-Repo
   kopieren.
3. Nutzt dieselbe freigegebene Config, denselben Seed, dieselben Paketversionen
   und dieselben Git-Commits der externen Abhaengigkeiten. Sobald `00_setup`
   verfuegbar ist, startet jede Person eine neue Colab-Runtime, waehlt GPU und
   fuehrt das Notebook von oben bis unten aus. Speichert dessen `env_info.json`
   ausserhalb des Repos auf Drive.
4. Protokolliert Quelle, Abrufdatum, Dateigroesse, SHA256, Lizenz/Agreement,
   Auswahl-Seed, Manifest-SHA256 und Skript-/Config-Commit. Fuer FFHQ ausserdem
   pro Bild URL, Flickr-Lizenz und erwartete sowie beobachtete MD5.
5. Keine echten Bilder, Identitaetslabels, Embeddings, Gewichte, privaten
   Vergleiche, Tokens oder Drive-Manifeste committen. Referenzbilder und
   Nearest-Neighbour-Paare duerfen ausschliesslich in `private_qualitative/`
   liegen. Reale Bilder duerfen nicht in Slides, ausser nach ausdruecklicher
   Freigabe. Nur aggregierte, gepruefte Plots duerfen nach `results/`.

## 1. Colab, Generator und Checkpoint

Fuehrt diesen Schritt einmal pro frischer Runtime durch, sobald
`notebooks/00_setup.ipynb` und die Runtime-Requirements eingecheckt sind:

1. Colab Runtime auf GPU stellen und das Setup-Notebook ausfuehren. Drive
   einhaengen und `P6_DATA_ROOT` auf den Teamordner setzen. Fuer ein privates
   GitHub-Repo den Token ausschliesslich aus Colab Secrets lesen (Secret z. B.
   `GITHUB_TOKEN`); nie in Notebook-Zellen, Git-URLs, Outputs oder Logs
   schreiben. Nach dem Clone die Remote-URL ohne Token kontrollieren.
2. `pip install -r requirements.txt` ausfuehren. `requirements.txt` muss aus
   einer frischen Colab-Runtime erzeugt und mit konkreten `==`-Pins committet
   werden. Nicht die Versionen eines lokalen Rechners uebernehmen.
3. Externe Generator-Kopie ausserhalb des Repos installieren. Auf den von der
   Config festgelegten Commit pinnen und diesen Commit in `env_info.json` bzw.
   dem Laufmanifest notieren:

   ```bash
   git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git \
     /content/stylegan2-ada-pytorch
   git -C /content/stylegan2-ada-pytorch rev-parse HEAD
   pip install ninja
   ```

   PyTorch/CUDA-Custom-Ops koennen mit einer aktuellen Colab-Runtime nicht
   kompilieren. Eine Warnung mit erfolgreichem CPU-Referenz-Fallback ist fuer
   diesen Umfang akzeptabel; protokolliert sie. Bei einem Ladefehler zuerst
   Runtime- und Commit-Kombination dokumentieren. StyleGAN3 nur als bewusst
   freigegebene Alternative einsetzen, API und Pickle mit dem Smoke-Test pruefen
   und die tatsaechliche Repository-URL und den Commit festhalten. Generatoren
   nicht zwischen Teammitgliedern unprotokolliert wechseln.
4. Checkpoint nur einmal in den privaten Drive-Ordner laden. Der offizielle
   StyleGAN2-ADA-Checkpoint ist `ffhq.pkl` (1024x1024):

   ```bash
   wget -c -O "$P6_DATA_ROOT/checkpoints/ffhq.pkl" \
     https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl
   sha256sum "$P6_DATA_ROOT/checkpoints/ffhq.pkl"
   ```

   Prueft den Hash nach dem Upload bzw. Download erneut und tragt den wirklichen
   Wert in [checkpoints.md](checkpoints.md) ein. Erwartete Hashes nicht raten.
5. Erst einen Smoke-Test mit vier Seeds ausfuehren. Bilder visuell auf
   Vollstaendigkeit, Farbe und plausible Ausgabe pruefen. Den Smoke-Test in
   einem separaten temporaeren Unterordner ablegen und nicht mit dem finalen
   Manifest vermischen.
6. Nach erfolgreichem Smoke-Test genau 200 Bilder fuer jede Config-ψ aus
   `0.5`, `0.7`, `1.0` erzeugen. Fuer alle ψ dieselben Seeds `0..199` verwenden;
   Z pro Seed mit eigenem `numpy.random.RandomState(seed)` erzeugen und
   `noise_mode="const"` setzen. Damit bleiben Z-Vektoren unabhaengig von der
   Batch-Groesse. Je ψ nach
   `P6_data/synth/psi_0.5/`, `psi_0.7/`, `psi_1.0/` schreiben. Je Ordner ein
   `manifest.csv` mit mindestens Seed, ψ, relativem Pfad, Checkpoint-SHA256,
   Config-Hash und Generator-Commit ablegen. Erwartet insgesamt 600 finale
   Bilder; keine PNGs ins Repo kopieren.

## 2. CelebA-Subset

1. Vor dem Download die [offizielle CelebA-Seite](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
   lesen und dem Dataset Agreement zustimmen. Agreement, Abrufdatum und
   genehmigten Team-Speicherort in der Projekt-Dokumentation bzw. im internen
   Laufprotokoll festhalten. Keine Kaggle-Mirrors verwenden.
2. Von der offiziellen Quelle `img_align_celeba.zip` und
   `Anno/identity_CelebA.txt` beschaffen; optional
   `list_eval_partition.txt`. Das ZIP in Drive belassen. Fuer jede Colab-Session
   das ZIP nach `/content/` kopieren und dort entpacken, statt tausende kleine
   Dateien direkt von Drive zu lesen:

   ```bash
   cp "$P6_DATA_ROOT/celeba/img_align_celeba.zip" /content/
   mkdir -p /content/celeba
   unzip -q /content/img_align_celeba.zip -d /content/celeba
   sha256sum "$P6_DATA_ROOT/celeba/img_align_celeba.zip" \
     "$P6_DATA_ROOT/celeba/identity_CelebA.txt"
   ```

   Identitaetsdatei aus dem offiziellen Anno-Archiv in denselben Drive-Ordner
   legen; Dateinamen und SHA256 im internen Downloadprotokoll notieren.
3. `src/data/celeba_subset.py` muss mit dem Seed aus der Config arbeiten und
   deterministisch dieselben Manifeste erzeugen. Fuer stabile Auswahl
   Identitaeten zuerst numerisch sortieren, dann mit NumPy-Generator und
   Config-Seed permutieren; nur Identitaeten mit mindestens sechs Bildern
   verwenden. Die ersten 1000 IDs bilden die Galerie; daraus je 5 verschiedene
   Bilder ziehen (5000). Die folgenden 200 IDs bilden disjunkte Queries; daraus
   je 1 Bild ziehen. Keine Query-ID darf in der Galerie vorkommen. Whitespace
   in `identity_CelebA.txt` mit einem whitespace-basierten Parser einlesen,
   nicht von genau einem Leerzeichen ausgehen.
4. `celeba_gallery.csv` und `celeba_queries.csv` mit Dateiname und Identitaet
   ausschliesslich auf dem Team-Drive ablegen. Dazu Seed, Skript-Commit,
   Config-Hash, SHA256 beider CSVs und Bildanzahl protokollieren. Die CSVs nicht
   committen.

## 3. FFHQ-Subset

Zuerst die oben genannte schriftliche Freigabe abwarten. Der folgende Ablauf ist
nicht die Freigabe zur Nutzung.

1. Die [offizielle FFHQ-Projektseite](https://github.com/NVlabs/ffhq-dataset)
   und deren Lizenz-/Datenschutzbedingungen lesen. Die offiziellen Daten liegen
   auf Google Drive; `ffhq-dataset-v2.json` enthaelt pro Index Bild-URL,
   `file_md5`, Dateipfad, Bildmetadaten und Flickr-Lizenz. Metadaten von der
   offiziellen Quelle laden, SHA256 des JSON notieren und die Metadaten privat
   auf Drive speichern.
2. Nur wenn die Freigabe vorliegt: numerische Indizes sortieren, mit dem
   festgelegten NumPy-Seed genau 5000 eindeutige Indizes ohne Zuruecklegen
   auswaehlen und die gewaehlten Indizes sortiert in einem Drive-Manifest
   fixieren. Das Manifest enthaelt Index, `file_path`, Quell-URL,
   erwartete MD5 und Flickr-Lizenz. Andere Teammitglieder verwenden genau dieses
   Manifest, statt neu zu sampeln.
3. `src/data/ffhq_subset.py` muss nur die im Manifest genannten Bilder laden.
   Nach erfolgreichem Download die MD5 der Originaldatei mit
   `image.file_md5` vergleichen. Fehler mit Index/URL protokollieren, mit
   begrenzten Wiederholungen und Pausen erneut versuchen. Google-Drive-Quota
   schrittweise abarbeiten; kein vollstaendiges 89-GB-Archiv laden. Nicht
   verifizierte Dateien quarantainieren und nicht alignen. Ein Mirror ist nur
   nach Freigabe zulaessig; Quelle, Lizenz, Aufloesung und Abweichungen fuer
   jedes betroffene Bild dokumentieren.
4. Rohbilder, Metadaten, Auswahl-Manifest, Lizenzangaben und Download-Log
   verbleiben auf dem Team-Drive. Galerieumfang fuer spaetere
   Nearest-Neighbour-Vergleiche auf 5000 halten, passend zu CelebA.

## 4. Gemeinsames Alignment

Nur eine gemeinsame Funktion aus `src/align.py` fuer synthetische, CelebA- und
FFHQ-Bilder verwenden. Detector, Config-Hash und Code-Commit fuer alle Sets
identisch halten.

1. `src/align.py` muss `FaceAnalysis` mit dem vereinbarten Detector
initialisieren (laut aktuellem Entwurf `buffalo_l`, nur Modul `detection`) und
`face_align.norm_crop(..., image_size=112)` verwenden. InsightFace-Modellpakete
koennen weitere Modellgewichte enthalten; nur den Detector laden/ausfuehren.
Protokolliert Modellname, tatsaechlich heruntergeladenen Modell-Commit/Version,
Datei-SHA256 und Nutzungsfreigabe. Klart die InsightFace-Modellbedingungen vor
der Nutzung; der MIT-Code-Lizenzhinweis deckt Gewichte nicht automatisch ab.
2. Eingaben in BGR fuer OpenCV lesen. Vor der Detektion Seitenverhaeltnis
erhalten und Bilder mit maximaler Kantenlaenge groesser als 256 mit
`INTER_AREA` auf maximal 256 verkleinern; kleinere CelebA-Bilder nicht
hochskalieren. Diese Transformationsregel, `det_size`, Provider-Reihenfolge und
Threshold in der Config fixieren. Aenderungen erfordern einen neuen
Config-Hash und ein neues Alignment fuer alle drei Sets.
3. Pro Eingabebild das groesste erkannte Gesicht anhand der Bounding-Box-Flaeche
waehlen. Kein Gesicht ergibt `status=no_face`; mehrere Gesichter ergeben
weiterhin einen Crop des groessten Gesichts und `n_faces` mit der Gesamtzahl.
Kaputte/nicht lesbare Dateien erhalten `status=error`. Fehler nie still
verwerfen.
4. Je Datensatz nach erfolgreichem Lauf eine `.npz` mit Crops als
`uint8`, Shape `(N, 112, 112, 3)`, sowie zugehoerigen relativen Quellpfaden
schreiben. Farbkanal-Konvention (RGB oder BGR) einmal festlegen und im NPZ bzw.
Laufmanifest dokumentieren. Auch bei null erfolgreichen Crops die definierte
leere Shape schreiben.
5. Je Datensatz ein `_log.csv` mit einer Zeile pro Manifest-Eingabe und
mindestens Pfad, Status, `n_faces`, `det_score` (leer, wenn nicht verfuegbar),
Fehlergrund, Quell-Hash und Alignment-Config-Hash schreiben. Erfolg/Fehlerzahl,
Erfolgsquote, Laufzeit und SHA256 der `.npz` und des Logs zusammenfassen.
Alle grossen Artefakte bleiben auf Drive.
6. Ein 16-Crop-Kontrollraster je Set erstellen. Synthetisches Raster darf nach
manueller Pruefung in `results/`; Raster mit realen Gesichtern nur in
`private_qualitative/`. Nicht in Notebooks oder CI-Ausgaben rendern, die
committet werden koennten.

## Gleiches Ergebnis verifizieren

Vor einem Vergleich muessen alle Teammitglieder mindestens Folgendes abgleichen:

| Check | Gleiches Soll |
| --- | --- |
| Setup | Colab-Python-, Torch-, CUDA-, InsightFace- und ONNXRuntime-Versionen aus `env_info.json` |
| Generator | Externer Git-Commit, Checkpoint SHA256, Seeds `0..199`, ψ `0.5/0.7/1.0`, `noise_mode=const` |
| CelebA | Dieselben offiziellen Dateien/Hashes, Auswahl-Seed und identische Drive-Manifeste |
| FFHQ | Freigabe, offizielle Metadaten-Revision/Hash, dieselben 5000 Indizes und Dateipruefungen |
| Alignment | Detector/Weight-Hash, ein Commit und Config-Hash, Resize-Regel, Detection-Parameter |
| Ergebnisse | Erwartete Anzahl, Erfolg/Fehler pro Set, gleiche relative Pfad-Manifeste |

Ein Lauf gilt nicht als reproduzierbar, wenn ein Hash/Commit oder ein Manifest
fehlt. Bei einem abweichenden Hash nicht still ueberschreiben: Ursache klaeren,
Version dokumentieren und betroffene Artefakte neu erstellen.

## Abschluss-Checkliste

- [ ] FFHQ-Nutzungsfreigabe fuer Identity-Matching schriftlich geklaert.
- [ ] Vier-Bilder-Generator-Smoke-Test visuell geprueft.
- [ ] 200 synthetische Bilder je ψ erzeugt; Manifeste und Checkpoint-Hash auf Drive.
- [ ] CelebA-Agreement akzeptiert; offizielle Dateien geprueft; 5000 Galerie- und
      200 disjunkte Query-Bilder deterministisch manifestiert.
- [ ] Bei Freigabe: FFHQ-Subset 5000 mit Metadaten-MD5 geprueft und Lizenzen
      dokumentiert.
- [ ] Alle freigegebenen Sets durch dieselbe Alignment-Funktion gelaufen;
      NPZ, vollstaendige Logs und Erfolgsquoten vorhanden.
- [ ] Kontrollraster nur gemaess Regeln fuer synthetische bzw. reale Bilder abgelegt.
- [ ] Teammitglieder haben Manifeste/Hashes verglichen; keine sensiblen Dateien
      oder Notebook-Outputs im Git-Repo.
