# Checkpoint-Provenienz

Checkpoint-Dateien gehoeren ausschliesslich in den zugriffsbeschraenkten
Team-Drive-Ordner `P6_data/checkpoints/`, nicht ins Git-Repo. Vor Verwendung
Lizenz- und Modellbedingungen pruefen; Code-Lizenz und Gewichts-Lizenz koennen
verschieden sein.

Nach jedem vollstaendigen Download SHA256 berechnen und den Wert, Dateigroesse,
Abrufdatum, abgerufene Version/URL und verantwortliche Person unten eintragen.
Die Quellen veroeffentlichen nicht fuer alle Dateien einen verbindlichen
SHA256-Wert. Die unten berechneten Hashes identifizieren die abgerufenen Bytes;
nach dem Kopieren auf Drive erneut pruefen und von einem zweiten Teammitglied
gegenpruefen lassen. Fehlende Werte bleiben offen statt geraten zu werden.

```bash
sha256sum "$P6_DATA_ROOT/checkpoints/ffhq.pkl"
sha256sum "$P6_DATA_ROOT/checkpoints/elasticface_arc/295672backbone.pth"
find "$P6_DATA_ROOT/checkpoints/insightface" -type f -print0 \
  | sort -z \
  | xargs -0 sha256sum
```

| Checkpoint | Offizielle Quelle | Datei(en) | SHA256 | Groesse / Datum / Person |
| --- | --- | --- | --- | --- |
| StyleGAN2-ADA FFHQ 1024 | [NVIDIA CDN](https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl) | `ffhq.pkl` | `a205a346e86a9ddaae702e118097d014b7b8bd719491396a162cca438f2f524c` | 363 MB; downloaded 2026-12-07; local smoke test in ignored `external/`; verify again on Drive |
| ElasticFace-Arc | [Offizielles ElasticFace-Repo und dort verlinkter Google-Drive-Ordner](https://github.com/fdbtrs/ElasticFace) | `295672backbone.pth` | **Noch zu berechnen** | Noch einzutragen |
| InsightFace Detector | [InsightFace Model Zoo](https://github.com/deepinsight/insightface/wiki/Model-Zoo) / dokumentiertes `buffalo_l`-Paket | Tatsächlich verwendete Detector-Datei(en) aus dem Modellpaket | **Noch zu berechnen** | Version, Groesse und Datum noch einzutragen |

Der lokale Generator-Smoke-Test verwendet StyleGAN2-ADA Commit
`d72cc7d041b42ec8e806021a205ed9349f87c6a4` (NVIDIA upstream). Der Checkpoint
wurde lokal geladen und fuer ein synthetisches Bild getestet; nach dem Drive-
Transfer SHA256 erneut vergleichen.

Beim InsightFace-Paket genau festhalten, welche Detection-Gewichte geladen
werden. Ein `buffalo_l`-Paket kann zusaetzliche Recognition-Gewichte enthalten;
die Alignment-Pipeline soll diese nicht ausfuehren. InsightFace weist fuer
Pretrained Models auf separate Nutzungsbedingungen hin. Vor Download und
Verwendung des Pakets Rechte fuer den konkreten Modellzweck klaeren.

Die heruntergeladenen ElasticFace- und InsightFace-Dateien samt SHA256 nicht in
Issues, PRs oder Commits anhaengen. Fuer FFHQ-Bilder gelten die pro-Bild-MD5s
aus den offiziellen Metadaten; diese sind von den Checkpoint-SHA256s getrennt.
