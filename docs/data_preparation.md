# Lokale Einrichtung

Im Projektverzeichnis eine Python-Umgebung erstellen und als Notebook-Kernel
auswaehlen:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ipykernel numpy torch pillow pyyaml requests ninja setuptools
python -m pip install opencv-python matplotlib insightface onnxruntime
```

Fuer einen Commit ohne Notebook-Ausgaben zusaetzlich `nbstripout` installieren
und einmal `nbstripout --install` ausfuehren.

## Code und Gewichte

```text
external/
  stylegan2-ada-pytorch/                  StyleGAN2-ADA-Code
  ElasticFace/backbones/iresnet.py        ElasticFace-Backbone
  checkpoints/ffhq.pkl                    StyleGAN-Checkpoint
  checkpoints/elasticface_arc/295672backbone.pth
  generated/                              generierte Bilder und Manifeste
  aligned/                                112x112-Crops und Logs
  embeddings/elasticface_arc/             Embeddings
```

- **StyleGAN:** Das Generator-Notebook klont den [NVIDIA-Code](https://github.com/NVlabs/stylegan2-ada-pytorch) und laedt [ffhq.pkl](https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl) herunter. Der verwendete Commit steht in [checkpoints.md](checkpoints.md).
- **ElasticFace:** Das Embedding-Notebook klont [ElasticFace](https://github.com/fdbtrs/ElasticFace). `295672backbone.pth` aus dem dort verlinkten [ElasticFace-Arc-Ordner](https://drive.google.com/drive/folders/1q3ws_BQLmgXyiy2msvHummXq4pRqc1rx?usp=sharing) manuell nach `external/checkpoints/elasticface_arc/` legen. Nicht Arc+, Cos oder Cos+ verwenden.
- **InsightFace:** Beim ersten Alignment kann `FaceAnalysis` das Modellpaket `buffalo_l` automatisch nach `~/.insightface/models/buffalo_l/` laden. Das Notebook verwendet nur den Detektor `det_10g.onnx`.

Fuer vorhandene Gewichte die [SHA256-Werte](checkpoints.md) vergleichen.
Lizenz- und Nutzungsbedingungen gelten auch fuer Modellgewichte: [LICENSES.md](LICENSES.md).

## Daten und Ablauf

1. `src/01_generate_faces.ipynb` oder `src/generate.py` erzeugt synthetische Bilder unter `external/`.
2. `src/03_align_faces.ipynb` richtet die in `SETS` konfigurierten Bilder aus. Es liest `path` oder `relative_path` und verwendet `id` oder `seed` als Kennung.
3. `src/04_embed_faces.ipynb` schreibt Embeddings nach `external/embeddings/elasticface_arc/`.
4. `src/05_check_results.ipynb` prueft und visualisiert die vorhandenen Ergebnisse, ohne Dateien zu schreiben.

CelebA nur von der [offiziellen Quelle](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) nach Zustimmung zum Agreement laden. FFHQ-Bilder fuer Identity-Matching erst nach schriftlicher Rechteklaerung herunterladen oder auswerten. Bilddateien und Manifeste privat ablegen und in den Notebooks konfigurieren.

`external/` ist git-ignoriert und enthaelt auch sensible biometrische Daten;
`results/` ist fuer gepruefte, aggregierte Tabellen und Plots bestimmt. Keine
echten Bilder, Embeddings, Gewichte oder Notebook-Ausgaben committen.