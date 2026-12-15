# Privacy Risks in Synthetic Face Generation

## Projektstruktur

- `src/`: Notebooks und wiederverwendbarer Python-Code.
- `external/`: Lokale Bilder, Modelle und Embeddings; nicht im Git-Repository.
- `results/`: Aggregierte Ergebnisse.
- `configs/`: Gemeinsame Einstellungen.
- `tests/`: Automatisierte Tests.
- `docs/`: Forschungsplan und Herkunfts- und Lizenznachweise.

## Ablauf

1. `src/01_generate_faces.ipynb`: Bilder erzeugen.
2. `src/03_align_faces.ipynb`: Gesichter ausrichten.
3. `src/04_embed_faces.ipynb`: Embeddings berechnen.
4. `src/05_check_results.ipynb`: Ergebnisse pruefen und visualisieren.

Installation, Downloads und Pfade: [Datenvorbereitung](docs/data_preparation.md).

## Datenschutz

Echte Gesichtsbilder, Embeddings und Modellgewichte bleiben in `external/` und
gehoeren nicht ins Repository. Notebook-Ausgaben vor einem Commit entfernen;
in `results/` nur aggregierte Ergebnisse ablegen. Fuer FFHQ und andere externe
Ressourcen gelten separate Nutzungsbedingungen; siehe [Lizenzen](docs/LICENSES.md).
