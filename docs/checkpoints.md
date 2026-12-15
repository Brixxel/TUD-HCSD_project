# Modellgewichte

Lokal am 15.12.2026 berechnete SHA256-Werte; sie identifizieren die vorhandenen
Dateien, nicht zwingend einen vom Anbieter veroeffentlichten Referenzhash.
Gewichte nicht committen. Quellen und Rechte vor Nutzung pruefen.

| Modell und Datei | Quelle | SHA256 |
| --- | --- | --- |
| StyleGAN2-ADA: `external/checkpoints/ffhq.pkl` | [NVIDIA](https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl) | `a205a346e86a9ddaae702e118097d014b7b8bd719491396a162cca438f2f524c` |
| ElasticFace-Arc: `external/checkpoints/elasticface_arc/295672backbone.pth` | [ElasticFace-Arc-Ordner](https://drive.google.com/drive/folders/1q3ws_BQLmgXyiy2msvHummXq4pRqc1rx?usp=sharing), verlinkt im [Upstream-Repo](https://github.com/fdbtrs/ElasticFace) | `8ea1772a9dc0e95b77c171a1713f667f353d86ad66f2e3d418e7973360d2fb28` |
| InsightFace-Detektor: `~/.insightface/models/buffalo_l/det_10g.onnx` | [InsightFace Model Zoo](https://github.com/deepinsight/insightface/wiki/Model-Zoo) | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |

Der verwendete StyleGAN2-ADA-Code hat Commit
`d72cc7d041b42ec8e806021a205ed9349f87c6a4`. Das InsightFace-Paket kann weitere
Gewichte enthalten; das Alignment verwendet nur den Detektor. Modell- und
Datensatzbedingungen stehen in [LICENSES.md](LICENSES.md).

Hash unter macOS pruefen: `shasum -a 256 DATEI`.
