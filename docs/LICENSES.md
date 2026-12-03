# Third-Party Licenses

The root MIT license applies only to this project's original code. This table
is a usage inventory, not a grant of rights. Retain upstream notices in external
checkouts and put any redistributed third-party license texts in docs/.

| Resource | License / terms | Permitted use | Restrictions and source |
| --- | --- | --- | --- |
| CelebA | Custom dataset agreement | Non-commercial research; internal copies at one site within the same organization | No further publication/distribution; no commercial exploitation of images or derived data. [Agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). Confirm team storage meets the internal-use condition. |
| FFHQ | Dataset/metadata/scripts: CC BY-NC-SA 4.0; individual images have their own licenses | Non-commercial use subject to attribution, change notices, share-alike and per-image terms | Explicitly not for development or improvement of facial recognition technologies. Obtain supervisor/licensor clarification for this privacy study before using an identity gallery. [Terms](https://github.com/NVlabs/ffhq-dataset#licenses). |
| StyleGAN2-ADA | NVIDIA Source Code License for StyleGAN2 with ADA | Non-commercial research/evaluation subject to the license | Not MIT; preserve notices and review separate pretrained-weight terms before downloading. [License](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/LICENSE.txt). |
| ElasticFace | CC BY-NC-SA 4.0 (upstream README) | Non-commercial use with attribution, change notices and share-alike where applicable | Check selected checkpoint and training-data terms separately; upstream refers to InsightFace dataset restrictions. [License and models](https://github.com/fdbtrs/ElasticFace). |
| InsightFace | Code: MIT; pretrained models/training data: separate non-commercial research terms | MIT code use; research model use only under applicable model terms | Do not assume MIT covers weights. Upstream now asks users to contact the maintainers for open-source recognition-model licensing. Verify the chosen detector's terms. [Policy](https://github.com/deepinsight/insightface#license). |

Sources reviewed on 2026-12-02. No datasets or checkpoints are included here.
