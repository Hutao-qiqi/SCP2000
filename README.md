# SCP2000

**Resolving the phosphoproteome across scales directly from transcriptomes**

Shuye Liu¹ and Ke Gong¹,²,*  
¹ Taikang Medical School (School of Basic Medical Sciences), Wuhan University, Wuhan, China · ² Lead Contact

[SCP2000 Atlas (scp2000.cloud)](https://scp2000.cloud) · [bioRxiv Preprint](https://doi.org/10.64898/2026.11.29.769864)

SCP2000 predicts site-specific protein phosphorylation (`Y_total`) and substrate-based kinase activity (`KSEA` / `INKA`) from transcriptomes and H&E pathology slides. Candidate Ser/Thr/Tyr sites are represented from protein sequence and 3D structure rather than a fixed output layer, supporting both the human reference catalog indexed at [scp2000.cloud](https://scp2000.cloud) and custom protein sequences.

## Repository Contents

This repository contains the figure plotting scripts accompanying our preprint:

- `plotting/Fig1/` – `plotting/Fig7/`: Main figure scripts
- `plotting/FigS1/` – `plotting/FigS22/`: Supplementary figure scripts
- `plotting/compose.py` & `plotting/_lib/`: Shared layout and plotting utilities
- `figures/`: Main Figures 1–7 previews
- `requirements.txt`: Python dependencies for figure rendering

```bash
pip install -r requirements.txt
python3 plotting/compose.py FigS2 --source-data /path/to/source_data --skip-missing-images
```

Online cohort browsing and single-sample projection are available at [scp2000.cloud](https://scp2000.cloud). Pretrained weights (`10.5281/zenodo.25411519`), full inference/analysis code (`10.5281/zenodo.25411523`), and summary panel tables are archived on Zenodo and Hugging Face.

## License & Citation

- **Source code & software IP**: Software Copyright (c) 2026 Shuye Liu (sole software copyright and intellectual property owner), licensed under [Apache-2.0](LICENSE) ([`10.5281/zenodo.25411523`](https://doi.org/10.5281/zenodo.25411523)).
- **Model weights & SCP2000 Atlas**: [CC BY-NC 4.0](LICENSE-DATA) for non-commercial academic research, with commercial text and data mining reserved (see [`NOTICE`](NOTICE)). For research use only.

```bibtex
@article{liu2026scp2000,
  title        = {Resolving the phosphoproteome across scales directly from transcriptomes},
  note         = {bioRxiv v1 posted as: Virtual phosphoproteomics systematically maps kinase signaling and therapy response across human cancers},
  author       = {Liu, Shuye and Gong, Ke},
  journal      = {bioRxiv},
  year         = {2026},
  elocation-id = {2026.11.29.769864},
  doi          = {10.64898/2026.11.29.769864},
  url          = {https://www.biorxiv.org/content/10.64898/2026.11.29.769864v1}
}
```

Contact: Shuye Liu (`liushuye@whu.edu.cn`), Ke Gong (`kegong@whu.edu.cn`)
