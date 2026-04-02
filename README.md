# 🪨 Stonex — Stone & Tile Classifier
**DINOv2 ViT-Base + ArcFace Metric Learning · PyTorch Lightning**

---

## Folder Structure Required

```
streamlit-stonex/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── best/             ← entire downloaded checkpoint folder
    └── archive/
        ├── data.pkl
        ├── data/
        ├── .format_version
        ├── .storage_alignment
        ├── byteorder
        └── version
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`

## Deploy on Streamlit Cloud

1. Push all files **including the `best/` folder** to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo → set main file to `app.py` → Deploy

> Note: The `best/` folder is ~337MB. GitHub supports files up to 100MB individually
> but the folder contains many small files so it should be fine. If you hit limits,
> use Git LFS or host on HuggingFace Hub.

## Model Architecture

| Component | Detail |
|---|---|
| Backbone | DINOv2 ViT-Base (`vit_base_patch14_dinov2.lvd142m`) |
| Embedding | CLS token + patch mean → 384-dim via projector |
| Loss | ArcFace (margin=0.3, scale=30) |
| Framework | PyTorch Lightning |
| Input size | 518×518 |
| Normalization | ImageNet mean/std |