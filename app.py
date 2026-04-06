import os
import io
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import pytorch_lightning as pl
from pytorch_metric_learning.losses import ArcFaceLoss

# ── PAGE CONFIG ────────────────────────────────────────────────────
st.set_page_config(page_title="Stonex Classifier", page_icon="🪨", layout="centered")

# ── MODEL ──────────────────────────────────────────────────────────
class StoneNet(pl.LightningModule):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0
        )
        embed_dim = self.backbone.num_features

        self.projector = nn.Sequential(
            nn.BatchNorm1d(embed_dim * 2),
            nn.Linear(embed_dim * 2, 384, bias=False),
            nn.BatchNorm1d(384),
        )

        self.loss_fn = ArcFaceLoss(
            num_classes=num_classes,
            embedding_size=384,
            margin=0.3,
            scale=30
        )

    def forward(self, x):
        f = self.backbone.forward_features(x)
        cls = f[:, 0]
        patch_mean = f[:, 1:].mean(dim=1)
        return self.projector(torch.cat([cls, patch_mean], dim=1))


# ── CLASS NAMES (FIXED) ────────────────────────────────────────────
ALL_CLASS_NAMES = sorted([
    "Algae Vitrum", "Alaska White", "Amazonite", "Amazon Blush",
    "Amozonita", "Ammazza", "Ancora", "Aphrodite", "Aquabella",
    "Aqua Patagonia Extra", "Artico", "Aventurine", "Avocado",
    "Avocatus", "Azul Bahia", "Azul Brichani", "Azul Calcite", "Azulado",
    "Basaltino", "Beige Travertino", "Bianco Eliptus", "Bianco Lasa",
    "Bianco Lazuli", "Bianco Moronus", "Bianco Reale Cream All Variation",
    "Bianco Siena", "Bianco_Vogue", "Black Marquina", "Blue Onyx",
    "Breccia Aura", "Bulberry Beige", "Bulberry Grey",
    "Calacatta Caldiya", "Calacatta Picasso", "Carrara", "Celina Grey",
    "Chianti", "Cosmic Gold", "Corteccia", "Cream Wave Onyx",
    "Crema Elysee", "Crema Marfil", "Crema Purrisima", "Crema Siena",
    "Crema Uno", "Crystal Yellow Onyx", "Dark Emperador", "Dior Pearl",
    "Dover White", "Ebony Travertino", "Emerald Crystallo",
    "Emerald Flame", "Emerald Harmony", "Estremoz", "Fantasy Brown",
    "Ferragamo Beige Variations", "Flortine Beige", "Fontana",
    "French Brown", "Fusion Black", "Golden Spider", "Granello",
    "Green Jadezcala", "Grey Bardilo", "Grey Flurry", "Grey Granitilo",
    "Grey Saint Laurent", "Grey Saran Coline", "Grey Travertino",
    "Grey Williams", "Grey Williams Italy", "Griccia Onyx",
    "Grigio Fiasco", "Grigio Fusion", "Grigio Trambisera",
    "Grigio_Broze_Amani", "Hermes Grey", "Honey Onyx", "Ice Berg",
    "Icicle Onyx", "Indian Tobacco", "La Tella", "Lagos", "Lasa_Covelano",
    "Lavanto", "Lazurite", "Lemurian Blue", "Lilac White", "Mango Onyx",
    "Marco Polo", "Masa grey", "Metal Rust", "Mocca Cream All variations",
    "Mont Sierra", "Nebula", "Nero Saint Laurent", "Noche Travertino",
    "Nozet Florry", "Obsidian", "Omni Bianco", "Opus", "Oracle Grey",
    "Oreo Grey", "Ottoman Beige", "Palissandro Bronzo", "Panda White",
    "Pantheon", "Parquet", "Patagonia", "Patanal", "Patina",
    "Peach Onyx", "Phantus Hydro", "Pietra Finno", "Pigus White",
    "Pink Onyx", "Pink Valencia", "Pirgon", "Platinum Gold",
    "Pico Dorado", "Polaris", "Polurrian", "Red Alikante", "Red Lavante",
    "Red Verona", "Rivera Black", "Rosso Lavante", "Silver Potro",
    "Silver Serpegiantte", "Silver Travertino", "Soda Lite Blue",
    "Spider Beige", "Statuario",
    "Statuario_Barattini", "Superio Beige", "Superior Beige",
    "Tempest", "Thassos", "Thassos_Novelato", "Tiffany",
    "Tiger Onyx", "Tobacco Brown", "Tropical All Variations",
    "Tropical Storm", "Twilight", "Valle Rossa", "Verde Fusion",
    "Verde Karzai", "Verde Onyx", "Verde Patagonia Extra",
    "Verde Vermont", "Vibranium", "Vietnam White", "White Onyx",
    "Zebrano",
])


# ── AUTO DETECT NUM_CLASSES ────────────────────────────────────────
def get_num_classes_from_ckpt(path):
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck)

    for k, v in sd.items():
        if "loss_fn.W" in k:
            return v.shape[1]

    raise ValueError("Could not detect class count from checkpoint")


# ── LOAD MODEL ─────────────────────────────────────────────────────
@st.cache_resource
def load_model(ckpt_path="Copy of best.ckpt"):
    try:
        device = torch.device("cpu")
        abs_path = os.path.abspath(ckpt_path)

        if not os.path.exists(abs_path):
            return None, f"Checkpoint not found: {abs_path}"

        num_classes = get_num_classes_from_ckpt(abs_path)

        model = StoneNet.load_from_checkpoint(
            abs_path,
            num_classes=num_classes,
            map_location=device,
            strict=True,
        )

        model.eval()
        return model, None

    except Exception as e:
        return None, str(e)


# ── PREDICTION ─────────────────────────────────────────────────────
def predict(image: Image.Image, model, top_k=5):
    transform = A.Compose([
        A.Resize(518, 518),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    img = np.array(image.convert("RGB"))
    inp = transform(image=img)["image"].unsqueeze(0)

    with torch.no_grad():
        emb = model(inp)
        W = F.normalize(model.loss_fn.W.float(), dim=0)
        emb = F.normalize(emb.float(), dim=1)

        logits = torch.matmul(emb, W) * 10
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    top_idx = np.argsort(probs)[-top_k:][::-1]

    return [
        (ALL_CLASS_NAMES[i], float(probs[i]))
        for i in top_idx
    ]


# ── UI ─────────────────────────────────────────────────────────────
st.title("🪨 Stonex - Stone Classifier")

model, err = load_model("Copy of best.ckpt")

if err:
    st.error(err)
    st.stop()

st.success("Model loaded successfully ✅")

file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg", "webp"])

if file:
    image = Image.open(file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    results = predict(image, model)

    st.subheader("Top Predictions:")
    for i, (cls, prob) in enumerate(results):
        st.write(f"{i+1}. {cls} — {prob*100:.2f}%")