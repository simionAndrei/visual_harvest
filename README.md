# 🌱 Visual Harvest: Self-Supervised Learning for Lettuce Growth Analysis (European Horticulture Congress 2024)  

### ✨ SimCLR & Barlow Twins pretraining + Multi-target regression on lettuce RGB images

---

## 🌿 Overview  

This repository contains a full pipeline for **self-supervised learning on lettuce images** using:

- 🟢 **SimCLR** (contrastive learning) aka plantSimCLR
- 🔵 **Barlow Twins** (redundancy reduction) aka plantBT 
- ⚪ **ImageNet ResNet18** (baseline encoder)

followed by a **downstream regression head** that predicts the 5 lettuce growing parameters:

1. 🥬 FreshWeight
2. 🌾 DryWeight
3. 📏 Height  
4. 🌀 Diameter  
5. 🍃 LeafArea  

The system benchmarks all three encoders and produces:

- 📊 per-parameter MAE, RMSE, R²  
- 📈 scatter plots  
- 🧾 CSV with results  

---

## 📁 Project Structure

```
VISUAL_HARVEST/
│
├── data/
│   ├── RGBImages/           # RGB_i.png
│   ├── DepthImages/         # (optional, unused for now)
│   ├── GroundTruth/         # GroundTruth_All_Images.json
│   └── ...
│
├── dataset.py               # plantSimCLR/plantBT dataset
├── dataset_regression.py    # Regression dataset
│
├── plant_simclr.py          # SimCLR training
├── plant_bt.py              # Barlow Twins training
│
├── regressor.py             # Frozen encoder + regression head
├── metrics.py               # MAE / RMSE / R² helpers
├── plots.py                 # y_true vs y_pred plots
├── benchmark.py             # SSL → regression → eval pipeline
│
└── train_regression.py      # Entry point for full benchmark
```

---

## 🧠 Pretraining: SimCLR & Barlow Twins (RGB Only)

We use **ResNet18 encoders**:

- plantSimCLR learns via **contrastive augmentations**
  <p align="center">
  <img src="images/plantSimCLR_pipeline.png" width="750">
  </p>
- plantBT learns by **redundancy reduction between augmented views**
  <p align="center">
  <img src="images/plantBT_pipeline.png" width="750">
  </p>

These models do **not** use labels.

### 🚀 Train SimCLR

```bash
python plant_simclr.py
```

### 🚀 Train Barlow Twins

```bash
python plant_bt.py
```

Both produce pretrained weights:

```
simclr_resnet18_lettuce.pth
barlow_resnet18_lettuce.pth
```

---

## 🎯 Regression Task (Downstream)

We freeze the encoder, attach a small MLP regression head, and train to predict 5 traits.

### ⭐ Smart features in this repo:
- ✔️ **target normalization** per-trait  
- ✔️ training on normalized space  
- ✔️ **de-normalized evaluation**  
- ✔️ per-trait metrics  
- ✔️ a clean **ALL metric** (mean of MAE/RMSE/R² across 5 tasks)  
- ✔️ validation split with fixed seed  

---

## 🧪 Run the full benchmark (ImageNet, plantSimCLR, plantBT)

Just run:

```bash
python train_regression.py
```

This will:

- Train 3 regression heads (one per encoder)
- Evaluate each
- Save:

```
results/
    regression_metrics.csv
    ImageNet_*.png
    SimCLR_*.png
    BarlowTwins_*.png
```

## 🐍 Conda Environment Setup

```bash
conda create -n harvest python=3.10 -y
conda activate harvest

# GPU version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# or CPU version
pip install torch torchvision torchaudio

# other deps
pip install numpy pandas matplotlib scikit-learn tqdm seaborn rich
```

---

## 🔧 Future Work

- 🌈 Add depth images as a 4th channel for self-supervised training
- 🔍 U-Net segmentation to compute leaf area directly  
- 🪜 Fine-tune last ResNet block  
- ⚡ Convert to Lightning for cleaner trainer loops  
- 📦 Add wandb logging  

## 🌟 Acknowledgements
This research was part of the 🥬**TTW Perspectief programme “Sky High”**🌱,  
supported by the **Dutch Research Council (NWO)**.  
More information can be found **[here](https://www.sky-high.info/clusterd)**.
