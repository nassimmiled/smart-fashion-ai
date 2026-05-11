# Smart Fashion AI

Virtual try-on application powered by [OOTDiffusion](https://github.com/levihsu/OOTDiffusion). Upload a clothing item (t-shirt, pants, dress) and a model photo to generate realistic try-on results.

## Features

- **Half Body Mode (HD)** — optimized for upper body items (t-shirts, shirts, jackets)
- **Full Body Mode (DC)** — supports upper body, lower body, and dresses
- **Adjustable parameters** — control quality, number of results, guidance scale, and seed
- **Gradio Web UI** — easy-to-use browser interface

## Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/YOUR_USERNAME/smart-fashion-ai.git
cd smart-fashion-ai
```

### 2. Create Environment

```bash
conda create -n smart-fashion-ai python=3.10 -y
conda activate smart-fashion-ai
```

### 3. Run Setup Script

```bash
bash scripts/setup.sh
```

This will:
- Clone the OOTDiffusion repository
- Install all Python dependencies
- Download model checkpoints from Hugging Face (~10GB)

### 4. Launch the App

```bash
python app/main.py
```

Open http://localhost:7860 in your browser.

For a public shareable link:
```bash
python app/main.py --share
```

## Usage

1. Upload a **model/person photo** (clear, front-facing works best)
2. Upload a **clothing item** image (clean/white background recommended)
3. Select the **mode** (Half Body for t-shirts, Full Body for full outfits)
4. Choose the **clothing category**
5. Click **Generate Try-On**

## Requirements

- Python 3.10+
- CUDA-capable GPU with at least 8GB VRAM (recommended)
- ~10GB disk space for model checkpoints

## Docker

```bash
docker build -t smart-fashion-ai .
docker run -p 7860:7860 --gpus all smart-fashion-ai
```

## Project Structure

```
smart-fashion-ai/
├── app/
│   ├── main.py          # Gradio web app
│   └── pipeline.py      # OOTDiffusion inference wrapper
├── scripts/
│   ├── setup.sh         # One-click setup script
│   └── download_models.py
├── sample_images/       # Example images for testing
├── outputs/             # Generated results
├── requirements.txt
├── Dockerfile
└── README.md
```

## Credits

- [OOTDiffusion](https://github.com/levihsu/OOTDiffusion) — Xu et al., AAAI 2025
