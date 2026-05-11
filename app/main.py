"""Smart Fashion AI — Virtual Try-On powered by OOTDiffusion."""

import os
import sys
from pathlib import Path
from datetime import datetime

import gradio as gr
from PIL import Image

PROJECT_ROOT = Path(__file__).absolute().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLE_DIR = PROJECT_ROOT / "sample_images"
OUTPUTS_DIR.mkdir(exist_ok=True)

pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        from pipeline import TryOnPipeline
        gpu_id = int(os.environ.get("CUDA_DEVICE", "0"))
        pipeline = TryOnPipeline(gpu_id=gpu_id)
    return pipeline


def virtual_tryon(
    model_image,
    cloth_image,
    model_type,
    category,
    num_samples,
    num_steps,
    guidance_scale,
    seed,
):
    if model_image is None:
        raise gr.Error("Please upload a model/person image.")
    if cloth_image is None:
        raise gr.Error("Please upload a clothing item image.")

    category_map = {"Upper Body (T-shirt, Shirt, etc.)": 0, "Lower Body (Pants, Skirt, etc.)": 1, "Dress": 2}
    cat_idx = category_map.get(category, 0)

    if model_type == "Half Body (HD)" and cat_idx != 0:
        raise gr.Error("Half Body mode only supports Upper Body items. Switch to Full Body or change the category.")

    mtype = "hd" if model_type == "Half Body (HD)" else "dc"

    pipe = get_pipeline()
    model_img = Image.fromarray(model_image) if not isinstance(model_image, Image.Image) else model_image
    cloth_img = Image.fromarray(cloth_image) if not isinstance(cloth_image, Image.Image) else cloth_image

    results = pipe.run(
        model_image=model_img,
        cloth_image=cloth_img,
        model_type=mtype,
        category=cat_idx,
        num_samples=int(num_samples),
        num_steps=int(num_steps),
        image_scale=float(guidance_scale),
        seed=int(seed),
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved = []
    for i, img in enumerate(results):
        path = OUTPUTS_DIR / f"result_{timestamp}_{i}.png"
        img.save(str(path))
        saved.append(img)

    return saved


def build_ui():
    with gr.Blocks(
        title="Smart Fashion AI",
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
        css="""
        .main-header { text-align: center; margin-bottom: 1rem; }
        .main-header h1 { font-size: 2.2rem; font-weight: 700; }
        .main-header p { color: #666; font-size: 1.1rem; }
        """,
    ) as app:
        gr.HTML("""
        <div class="main-header">
            <h1>Smart Fashion AI</h1>
            <p>Upload a clothing item and a model photo to see the virtual try-on result</p>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Upload Images")
                model_image = gr.Image(
                    label="Model / Person Photo",
                    type="pil",
                    height=400,
                )
                cloth_image = gr.Image(
                    label="Clothing Item (T-shirt, etc.)",
                    type="pil",
                    height=400,
                )

            with gr.Column(scale=1):
                gr.Markdown("### Settings")
                model_type = gr.Radio(
                    choices=["Half Body (HD)", "Full Body (DC)"],
                    value="Half Body (HD)",
                    label="Mode",
                )
                category = gr.Dropdown(
                    choices=[
                        "Upper Body (T-shirt, Shirt, etc.)",
                        "Lower Body (Pants, Skirt, etc.)",
                        "Dress",
                    ],
                    value="Upper Body (T-shirt, Shirt, etc.)",
                    label="Clothing Category",
                )
                num_samples = gr.Slider(
                    minimum=1, maximum=4, value=1, step=1,
                    label="Number of Results",
                )
                num_steps = gr.Slider(
                    minimum=10, maximum=50, value=20, step=5,
                    label="Inference Steps (higher = better quality, slower)",
                )
                guidance_scale = gr.Slider(
                    minimum=1.0, maximum=5.0, value=2.0, step=0.5,
                    label="Guidance Scale",
                )
                seed = gr.Number(
                    value=-1,
                    label="Seed (-1 for random)",
                    precision=0,
                )
                run_btn = gr.Button("Generate Try-On", variant="primary", size="lg")

        gr.Markdown("### Results")
        output_gallery = gr.Gallery(
            label="Generated Try-On Results",
            columns=2,
            height=500,
            object_fit="contain",
        )

        run_btn.click(
            fn=virtual_tryon,
            inputs=[model_image, cloth_image, model_type, category, num_samples, num_steps, guidance_scale, seed],
            outputs=[output_gallery],
        )

        gr.Markdown("""
        ---
        **Tips:**
        - For best results, use a clear front-facing photo of a person
        - Clothing items should be on a clean/white background
        - Half Body mode works best for upper body items (t-shirts, shirts)
        - Full Body mode supports upper body, lower body, and dresses
        """)

    return app


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smart Fashion AI")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args()

    app = build_ui()
    app.launch(server_name=args.host, server_port=args.port, share=args.share)
