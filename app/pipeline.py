"""OOTDiffusion inference pipeline wrapper."""

import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).absolute().parents[1]
OOTD_DIR = PROJECT_ROOT / "OOTDiffusion"

sys.path.insert(0, str(OOTD_DIR))
sys.path.insert(0, str(OOTD_DIR / "run"))


class TryOnPipeline:
    def __init__(self, gpu_id: int = 0):
        self.gpu_id = gpu_id
        self._hd_model = None
        self._dc_model = None
        self._openpose = None
        self._parsing = None

    def _load_preprocessing(self):
        if self._openpose is None:
            from preprocess.openpose.run_openpose import OpenPose
            from preprocess.humanparsing.run_parsing import Parsing

            self._openpose = OpenPose(self.gpu_id)
            self._parsing = Parsing(self.gpu_id)

    def _load_model(self, model_type: str):
        if model_type == "hd" and self._hd_model is None:
            from ootd.inference_ootd_hd import OOTDiffusionHD
            self._hd_model = OOTDiffusionHD(self.gpu_id)
        elif model_type == "dc" and self._dc_model is None:
            from ootd.inference_ootd_dc import OOTDiffusionDC
            self._dc_model = OOTDiffusionDC(self.gpu_id)

    def _get_model(self, model_type: str):
        if model_type == "hd":
            return self._hd_model
        return self._dc_model

    def run(
        self,
        model_image: Image.Image,
        cloth_image: Image.Image,
        model_type: str = "hd",
        category: int = 0,
        num_samples: int = 1,
        num_steps: int = 20,
        image_scale: float = 2.0,
        seed: int = -1,
    ) -> list[Image.Image]:
        from run.utils_ootd import get_mask_location

        category_dict = ["upperbody", "lowerbody", "dress"]
        category_dict_utils = ["upper_body", "lower_body", "dresses"]

        self._load_preprocessing()
        self._load_model(model_type)

        cloth_img = cloth_image.resize((768, 1024))
        model_img = model_image.resize((768, 1024))

        keypoints = self._openpose(model_img.resize((384, 512)))
        model_parse, _ = self._parsing(model_img.resize((384, 512)))

        mask, mask_gray = get_mask_location(
            model_type, category_dict_utils[category], model_parse, keypoints
        )
        mask = mask.resize((768, 1024), Image.NEAREST)
        mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)

        masked_vton_img = Image.composite(mask_gray, model_img, mask)

        model = self._get_model(model_type)
        images = model(
            model_type=model_type,
            category=category_dict[category],
            image_garm=cloth_img,
            image_vton=masked_vton_img,
            mask=mask,
            image_ori=model_img,
            num_samples=num_samples,
            num_steps=num_steps,
            image_scale=image_scale,
            seed=seed,
        )

        return images
