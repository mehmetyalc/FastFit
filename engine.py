import sys
import os

# --- Path Injection ---
# Get the absolute path of the repository root
repo_root = os.path.dirname(os.path.abspath(__file__))

# Add the repository root to sys.path
if repo_root not in sys.path:
    sys.path.append(repo_root)

# Add necessary subdirectories to sys.path
human_toolkit_path = os.path.join(repo_root, 'Models', 'Human-Toolkit')
sys.path.append(os.path.join(human_toolkit_path, 'SCHP'))
sys.path.append(os.path.join(human_toolkit_path, 'DensePose'))
sys.path.append(os.path.join(repo_root, 'parse_utils'))
sys.path.append(os.path.join(repo_root, 'parse_utils', 'detectron2'))

# --- Original Imports (now that paths are set) ---
import torch
from PIL import Image
import numpy as np
from io import BytesIO
import base64

from module.pipeline_fastfit import FastFitPipeline
from parse_utils.automasker import cloth_agnostic_mask
from parse_utils.dwpose import DWposeDetector
from huggingface_hub import snapshot_download
from torchvision import transforms

from simple_extractor import SCHPParser
from simple_extractor import DensePoseParser

class InferenceEngine:
    def __init__(self):
        self.pipeline = None
        self.dwpose_detector = None
        self.densepose_parser = None
        self.schp_parser = None
        self.util_model_path = "Models/Human-Toolkit"
        self.transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
        )

    def load_model(self):
        if not os.path.exists(self.util_model_path):
            os.makedirs(self.util_model_path, exist_ok=True)
            snapshot_download(
                repo_id="zhengchong/Human-Toolkit",
                local_dir=self.util_model_path,
                local_dir_use_symlinks=False
            )

        self.pipeline = FastFitPipeline(
            base_model_path="zhengchong/FastFit-SR-1024",
            mixed_precision="bf16",
            allow_tf32=True,
        )
        self.dwpose_detector = DWposeDetector(
            pretrained_model_name_or_path=os.path.join(self.util_model_path, "DWPose"),
            device='cuda'
        )
        self.densepose_parser = DensePoseParser(
            pretrained_model_name_or_path=os.path.join(self.util_model_path, "DensePose"),
            device='cuda'
        )
        self.schp_parser = SCHPParser(
            pretrained_model_name_or_path=os.path.join(self.util_model_path, "SCHP"),
            device='cuda'
        )

    def process(self, person_image: Image.Image, garment_image: Image.Image, category: str):
        person_image = person_image.resize((768, 1024))
        garment_image = garment_image.resize((768, 1024))

        pose_image = self.dwpose_detector(person_image)

        densepose_map = self.densepose_parser(person_image)
        lip_map, atr_map = self.schp_parser(person_image)

        mask = cloth_agnostic_mask(
            densepose_mask=np.array(densepose_map),
            schp_lip_mask=np.array(lip_map),
            schp_atr_mask=np.array(atr_map),
            part=category.replace('_body',''),
        )

        image = self.pipeline(
            person=person_image,
            mask=mask,
            ref_images=[garment_image],
            ref_labels=[0],
            ref_attention_masks=[1],
            pose=pose_image,
            num_inference_steps=30,
            guidance_scale=2.5,
            generator=torch.Generator(device=self.pipeline.device),
        )

        buffered = BytesIO()
        image[0].save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

        return {"image_base64": img_str}

engine = InferenceEngine()
