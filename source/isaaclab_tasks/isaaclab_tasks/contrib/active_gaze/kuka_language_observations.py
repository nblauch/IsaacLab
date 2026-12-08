# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen FOVI DINO and CLIP observations for the language-conditioned lift policy."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .clutter.catalog import INSTRUCTIONS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg

FOVI_DINO_CHECKPOINT = "fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k"
FOVI_DINO_REVISION = "086795d40fe1c1ef8ecb973946f057183d537ec8"
CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
LIFT_INSTRUCTIONS = INSTRUCTIONS


class FoviDinoFeatures(ManagerTermBase):
    """Encode the rendered retina once per observation and retain spatial features."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from fovi.models.dinov3 import build_fovi_dinov3
        from fovi.models.loading import load_config
        from huggingface_hub import snapshot_download
        from omegaconf import open_dict

        self.camera = env.scene.sensors["base_camera"]
        folder = Path(snapshot_download(FOVI_DINO_CHECKPOINT, revision=FOVI_DINO_REVISION))
        model_cfg, checkpoint, key = load_config(folder.name, True, folder.parent, device="cpu")
        if (self.camera.cfg.foveated_res, self.camera.cfg.foveated_style) != (
            model_cfg.saccades.resize_size,
            model_cfg.saccades.mode,
        ) or self.camera.cfg.cmf_a_deg not in model_cfg.saccades.cmf_a:
            raise ValueError("The lift camera resolution, sampling style and CMF must match the FOVI DINO checkpoint.")
        with open_dict(model_cfg):
            model_cfg.pretrained_model.path = str(folder / "backbone")
            model_cfg.pretrained_model.load_weights = False
            model_cfg.model.output_mode = "patch_tokens"
        self.backbone = build_fovi_dinov3(model_cfg, device=env.device)
        prefix = "network.backbone."
        state = {name[len(prefix) :]: value for name, value in checkpoint[key].items() if name.startswith(prefix)}
        self.backbone.load_state_dict(state, strict=True)
        self.backbone.requires_grad_(False).eval()
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=env.device)[None, :, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225), device=env.device)[None, :, None, None]

    @torch.no_grad()
    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        rgb = self.camera.data.output["rgb"].torch
        image = (rgb.permute(0, 3, 1, 2).float().div_(255.0) - self.mean) / self.std
        with torch.autocast(device_type=image.device.type, enabled=image.is_cuda, dtype=torch.bfloat16):
            tokens = self.backbone(image)
        tokens = tokens.to(torch.bfloat16)
        return tokens.flatten(1)


def instruction_tokens(instructions: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode contextual CLIP tokens once; cache the small vocabulary in actor buffers."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import CLIPTextModelWithProjection

    tokenizer = Tokenizer.from_file(hf_hub_download(CLIP_CHECKPOINT, "tokenizer.json", revision=CLIP_REVISION))
    eos = "<|endoftext|>"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(eos), pad_token=eos)
    tokens = tokenizer.encode_batch(list(instructions))
    if max(len(item.ids) for item in tokens) > 77:
        raise ValueError("Instruction exceeds CLIP context length.")
    mask = torch.tensor([item.attention_mask for item in tokens], dtype=torch.bool)
    # Loading the frozen encoder must not perturb trainable policy initialization.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        encoder = CLIPTextModelWithProjection.from_pretrained(CLIP_CHECKPOINT, revision=CLIP_REVISION).eval()
        output = encoder(input_ids=torch.tensor([item.ids for item in tokens]), attention_mask=mask)
        features = output.last_hidden_state
    return features.to(torch.bfloat16), ~mask


class LiftInstruction(ManagerTermBase):
    """Read the current target's language index after each episode reset."""

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return env.command_manager.get_term("clutter").command
