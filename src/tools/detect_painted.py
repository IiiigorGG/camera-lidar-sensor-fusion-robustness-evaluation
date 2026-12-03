import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect_cpu import build_model, parse_args, run

args = parse_args("detections_painted")
model, vox_args, num_feat = build_model(args.cfg, None)
state = torch.load(args.ckpt, map_location="cpu")
model.load_state_dict(state.get("model_state", state))
run(model, vox_args, num_feat, args)
