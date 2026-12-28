#!/usr/bin/env python
"""Smoke-check the isolated E4 runtime on the rented A100."""

import sys

import dgl
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch


print("python", sys.version.split()[0])
print("numpy", np.__version__, "scipy", scipy.__version__, "pandas", pd.__version__,
      "sklearn", sklearn.__version__)
print("torch", torch.__version__, "torch_cuda", torch.version.cuda,
      "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
    a = torch.ones(1024, device="cuda")
    b = (a * 3).sum().item()
    torch.cuda.synchronize()
    print("cuda_tensor_sum", b)
print("dgl", dgl.__version__, "dgl_file", dgl.__file__)
if torch.cuda.is_available():
    g = dgl.graph((torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]))).to("cuda")
    g.ndata["h"] = torch.tensor([[1.0], [2.0], [3.0]], device="cuda")
    g.update_all(dgl.function.copy_u("h", "m"), dgl.function.mean("m", "h"))
    print("dgl_cuda_message_passing", g.ndata["h"].flatten().tolist())
