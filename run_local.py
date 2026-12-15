"""Run Daniel's three scripts with local copies of the official data and weights."""
from pathlib import Path
import os
import runpy
import sys

root = Path(__file__).resolve().parent
model = Path(sys.argv[1]).resolve()
if not (model / "model.safetensors").is_file():
    raise FileNotFoundError(model / "model.safetensors")
data = root / "data"
for split in ("train","validation","test"):
    assert (data / f"{split}.parquet").is_file()
sys.path.insert(0,str(root / "daniel-repo"))
import src.config as config
config.DATASET_NAME = str(data)
config.ENCODERS["siglip2"] = str(model)
for module in ("extract_features","train_decoder","evaluate"):
    sys.argv = [module]
    runpy.run_module(f"scripts.{module}",run_name="__main__")
