#!/usr/bin/python3
import os
import json
import pathlib
import re
import shutil
import sys
import time

home = pathlib.Path(__file__).parent.parent
assert sys.argv[1] == "sync", sys.argv
runtime = pathlib.Path(sys.argv[sys.argv.index("--project") + 1])
assert (runtime / "pyproject.toml").exists()
assert pathlib.Path(os.environ["UV_PROJECT_ENVIRONMENT"]) == runtime / ".venv"
for name in ["PYTHONPATH", "UV_INDEX", "VLLM_PLUGINS", "HF_ENDPOINT", "HF_HOME", "HF_HUB_CACHE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"]:
    assert name not in os.environ, name
assert pathlib.Path(sys.argv[sys.argv.index("--config-file") + 1]).exists()
(home / "runtime-path").write_text(str(runtime))
with (home / "syncs").open("a") as out:
    out.write("sync\n")
if (home / "fail-setup").exists():
    sys.exit(7)
if (home / "block-setup").exists():
    (home / "setup.pid").write_text(str(os.getpid()))
    time.sleep(3600)
if not (runtime / "uv.lock").exists():
    (runtime / "uv.lock").write_text("resolved-on-user-machine")
    with (home / "resolves").open("a") as out:
        out.write("resolve\n")
python = runtime / ".venv/bin/python"
python.parent.mkdir(parents=True, exist_ok=True)
python_version = re.search(r'requires-python = "==(\d+\.\d+)\.\*"', (runtime / "pyproject.toml").read_text()).group(1)
site = runtime / f".venv/lib/python{python_version}/site-packages"
site.mkdir(parents=True, exist_ok=True)
project = (runtime / "pyproject.toml").read_text()
versions = []
for name, repo in [("vllm", "vllm"), ("vllm-metal", "vllm-metal")]:
    version = re.search(rf"/{repo}/releases/download/v([^/]+)/", project).group(1)
    versions.append(version)
    dist = site / f"{name}.dist-info"
    dist.mkdir(exist_ok=True)
    installed_version = version + "+cpu" if name == "vllm" else version
    (dist / "METADATA").write_text(f"Name: {name}\nVersion: {installed_version}\n")
    if name == "vllm-metal":
        (dist / "entry_points.txt").write_text("[vllm.platform_plugins]\nmetal = vllm_metal:register\n[vllm.general_plugins]\nmetal_model_metadata = vllm_metal.compat:register_model_compat\n")
(home / "runtime-versions.json").write_text(json.dumps(versions))
shutil.copyfile(home / "python-template", python)
python.chmod(0o755)
