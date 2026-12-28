# Subject-aware TFD preprocessing

**Production default — [V5.1 Configuration C](config_v5_1.yaml).** Follow the [current operator guide](../PRODUCTION_PREPROCESSING.md) for pilot review, full preparation, export and inference. The original V5 and comparative V5.1 workspaces are preserved read-only.

Use Windows PowerShell in the repository root. The production pilot and full logs are frozen. For the current review use `python -m preprocessing.certify review --root dataset/temp_face`. The procedures below describe historical preparation. All review files, source identifiers, crops and ONNX weights are private. Keep the work directory on approved local storage. The repository checkout is under OneDrive. Check the storage policy and sync settings before further use. The package has no upload code. The review interface uses Tk locally.

## Set up an isolated CPU environment

On this machine the environment and weights already exist. To reproduce on a fresh checkout, use 64-bit Python with Tk. The pilot used Python 3.12.14. Python 3.11 is the GAN runtime. No activation or change to the GAN environment is needed.

~~~powershell
$python = '.\.venv-preprocess\Scripts\python.exe'
if (!(Test-Path $python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv-preprocess
    } else {
        & "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv-preprocess
    }
}
& $python -m pip install -r preprocessing/requirements.txt
# Only needed for Pairs and the loader tests
& $python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $python -m pip check
~~~

Review the [detector terms and benchmark](../reports/preprocessing_v5/DETECTOR_BENCHMARK_REPORT.md) first. These explicit downloads use the UniFace weights release. The application verifies the SHA-256 values in config.yaml before inference. No automatic downloads.

~~~powershell
$models = 'preprocessing/models'
New-Item -ItemType Directory -Force -Path $models | Out-Null
foreach ($name in 'scrfd_10g_kps.onnx','retinaface_mv1_0.25.onnx') {
    if (!(Test-Path "$models/$name")) {
        curl.exe -fL "https://github.com/yakhyo/uniface/releases/download/weights/$name" -o "$models/$name"
        if ($LASTEXITCODE) { throw "Download failed for $name" }
    }
    Get-FileHash "$models/$name" -Algorithm SHA256
}
& $python -m pytest -q --tb=short preprocessing/tests tests/test_data.py tests/test_crops.py tests/test_profiles.py tests/test_loading.py
~~~

## Historical V5 reference only

The following sections describe the old CLI. They are retired. Historical reproduction requires a fresh work folder, explicit --config preprocessing/config.yaml and --version v5. Never use this output for production.

Use the extracted raw directory. Each numeric subject folder must have angles 0, 15, 30, 45, 60 and 75. Accept BMP/JPEG/PNG, numeric or image-prefixed stems, or matching angle subdirectories. Use the V3 manifest for the recorded seed, splits, source hash checks and difficult-case ranking. A CSV with subject_id,split,seed also works but has no historical difficulty information. The CLI never generates a random split. Treat the existing V3 split as fixed.

~~~powershell
$python = '.\.venv-preprocess\Scripts\python.exe'
$raw = 'dataset/temp_face'
$old = 'outputs/available472_v3/data'
$work = 'reports/preprocessing_v5'
$common = @('--root',$raw,'--out',$work,'--previous',$old,'--config','preprocessing/config.yaml')
if (!(Test-Path "$work/audit.json")) {
    & $python -m preprocessing inspect @common --split "$old/manifest.csv"
    if ($LASTEXITCODE) { throw 'Check inventory' }
}
& $python -m preprocessing pilot @common --count 24 --device cpu --resume
& $python -m preprocessing validate @common
& $python -m preprocessing review @common --resume
~~~

For an existing pilot, only the last command is needed after setting variables. Use a fresh ignored work directory for a different inventory, model, device, geometry or panel. Repeating pilot with --resume rebuilds the initial sheets from saved proposals. It preserves the manual event log. Interrupted generation reuses detector outputs keyed by source hash, weights, settings, runtime and detector code. CPU is the tested path. A separate compatible ONNX Runtime GPU environment can request --device cuda. Missing CUDA provider stops execution. Do not change the GAN environment. Stop when a command fails.

Read the [operator guide](../reports/preprocessing_v5/OPERATOR_GUIDE.md) for controls, sheet numbers and decisions. The plan digest printed by pilot validation identifies the proposed framing. It grants no permission. Stop for the owner's framing review.

## Only after owner approval

Use the explicitly approved plan digest. Full review starts with every image pending, including the pilot subjects. A changed plan requires fresh approval. The first two commands can be resumed. The validation digest binds the full set of reviewed coordinates and statuses.

~~~powershell
$pilot = Read-Host 'Owner-approved pilot plan SHA-256'
& $python -m preprocessing prepare @common --device cpu --owner-approved-pilot $pilot --resume
if ($LASTEXITCODE) { throw 'Candidate generation stopped' }
& $python -m preprocessing review @common --full --resume
& $python -m preprocessing validate @common --full
if ($LASTEXITCODE) { throw 'Resolve all review items first' }
~~~

After separate release authorization, enter the validation digest. Export refuses any existing target. All writes go to a staging folder first. A rejected view excludes its whole subject. Resolve each view explicitly. Original split assignments remain fixed. Review quality.csv, splits.csv, summary.json and approval.json. Exclusions can invalidate the training CLI's independent seeded split check. Stop for a reviewed split/config decision if that happens. Never reshuffle to make the check pass.

~~~powershell
$approval = Read-Host 'Authorized full review SHA-256'
& $python -m preprocessing export @common --destination outputs --version v5 --approved-review $approval
if ($LASTEXITCODE) { throw 'Export stopped' }
$dataset = 'outputs/TFD_processed_v5'
& $python -c "from pathlib import Path; from mstg.loading import Pairs; p=Path('outputs/TFD_processed_v5/manifest.csv'); print([(s,len(d),d[d.lengths.index(5)]['targets'].shape) for s in ('train','val','test') for d in [Pairs(p,s,42)]])"
$sha = Read-Host 'Independently approved manifest SHA-256'
& $python -c "import sys; from pathlib import Path; from mstg.config import load; from mstg.profiles import verify_portable; print(verify_portable(Path(sys.argv[1]),load(Path('configs/available472.yaml')),sys.argv[2]))" $dataset $sha
~~~

## Single-image inference

Use a known downward angle, check framing and provide a square manually if requested. No reference view is used. Pass the saved 256px RGB PNG to the existing infer CLI with --prepared and the correct --angle. Use fresh filenames.

~~~python
from pathlib import Path
from PIL import Image
import yaml
from preprocessing.detection import Detectors
from preprocessing.geometry import single_image

cfg = yaml.safe_load(Path("preprocessing/config.yaml").read_text())
with Image.open("input.jpg") as im:
    prepared = single_image(im, 75, cfg, detector=Detectors(cfg))
    # For a reviewed manual square use single_image(im, 75, cfg, manual=[x, y, side]).
with open("prepared.png", "xb") as f:
    prepared.save(f, "PNG")
~~~
