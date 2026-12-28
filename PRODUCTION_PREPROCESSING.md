# TFD V5.1 Configuration C · Owner review and RDEV handover

**Current decision — NO-GO for release and training.** The fixed profile is 472 subjects, 378/47/47, six angles, seed 42, 256 × 256 RGB PNG, qco_v1 and Eq. 5 FGDB. Use the existing private production work directory. The previous full and pilot logs are frozen. Do not rerun preparation or the former manual reviewer on this workspace. See [risk policy and calibration](docs/risk_certification.md).

Run these commands from the project root in Windows PowerShell. Stop on any failure. Do not transfer the checkout, its Git history, raw sources, work directories, previews or other outputs. The original repository tracks private files.

## 1. Workstation owner review

~~~powershell
$prep = '.\.venv-preprocess\Scripts\python.exe'
$common = @('--root','dataset/temp_face','--out','reports/preprocessing_production')
& $prep -m preprocessing.certify review @common
if ($LASTEXITCODE) { throw 'Review session failed' }
~~~

The reviewer lists outstanding decisions only. It starts with the exclusions, pending pilot edit, unconfirmed frontal targets and missed detections. Each card shows original pixels with the square in green, another view from the same folder and the proposed result. Click to enlarge. Magenta and cyan mark the neural detectors. Yellow is a comparison detector. Check the person, visible face, glasses, lower edge and padding against the source. Unavailable detail outside the camera frame cannot be restored.

- Select Saved, Suggested or a numbered detector candidate. For an individual correction type X, Y and Side in source pixels, then press Enter or Preview coordinates. Changing coordinates clears confirmation.
- Tick **Target and crop verified** individually. **Save ticked views** commits only those selections after confirmation. Leave uncertain items unticked. Closing without saving discards pending selections. Next moves past unresolved views without changing them.
- A reversal needs a corrected square and **Reverse my exclusion**. A double miss requires an explicit manual square or additional confirmation that the tentative square is correct. **Exclude with reason** blocks release. A remaining exclusion requires an owner profile decision. No automatic subject removal or reassignment occurs.
- The append-only full/owner.jsonl file stores the saved decisions. Keep one session open at a time. A correction invalidates the old validation. To inspect an automatic selection by group number, close the reviewer and use the optional command below. The group index is one-based and distinct from the subject ID.

~~~powershell
& $prep -m preprocessing.certify review @common --group 133
~~~

## 2. Refresh the audit and validate

Run audit after saving changes. Identical snapshots are protected against replacement. Reports live under reports/preprocessing_production/risk in a directory named from the evidence fingerprint. The exceptions CSV is the review queue. The sample CSV and sheets are for spot checks. Image hashes, source paths and detector records are confidential. Treat earlier reports as snapshots.

~~~powershell
& $prep -m preprocessing.certify audit @common
if ($LASTEXITCODE) { throw 'Inspect the audit result before continuing' }
& $prep -m preprocessing.certify validate @common
if ($LASTEXITCODE) { throw 'Resolve outstanding decisions or profile conflicts before export' }
~~~

The validator replays the frozen logs and owner decisions, verifies the profile and sources, renders the reviewed squares and checks for duplicate pixels. It prints a review digest only after all gates pass. The digest identifies those decisions. It does not grant permission.

## 3. Export only after separate owner authorization of the validated digest

~~~powershell
$approval = (Read-Host 'Owner-authorized validated review SHA-256').Trim().ToLowerInvariant()
if ($approval -notmatch '^[0-9a-f]{64}$') { throw 'Invalid authorization digest' }
$data = 'outputs/TFD_processed_v5_1'
if (Test-Path -LiteralPath $data) { throw 'Never replace an existing release' }
& $prep -m preprocessing.certify export @common --destination outputs --approved-review $approval
if ($LASTEXITCODE) { throw 'Release blocked' }
(Get-FileHash "$data/manifest.csv" -Algorithm SHA256).Hash
~~~

Obtain independent owner approval of this manifest digest and keep it outside the transferred files. The review evidence inside the release contains confidential relative paths, decisions and detector records.

## 4. Verify before an authorized private transfer

~~~powershell
$sha = (Read-Host 'Independent approved manifest SHA-256').Trim()
if ($sha -notmatch '^[0-9a-fA-F]{64}$') { throw 'Invalid SHA-256' }
& $prep -m mstg.production --data $data --approved-manifest $sha --name single
if ($LASTEXITCODE) { throw 'Verification failed. Do not transfer.' }
~~~

After transfer authorization, use a fresh destination on an approved private RDEV mount. Keep the review evidence confidential. Provision the licensed model weights separately under weights on RDEV.

~~~powershell
$ErrorActionPreference = 'Stop'
$dest = Read-Host 'Fresh private RDEV project path'
if (Test-Path -LiteralPath $dest) { throw 'Choose a fresh project path' }
New-Item -ItemType Directory -Path $dest | Out-Null
foreach ($dir in 'mstg','preprocessing','configs','scripts','tests') {
    robocopy $dir "$dest/$dir" *.py *.yaml /S /XD __pycache__ models /R:1 /W:1
    if ($LASTEXITCODE -ge 8) { throw "Copy failed for $dir" }
}
Copy-Item -Path pyproject.toml,requirements.txt,requirements-windows.lock,setup.ps1,setup.cmd,operator.ps1,operator.cmd,GPU_HANDOVER.md,TRAINING_GUIDE.md,PRODUCTION_PREPROCESSING.md -Destination $dest
robocopy $data "$dest/outputs/TFD_processed_v5_1" /E /R:1 /W:1
if ($LASTEXITCODE -ge 8) { throw 'Copy failed for certified release' }
~~~

## 5. On RDEV from the transferred project root

Use the verified Python 3.11 CUDA environment. If a fresh environment is needed, install only into a new project environment. The dependencies use the pinned repository torch 2.7.1 and torchvision 0.22.1 CUDA 12.6 pair. Run the next two blocks in one PowerShell session.

~~~powershell
$ErrorActionPreference = 'Stop'
$py = '.\.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $py)) {
    if (Test-Path -LiteralPath '.venv') { throw 'Inspect the existing environment first' }
    py -3.11 -m venv .venv
    if ($LASTEXITCODE) { throw 'Python 3.11 virtual environment required' }
    & $py -m pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE) { throw 'Torch pair installation failed' }
    & $py -m pip install -r requirements.txt -c requirements-windows.lock
    if ($LASTEXITCODE) { throw 'Dependency installation failed' }
}
& $py -m pip check
if ($LASTEXITCODE) { throw 'Dependency validation failed' }
& $py -c "import sys,torch,torchvision; print(sys.version,torch.__version__,torchvision.__version__); assert sys.version_info[:2]==(3,11) and torch.__version__=='2.7.1+cu126' and torchvision.__version__=='0.22.1+cu126'"
if ($LASTEXITCODE) { throw 'Check the Python and CUDA package versions' }
~~~

The feature files required in weights are sphere20a_20171020.pth, vgg19-dcbb9e9d.pth, 2DFAN4-cd938726ad.zip, w600k_r50.onnx and alexnet-owt-7be5be79.pth. Check local rights before copying any model. No detector weights are needed to read certified PNGs.

~~~powershell
$data = 'outputs/TFD_processed_v5_1'
$sha = (Read-Host 'Manifest SHA-256 obtained independently from the owner').Trim()
$config = 'configs/available472.yaml'
$checks = 'outputs/preflight_' + [guid]::NewGuid().ToString('N')
function Invoke-CheckedPython {
    & $py @args
    if ($LASTEXITCODE) { throw "Preflight failed with exit $LASTEXITCODE" }
}
Invoke-CheckedPython -m pytest -q --tb=short preprocessing/tests tests
Invoke-CheckedPython -m mstg.production --config $config --data $data --approved-manifest $sha --name single
Invoke-CheckedPython -m mstg verify-data --config $config --profile available472 --texture qco_v1 --fgdb equation5 --data $data --approved-manifest $sha --require-a4000
Invoke-CheckedPython -m mstg env --config $config --require-a4000 --out $checks
Invoke-CheckedPython -m mstg check --config $config --require-a4000 --out $checks
~~~

Require matching source fingerprints on both machines, qco_v1, V5.1 C, validated 256 × 256 RGB PNGs, 378/47/47 subjects, 1,890/235/235 progressive sequences and all feature and DCN checks passing. The read-only release preflight validates the review log, source and geometry identities, manifest, assigned splits, image hashes and loader shape. The regression suite includes bounded synthetic optimizer updates. The GPU environment and DCN checks use synthetic gradients. Stop here for separate learning-pilot and training authorization. Start any future authorized baseline fresh.

## 6. Single-image inference after compatible training

Supply a known downward angle in 15° steps from 0° to 75°. The example assumes a known 75° input. The independent path needs no subject reference. It yielded 75 automatic previews among 144, with 71 exact matches to group C. Four differed by 1–2 source pixels of side. Inspect every result. On ambiguity or a boundary error, supply reviewed coordinates with `--box LEFT TOP SIDE` to preprocessing.single. The detector command refuses to overwrite an existing file.

~~~powershell
& $prep -m preprocessing.single --image input.jpg --angle 75 --output prepared.png
if ($LASTEXITCODE) { throw 'Manual framing required' }
$checkpoint = Read-Host 'Trusted production V5.1 QCO checkpoint'
& .\.venv\Scripts\python.exe -m mstg infer --checkpoint $checkpoint --image prepared.png --prepared --angle 75 --out outputs/inference_v51
~~~

Prepared inputs must already be 256 × 256 RGB. The prepared flag is an explicit operator assertion of provenance. The predictor copies the pixels unchanged. Alternatively, supply the raw image and an explicit manual square to mstg infer with --box and omit --prepared. Raw input without a box fails. No Haar fallback runs.
