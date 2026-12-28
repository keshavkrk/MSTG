# RDEV · Owner-authorized V5.1 C experiment

The experimental profile keeps qco_v1, 256×256 RGB, seed 42, 378/47/47 and all six views. It explicitly accepts residual crop risk. Strict certification remains blocked. The strict profile rejects this release. Do not rename other archives or reuse earlier checkpoints.

The owner accepted 685 pending views subject to seven frontal confirmations. The experiment records 678 as owner-risk-accepted, seven confirmed frontal targets and six confirmed exclusion reversals as owner-confirmed-experimental, plus the original 137 human approvals and 2,004 automatic validations. Historical decisions remain in the private archive. The review and risk records are confidential. Do not use TFD_V5_1_C_REVIEW_ONLY.zip.

## Transfer

Only use the existing private RDEV checkout and an authorized private transport. The inherited Git history contains previously tracked private files. The new commits carry only source, configuration, tests, scripts and documentation.

On the workstation, use the approved mounted RDEV project directory. Alternatively transfer the same ZIP privately into the RDEV project's incoming directory.

~~~powershell
$dest = Read-Host 'Mounted private RDEV project root'
$incoming = Join-Path $dest 'incoming'
$zipName = 'TFD_processed_v5_1_experimental.zip'
[IO.Directory]::CreateDirectory($incoming) | Out-Null
[IO.File]::Copy((Resolve-Path "outputs/$zipName").Path,(Join-Path $incoming $zipName),$false)
~~~

## RDEV PowerShell

Run from the project root with the existing origin remote. Stop if the checkout has conflicting changes. Keep this PowerShell session open. Install or verify the repository's Python 3.11 CUDA environment and provision the licensed feature weights using [the environment section](PRODUCTION_PREPROCESSING.md#5-on-rdev-from-the-transferred-project-root). Use the experimental checks below for this dataset.

~~~powershell
$ErrorActionPreference = 'Stop'
git switch qco-finalization
if ($LASTEXITCODE) { throw 'Check branch and local changes' }
git pull --ff-only origin qco-finalization
if ($LASTEXITCODE) { throw 'Branch update failed' }
$zip = '.\incoming\TFD_processed_v5_1_experimental.zip'
$data = '.\outputs\TFD_processed_v5_1_experimental'
$expectedZip = '231e837b121431a7e414665d1c8e5e3d1516a76483a20bb676341e1592e6cef4'
$sha = 'e17a0db9a5964ea539aec915e454d3183de2038d158eadf971f0a5e915234a02'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expectedZip) { throw 'Wrong archive' }
if (Test-Path -LiteralPath $data) { throw 'Destination exists. Verify it separately.' }
Expand-Archive -LiteralPath $zip -DestinationPath '.\outputs'
if ((Get-FileHash "$data/manifest.csv" -Algorithm SHA256).Hash -ne $sha) { throw 'Wrong manifest' }
$py = '.\.venv\Scripts\python.exe'
$config = 'configs/experimental472.yaml'
$run = 'outputs/experimental/available472/v5_1_qco_v1'
$argsData = @('--config',$config,'--data',$data,'--approved-manifest',$sha)
$train = $argsData + @('--profile','available472','--texture','qco_v1','--fgdb','equation5','--require-a4000','--out',$run)
function Invoke-ExperimentalCheck {
    & $py @args
    if ($LASTEXITCODE) { throw "RDEV check failed with exit $LASTEXITCODE" }
}
Invoke-ExperimentalCheck -m pip check
Invoke-ExperimentalCheck -m mstg.production @argsData --name single
Invoke-ExperimentalCheck -m mstg verify-data @train
$checks = 'outputs/experimental/checks_' + [guid]::NewGuid().ToString('N')
Invoke-ExperimentalCheck -m mstg env --config $config --require-a4000 --out $checks
Invoke-ExperimentalCheck -m mstg check --config $config --require-a4000 --out $checks
~~~

Expect the experimental banner and 1,890 training, 235 validation and 235 test sequences. The independent manifest digest binds the owner evidence, source assignment, preprocessing revision and crop hashes. The experimental checkpoint config carries this provenance. The strict production gate remains separate.

## Start the full workflow only when ready on RDEV

The next block starts optimizer updates. Use it only for the fresh experimental workflow after the preceding checks pass.

~~~powershell
if (Test-Path -LiteralPath $run) { throw 'Existing run. Inspect before resuming.' }
Invoke-ExperimentalCheck -m mstg run @train --authorize-training
~~~

For intentional continuation of the same compatible experimental run, use this instead of the fresh start.

~~~powershell
Invoke-ExperimentalCheck -m mstg run @train --authorize-training --resume
~~~
