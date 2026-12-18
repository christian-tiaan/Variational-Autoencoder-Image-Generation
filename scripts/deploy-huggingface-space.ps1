param(
    [string]$HfUsername = "",

    [string]$SpaceName = "synvoraith-text-to-image",

    [switch]$Public
)

$ErrorActionPreference = "Stop"
$spaceId = "$HfUsername/$SpaceName"
$spaceUrl = "https://huggingface.co/spaces/$spaceId"
$repoUrl = "https://huggingface.co/spaces/$spaceId"
$sourceBase = "https://raw.githubusercontent.com/christian-tiaan/Variational-Autoencoder-Image-Generation/huggingface-zero-gpu-space"
$workRoot = Join-Path $env:TEMP "synvoraith-hf-space"
$spaceDir = Join-Path (Join-Path $workRoot $HfUsername) $SpaceName

Write-Host "Synvoraith Text-to-Image deployment"
Write-Host "Target: $spaceUrl"
Write-Host "Requested visibility for a new Space: $(if ($Public) { 'public' } else { 'private' })"
Write-Host "Note: reusing an existing Space does not change its visibility; verify Settings → Visibility on Hugging Face."
Write-Host ""

if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
    throw "Hugging Face CLI not found. Run: py -m pip install -U huggingface_hub"
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required. Install Git for Windows and reopen PowerShell."
}

Write-Host "Checking Hugging Face login and identifying the account..."
$identityOutput = hf auth whoami --raw
if ($LASTEXITCODE -ne 0) {
    throw "Not logged in. Run 'hf auth login' and complete the browser/device flow, then rerun this script."
}
try {
    $identity = ($identityOutput -join [Environment]::NewLine) | ConvertFrom-Json
} catch {
    throw "Could not read the authenticated Hugging Face account details. Run 'hf auth whoami --raw' and check the CLI output."
}
$authenticatedUsername = [string]$identity.name
if ([string]::IsNullOrWhiteSpace($authenticatedUsername)) {
    throw "The authenticated Hugging Face account did not return a username."
}
if (-not [string]::IsNullOrWhiteSpace($HfUsername) -and $HfUsername -ne $authenticatedUsername) {
    throw "The supplied Hugging Face username does not match the account currently authenticated by 'hf auth login'."
}
$HfUsername = $authenticatedUsername
if ($HfUsername -notmatch '^[A-Za-z0-9-]+

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $spaceDir) | Out-Null
$visibility = if ($Public) { "--public" } else { "--private" }

Write-Host "Creating or reusing the Gradio ZeroGPU Space..."
hf repos create $spaceId --type space --space-sdk gradio --flavor zero-a10g $visibility --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "Space creation failed. Check account ZeroGPU eligibility and Hugging Face CLI output."
}

Write-Host "Enforcing ZeroGPU hardware, including for an existing Space..."
hf spaces settings $spaceId --hardware zero-a10g
if ($LASTEXITCODE -ne 0) {
    throw "Could not set ZeroGPU hardware. Open the Space Settings → Hardware page and select ZeroGPU, then rerun this script."
}

if (Test-Path (Join-Path $spaceDir ".git")) {
    Write-Host "Updating existing local Space clone..."
    git -C $spaceDir pull --ff-only
    if ($LASTEXITCODE -ne 0) { throw "Could not fast-forward the local Space clone." }
} else {
    if (Test-Path $spaceDir) { Remove-Item -Recurse -Force $spaceDir }
    git clone $repoUrl $spaceDir
    if ($LASTEXITCODE -ne 0) { throw "Could not clone the Hugging Face Space." }
}

Write-Host "Downloading app.py..."
Invoke-WebRequest -Uri "$sourceBase/app.py" -OutFile (Join-Path $spaceDir "app.py")
Write-Host "Downloading Space-specific requirements..."
Invoke-WebRequest -Uri "$sourceBase/space/requirements.txt" -OutFile (Join-Path $spaceDir "requirements.txt")
Write-Host "Downloading Space-specific README..."
Invoke-WebRequest -Uri "$sourceBase/space/README.md" -OutFile (Join-Path $spaceDir "README.md")

git -C $spaceDir add app.py requirements.txt README.md
git -C $spaceDir diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    git -C $spaceDir commit -m "Deploy Synvoraith text-to-image app"
    if ($LASTEXITCODE -ne 0) { throw "Git commit failed." }
    git -C $spaceDir push
    if ($LASTEXITCODE -ne 0) { throw "Push failed. Confirm Hugging Face Git authentication." }
} elseif ($LASTEXITCODE -eq 0) {
    Write-Host "No file changes to commit; the Space already has the latest app files."
} else {
    throw "Could not inspect staged changes."
}

Write-Host ""
Write-Host "Upload complete: $spaceUrl"
Write-Host "Waiting for the Space build to settle (up to 20 minutes)..."
hf spaces wait $spaceId --timeout 20m
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Deployment was uploaded, but the Space did not reach RUNNING."
    Write-Host ""
    Write-Host "===== Hugging Face build logs ====="
    hf spaces logs $spaceId --build
    Write-Host ""
    Write-Host "===== Hugging Face runtime logs (last 100 lines) ====="
    hf spaces logs $spaceId --tail 100
    Write-Host ""
    throw "Deployment failed. Review the logs above or open $spaceUrl, fix the reported issue, and rerun this script."
} else {
    Write-Host "Space reports RUNNING. Open $spaceUrl and test with one 512x512 image."
}
) {
    throw "The authenticated Hugging Face username contains unsupported characters for this deployment script."
}
Write-Host "Authenticated account: $HfUsername"

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $spaceDir) | Out-Null
$visibility = if ($Public) { "--public" } else { "--private" }

Write-Host "Creating or reusing the Gradio ZeroGPU Space..."
hf repos create $spaceId --type space --space-sdk gradio --flavor zero-a10g $visibility --exist-ok
if ($LASTEXITCODE -ne 0) {
    throw "Space creation failed. Check account ZeroGPU eligibility and Hugging Face CLI output."
}

Write-Host "Enforcing ZeroGPU hardware, including for an existing Space..."
hf spaces settings $spaceId --hardware zero-a10g
if ($LASTEXITCODE -ne 0) {
    throw "Could not set ZeroGPU hardware. Open the Space Settings → Hardware page and select ZeroGPU, then rerun this script."
}

if (Test-Path (Join-Path $spaceDir ".git")) {
    Write-Host "Updating existing local Space clone..."
    git -C $spaceDir pull --ff-only
    if ($LASTEXITCODE -ne 0) { throw "Could not fast-forward the local Space clone." }
} else {
    if (Test-Path $spaceDir) { Remove-Item -Recurse -Force $spaceDir }
    git clone $repoUrl $spaceDir
    if ($LASTEXITCODE -ne 0) { throw "Could not clone the Hugging Face Space." }
}

Write-Host "Downloading app.py..."
Invoke-WebRequest -Uri "$sourceBase/app.py" -OutFile (Join-Path $spaceDir "app.py")
Write-Host "Downloading Space-specific requirements..."
Invoke-WebRequest -Uri "$sourceBase/space/requirements.txt" -OutFile (Join-Path $spaceDir "requirements.txt")
Write-Host "Downloading Space-specific README..."
Invoke-WebRequest -Uri "$sourceBase/space/README.md" -OutFile (Join-Path $spaceDir "README.md")

git -C $spaceDir add app.py requirements.txt README.md
git -C $spaceDir diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    git -C $spaceDir commit -m "Deploy Synvoraith text-to-image app"
    if ($LASTEXITCODE -ne 0) { throw "Git commit failed." }
    git -C $spaceDir push
    if ($LASTEXITCODE -ne 0) { throw "Push failed. Confirm Hugging Face Git authentication." }
} elseif ($LASTEXITCODE -eq 0) {
    Write-Host "No file changes to commit; the Space already has the latest app files."
} else {
    throw "Could not inspect staged changes."
}

Write-Host ""
Write-Host "Upload complete: $spaceUrl"
Write-Host "Waiting for the Space build to settle (up to 20 minutes)..."
hf spaces wait $spaceId --timeout 20m
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Deployment was uploaded, but the Space did not reach RUNNING."
    Write-Host ""
    Write-Host "===== Hugging Face build logs ====="
    hf spaces logs $spaceId --build
    Write-Host ""
    Write-Host "===== Hugging Face runtime logs (last 100 lines) ====="
    hf spaces logs $spaceId --tail 100
    Write-Host ""
    throw "Deployment failed. Review the logs above or open $spaceUrl, fix the reported issue, and rerun this script."
} else {
    Write-Host "Space reports RUNNING. Open $spaceUrl and test with one 512x512 image."
}
