# Synvoraith AI Poster Creator - Windows environment diagnostics
# Run from PowerShell: .\scripts\diagnose_poster_environment.ps1

$ErrorActionPreference = "Continue"

Write-Host ""
Write-Host "=== Synvoraith AI Poster Creator: system diagnostics ===" -ForegroundColor Cyan
Write-Host ("Collected: {0}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
Write-Host ("OS: {0}" -f (Get-CimInstance Win32_OperatingSystem | Select-Object -ExpandProperty Caption))
Write-Host ("OS architecture: {0}" -f (Get-CimInstance Win32_OperatingSystem | Select-Object -ExpandProperty OSArchitecture))

$os = Get-CimInstance Win32_OperatingSystem
$totalRamGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
$freeRamGB = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
Write-Host ("RAM: {0} GB total; {1} GB currently free" -f $totalRamGB, $freeRamGB)

Write-Host ""
Write-Host "--- Graphics adapters ---" -ForegroundColor Yellow
$gpus = Get-CimInstance Win32_VideoController
foreach ($gpu in $gpus) {
    $vram = if ($gpu.AdapterRAM) { [math]::Round($gpu.AdapterRAM / 1GB, 1) } else { "not reported" }
    Write-Host ("GPU: {0}; reported dedicated memory: {1} GB" -f $gpu.Name, $vram)
}
if (-not $gpus) { Write-Host "No graphics adapter information was returned." }

Write-Host ""
Write-Host "--- NVIDIA CUDA utility ---" -ForegroundColor Yellow
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    & nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
} else {
    Write-Host "nvidia-smi not found. This may mean there is no NVIDIA CUDA GPU or its driver tools are not installed."
}

Write-Host ""
Write-Host "--- Python installations ---" -ForegroundColor Yellow
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    & py -0p
} else {
    Write-Host "Python launcher 'py' not found."
}
$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($pythonCommand) {
    & python --version
} else {
    Write-Host "python command not found on PATH."
}

Write-Host ""
Write-Host "--- Disk space ---" -ForegroundColor Yellow
Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" |
    Select-Object DeviceID,
        @{Name="FreeGB";Expression={[math]::Round($_.FreeSpace / 1GB, 1)}},
        @{Name="SizeGB";Expression={[math]::Round($_.Size / 1GB, 1)}} |
    Format-Table -AutoSize

Write-Host ""
Write-Host "No settings were changed and no packages were installed."
Write-Host "Share this output to choose the correct free PyTorch CPU/CUDA installation."
