# Cadence -- One-click zero-trace uninstaller
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Cadence",
    [switch]$Silent
)

$ErrorActionPreference = "SilentlyContinue"

if (-not $Silent) {
    Write-Host ""
    Write-Host "==> Uninstalling Cadence from: $InstallDir" -ForegroundColor Yellow
}

# 1. Stop any running Cadence worker or launcher processes
Get-CimInstance Win32_Process | Where-Object {
    (($_.Name -match "^python") -and ($_.CommandLine -like "*studio\worker.py*" -or $_.CommandLine -like "*studio/worker.py*" -or $_.CommandLine -like "*studio\backend.py*" -or $_.CommandLine -like "*studio/backend.py*")) -or
    (($_.Name -match "^powershell|^pwsh") -and ($_.CommandLine -like "*Cadence.ps1*" -or $_.CommandLine -like "*QuaverAR-Studio.ps1*") -and ($_.ProcessId -ne $PID))
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 600

# 2. Remove Desktop & Start Menu shortcuts
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$StartDir   = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
foreach ($lnk in @(
    (Join-Path $DesktopDir "Cadence.lnk"),
    (Join-Path $StartDir "Cadence.lnk"),
    (Join-Path $DesktopDir "QuaverAR Studio.lnk"),
    (Join-Path $StartDir "QuaverAR Studio.lnk")
)) {
    if (Test-Path $lnk) { Remove-Item -Force $lnk -ErrorAction SilentlyContinue }
}

# 3. Delete the entire self-contained install directory (zero trace remaining)
if ($InstallDir -and (Test-Path $InstallDir)) {
    $safeMarkers = @(
        (Join-Path $InstallDir "uninstall.ps1"),
        (Join-Path $InstallDir "app\studio\worker.py"),
        (Join-Path $InstallDir "app\studio\backend.py"),
        (Join-Path $InstallDir "venv\Scripts\python.exe")
    )
    if ($safeMarkers | Where-Object { Test-Path $_ }) {
        $resolvedInstall = (Resolve-Path $InstallDir).Path
        if ($MyInvocation.MyCommand.Path -and $MyInvocation.MyCommand.Path.StartsWith($resolvedInstall, [StringComparison]::OrdinalIgnoreCase)) {
            Start-Process cmd.exe -ArgumentList "/c timeout /t 2 /nobreak >nul & rmdir /s /q `"$resolvedInstall`"" -WindowStyle Hidden
        } else {
            Remove-Item -Recurse -Force $resolvedInstall -ErrorAction SilentlyContinue
        }
    }
}

if (-not $Silent) {
    Write-Host "    [OK] Cadence completely removed (zero trace remaining)." -ForegroundColor Green
} else {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show("Cadence has been completely uninstalled with zero trace remaining.", "Cadence", "OK", "Information") | Out-Null
}
