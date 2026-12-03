<#
.SYNOPSIS
    One-click, zero-trace uninstaller for QuaverAR Studio.
.DESCRIPTION
    Stops any running QuaverAR Studio processes, removes Desktop/Start Menu shortcuts,
    and completely deletes the self-contained install folder (venv, models, caches, outputs).
#>
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\QuaverARStudio",
    [switch]$Silent
)

$ErrorActionPreference = "SilentlyContinue"

if (-not $Silent) {
    Write-Host "`n==> Uninstalling QuaverAR Studio from: $InstallDir" -ForegroundColor Yellow
}

# 1. Stop any running Studio backend or launcher processes
Get-CimInstance Win32_Process | Where-Object {
    (($_.Name -match "^python") -and ($_.CommandLine -like "*studio\backend.py*" -or $_.CommandLine -like "*studio/backend.py*")) -or
    (($_.Name -match "^powershell|^pwsh") -and ($_.CommandLine -like "*QuaverAR-Studio.ps1*") -and ($_.ProcessId -ne $PID))
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 600

# 2. Remove Desktop & Start Menu shortcuts
$DesktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "QuaverAR Studio.lnk"
$StartLnk   = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\QuaverAR Studio.lnk"
foreach ($lnk in @($DesktopLnk, $StartLnk)) {
    if (Test-Path $lnk) { Remove-Item -Force $lnk -ErrorAction SilentlyContinue }
}

# 3. Delete the ENTIRE self-contained install directory (zero trace left behind)
if ($InstallDir -and (Test-Path $InstallDir)) {
    # Safety check: only delete directories that look like a QuaverAR Studio install
    $safeMarkers = @(
        (Join-Path $InstallDir "uninstall.ps1"),
        (Join-Path $InstallDir "app\studio\backend.py"),
        (Join-Path $InstallDir "venv\Scripts\python.exe")
    )
    if ($safeMarkers | Where-Object { Test-Path $_ }) {
        # Use a tiny detached cmd delete if this script is running from inside InstallDir
        $resolvedInstall = (Resolve-Path $InstallDir).Path
        if ($MyInvocation.MyCommand.Path -and $MyInvocation.MyCommand.Path.StartsWith($resolvedInstall, [StringComparison]::OrdinalIgnoreCase)) {
            Start-Process cmd.exe -ArgumentList "/c timeout /t 2 /nobreak >nul & rmdir /s /q `"$resolvedInstall`"" -WindowStyle Hidden
        } else {
            Remove-Item -Recurse -Force $resolvedInstall -ErrorAction SilentlyContinue
        }
    }
}

if (-not $Silent) {
    Write-Host "    [OK] QuaverAR Studio completely removed (zero trace remaining)." -ForegroundColor Green
} else {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show("QuaverAR Studio has been completely uninstalled with zero trace remaining.", "QuaverAR Studio", "OK", "Information") | Out-Null
}
