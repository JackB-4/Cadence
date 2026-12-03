# Cadence -- One-command self-contained Windows installer
# Usage: irm https://raw.githubusercontent.com/JackB-4/Cadence/main/studio/install.ps1 | iex
$ErrorActionPreference = "Stop"

function Install-Cadence {
    param(
        [string]$InstallDir = "$env:LOCALAPPDATA\Cadence",
        [string]$Hardware = "auto",
        [string]$RepoZipUrl = "https://github.com/JackB-4/Cadence/archive/refs/heads/main.zip",
        [switch]$NoShortcut,
        [switch]$NoLaunch
    )

    function Write-Step($msg) { Write-Host "" ; Write-Host "==> $msg" -ForegroundColor Cyan }
    function Write-Ok($msg)   { Write-Host "    [OK] $msg" -ForegroundColor Green }
    function Write-Warn($msg) { Write-Host "    [!] $msg" -ForegroundColor Yellow }

    Write-Host ""
    Write-Host "  =============================================" -ForegroundColor Blue
    Write-Host "         Cadence - Self-Contained Setup        " -ForegroundColor White
    Write-Host "  =============================================" -ForegroundColor Blue
    Write-Host "  Install Dir : $InstallDir" -ForegroundColor Gray

    # 1. Detect Hardware Accelerator
    if ($Hardware -eq "auto") {
        $gpus = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch "Microsoft Basic|Virtual|Remote" }
        if ($gpus | Where-Object { $_.Name -match "NVIDIA|GeForce|RTX|GTX|Quadro" }) {
            $Hardware = "nvidia"
        } elseif ($gpus | Where-Object { $_.Name -match "AMD|Radeon" }) {
            $Hardware = "amd"
        } else {
            $Hardware = "cpu"
        }
    }
    Write-Step "Hardware target: $($Hardware.ToUpper())"

    # 2. Ensure Python 3.10-3.13 is available
    $PyCmd = $null
    foreach ($cand in @("py -3.12", "py -3.11", "py -3.13", "py -3.10", "python")) {
        try {
            $parts = $cand.Split(" ")
            $ver = if ($parts.Count -eq 2) { & $parts[0] $parts[1] --version 2>&1 } else { & $parts[0] --version 2>&1 }
            if ("$ver" -match "Python 3\.(1[0-3])") {
                $PyCmd = $cand
                Write-Ok "Found $ver ($cand)"
                break
            }
        } catch {}
    }
    if (-not $PyCmd) {
        throw "Python 3.10-3.13 is required. Install Python 3.12 via: winget install Python.Python.3.12"
    }

    # 3. Prepare Self-Contained Directory
    Write-Step "Creating self-contained directory..."
    $AppDir   = Join-Path $InstallDir "app"
    $VenvDir  = Join-Path $InstallDir "venv"
    $BinDir   = Join-Path $InstallDir "bin"
    $CacheDir = Join-Path $InstallDir "cache"
    New-Item -ItemType Directory -Force -Path $InstallDir, $AppDir, $BinDir, "$CacheDir\hf", "$CacheDir\torch", "$CacheDir\pip" | Out-Null

    $env:CADENCE_HOME  = $InstallDir
    $env:HF_HOME       = "$CacheDir\hf"
    $env:TORCH_HOME    = "$CacheDir\torch"
    $env:PIP_CACHE_DIR = "$CacheDir\pip"

    # Copy local checkout if invoked from disk, otherwise download release zip (zero git required)
    $LocalRoot = ""
    if ($PSCommandPath) {
        $LocalRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
    }
    if ($LocalRoot -and (Test-Path (Join-Path $LocalRoot "studio\worker.py")) -and (Test-Path (Join-Path $LocalRoot "model\cadence.py"))) {
        Write-Ok "Copying Cadence modules from local checkout..."
        $SrcRoot = $LocalRoot
    } else {
        Write-Ok "Downloading Cadence package from GitHub..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $SrcZip = Join-Path $CacheDir "cadence-src.zip"
        $SrcTmp = Join-Path $CacheDir "cadence-extract"
        if (Test-Path $SrcTmp) { Remove-Item -Recurse -Force $SrcTmp }
        Invoke-WebRequest -Uri $RepoZipUrl -OutFile $SrcZip -UseBasicParsing
        Expand-Archive -Path $SrcZip -DestinationPath $SrcTmp -Force
        $SrcRoot = (Get-ChildItem -Path $SrcTmp -Directory | Select-Object -First 1).FullName
    }

    foreach ($sub in @("studio", "model", "tools")) {
        $src = Join-Path $SrcRoot $sub
        $dst = Join-Path $AppDir $sub
        if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
        Copy-Item -Recurse -Force $src $dst
    }
    Copy-Item -Force (Join-Path $SrcRoot "generate.py") (Join-Path $AppDir "generate.py")
    Copy-Item -Force (Join-Path $AppDir "studio\uninstall.ps1") (Join-Path $InstallDir "uninstall.ps1")
    Remove-Item -Recurse -Force (Join-Path $CacheDir "cadence-src.zip"), (Join-Path $CacheDir "cadence-extract") -ErrorAction SilentlyContinue

    # 4. Create Isolated Virtual Environment
    Write-Step "Creating isolated Python virtual environment..."
    if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
        $parts = $PyCmd.Split(" ")
        if ($parts.Count -eq 2) { & $parts[0] $parts[1] -m venv $VenvDir } else { & $parts[0] -m venv $VenvDir }
    }
    $VenvPy  = Join-Path $VenvDir "Scripts\python.exe"
    $VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
    & $VenvPy -m pip install --upgrade pip wheel setuptools --quiet

    # 5. Install Hardware-Matched PyTorch + Inference Dependencies
    Write-Step "Installing PyTorch ($Hardware) and inference packages..."
    if ($Hardware -eq "nvidia") {
        try {
            & $VenvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
        } catch {
            Write-Warn "cu128 wheel unavailable for this Python version; falling back to cu124..."
            & $VenvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
        }
    } elseif ($Hardware -eq "amd") {
        & $VenvPip install torch torchaudio
        try {
            & $VenvPip install torch-directml
            Write-Ok "Installed DirectML AMD GPU acceleration."
        } catch {
            Write-Warn "torch-directml unavailable on this Python version; using Optimized CPU fallback."
        }
    } else {
        & $VenvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    }

    & $VenvPip install -r (Join-Path $AppDir "studio\requirements.txt")
    Write-Ok "Dependencies installed cleanly inside $VenvDir"

    # 6. Portable ffmpeg (only if missing from PATH and InstallDir\bin)
    if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not (Test-Path (Join-Path $BinDir "ffmpeg.exe"))) {
        Write-Step "Downloading portable ffmpeg into $BinDir..."
        try {
            $ffZip = Join-Path $CacheDir "ffmpeg.zip"
            Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ffZip -UseBasicParsing
            $ffTmp = Join-Path $CacheDir "ff_extract"
            Expand-Archive -Path $ffZip -DestinationPath $ffTmp -Force
            $ffExe = Get-ChildItem -Path $ffTmp -Filter "ffmpeg.exe" -Recurse | Select-Object -First 1
            if ($ffExe) {
                Copy-Item -Force $ffExe.FullName (Join-Path $BinDir "ffmpeg.exe")
                Write-Ok "Bundled portable ffmpeg inside $BinDir"
            }
            Remove-Item -Recurse -Force $ffZip, $ffTmp -ErrorAction SilentlyContinue
        } catch {
            Write-Warn "Could not bundle ffmpeg; MP3/WAV/OGG still work natively via soundfile."
        }
    }

    # 7. Pre-Download Cadence Model from HuggingFace
    Write-Step "Downloading Cadence (70M) from HuggingFace (JackertheHacker/Cadence)..."
    & $VenvPy (Join-Path $AppDir "studio\worker.py") --prefetch-only
    Write-Ok "Model cached inside $InstallDir\models\champion.pt"

    # 8. Create Zero-Flash VBS Launcher + Desktop & Start Menu Shortcuts
    $VbsPath = Join-Path $InstallDir "Cadence.vbs"
    $VbsLines = @(
        'Set sh = CreateObject("WScript.Shell")',
        'extra = ""',
        'If WScript.Arguments.Count >= 3 Then extra = " " & WScript.Arguments(2)',
        'cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -STA -File """ & WScript.Arguments(0) & """ -InstallDir """ & WScript.Arguments(1) & """" & extra',
        'sh.Run cmd, 0, False'
    )
    [IO.File]::WriteAllText($VbsPath, ($VbsLines -join "`r`n") + "`r`n", [Text.Encoding]::ASCII)

    $LauncherPs1 = Join-Path $AppDir "studio\Cadence.ps1"
    if (-not $NoShortcut) {
        Write-Step "Creating Cadence shortcuts (zero-console launch)..."
        $Wsh = New-Object -ComObject WScript.Shell
        $ArgsStr = "//B //Nologo `"$VbsPath`" `"$LauncherPs1`" `"$InstallDir`""

        $DesktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Cadence.lnk"
        $StartDir   = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
        $StartLnk   = Join-Path $StartDir "Cadence.lnk"

        foreach ($lnkPath in @($DesktopLnk, $StartLnk)) {
            $sc = $Wsh.CreateShortcut($lnkPath)
            $sc.TargetPath = "$env:SystemRoot\System32\wscript.exe"
            $sc.Arguments = $ArgsStr
            $sc.WorkingDirectory = $InstallDir
            $sc.Description = "Cadence - 4K Rhythm Map & Mapset Generator"
            $sc.IconLocation = "$env:SystemRoot\System32\imageres.dll,102"
            $sc.Save()
        }
        Write-Ok "Created Desktop and Start Menu shortcuts."
    }

    Remove-Item -Recurse -Force "$CacheDir\pip" -ErrorAction SilentlyContinue

    Write-Host ""
    Write-Host "  =============================================" -ForegroundColor Green
    Write-Host "   Cadence installed cleanly!                  " -ForegroundColor White
    Write-Host "   Uninstall anytime: $InstallDir\uninstall.ps1" -ForegroundColor Gray
    Write-Host "  =============================================" -ForegroundColor Green

    if (-not $NoLaunch) {
        Start-Process "$env:SystemRoot\System32\wscript.exe" -ArgumentList "//B //Nologo `"$VbsPath`" `"$LauncherPs1`" `"$InstallDir`""
    }
}

Install-Cadence
