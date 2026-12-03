# Cadence -- Fast, self-contained Windows installer
# Usage: irm https://raw.githubusercontent.com/JackB-4/Cadence/main/studio/install.ps1 | iex
$ErrorActionPreference = "Stop"

function Install-Cadence {
    param(
        [string]$InstallDir = "$env:LOCALAPPDATA\Cadence",
        [string]$Hardware = "auto",
        [string]$RepoZipUrl = "https://github.com/JackB-4/Cadence/archive/refs/heads/main.zip",
        [string]$ModelUrl = "https://huggingface.co/JackertheHacker/Cadence/resolve/main/champion.pt",
        [switch]$NoShortcut,
        [switch]$NoLaunch
    )

    $ProgressPreference = "SilentlyContinue"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    function Write-Step($msg) { Write-Host "" ; Write-Host "==> $msg" -ForegroundColor Cyan }
    function Write-Ok($msg)   { Write-Host "    [OK] $msg" -ForegroundColor Green }
    function Write-Warn($msg) { Write-Host "    [!] $msg" -ForegroundColor Yellow }

    $CurlExe = (Get-Command curl.exe -ErrorAction SilentlyContinue).Source
    function Get-FastFile([string]$url, [string]$outFile) {
        if ($CurlExe) {
            & $CurlExe -fsSL --retry 2 --connect-timeout 20 -o $outFile $url
            if ($LASTEXITCODE -eq 0 -and (Test-Path $outFile)) { return }
        }
        Invoke-WebRequest -Uri $url -OutFile $outFile -UseBasicParsing
    }
    function Start-BgDownload([string]$url, [string]$outFile) {
        if (-not $CurlExe) { return $null }
        return Start-Process -FilePath $CurlExe -ArgumentList @("-fsSL", "--retry", "2", "-o", $outFile, $url) -NoNewWindow -PassThru
    }
    function Expand-ZipFast([string]$zipPath, [string]$destDir) {
        if (Test-Path $destDir) { Remove-Item -Recurse -Force $destDir }
        [IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $destDir)
    }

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

    # 2. Prepare Self-Contained Directories
    $AppDir    = Join-Path $InstallDir "app"
    $VenvDir   = Join-Path $InstallDir "venv"
    $BinDir    = Join-Path $InstallDir "bin"
    $ModelsDir = Join-Path $InstallDir "models"
    $CacheDir  = Join-Path $InstallDir "cache"
    New-Item -ItemType Directory -Force -Path $InstallDir, $AppDir, $BinDir, $ModelsDir, "$CacheDir\hf", "$CacheDir\torch", "$CacheDir\uv", "$CacheDir\pip" | Out-Null

    $env:CADENCE_HOME          = $InstallDir
    $env:HF_HOME               = "$CacheDir\hf"
    $env:TORCH_HOME            = "$CacheDir\torch"
    $env:UV_CACHE_DIR          = "$CacheDir\uv"
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $InstallDir "python"
    $env:PIP_CACHE_DIR         = "$CacheDir\pip"

    # 3. Start Background Model + Optional FFmpeg Downloads Immediately (Runs in Parallel with Package Install!)
    $ModelFile = Join-Path $ModelsDir "champion.pt"
    $ModelTmp  = Join-Path $ModelsDir "champion.pt.tmp"
    $ModelJob  = $null
    if (-not (Test-Path $ModelFile) -or (Get-Item $ModelFile).Length -lt 50000000) {
        Remove-Item -Force $ModelTmp -ErrorAction SilentlyContinue
        $ModelJob = Start-BgDownload $ModelUrl $ModelTmp
        if ($ModelJob) { Write-Ok "Started background download of Cadence (70M) from HuggingFace..." }
    }

    $NeedFfmpeg = (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) -and (-not (Test-Path (Join-Path $BinDir "ffmpeg.exe")))
    $FfZip = Join-Path $CacheDir "ffmpeg.zip"
    $FfJob = $null
    if ($NeedFfmpeg) {
        $FfJob = Start-BgDownload "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" $FfZip
    }

    # 4. Fetch Cadence App Files (Zero git required)
    Write-Step "Installing Cadence app files..."
    $LocalRoot = ""
    if ($PSCommandPath) {
        $LocalRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
    }
    if ($LocalRoot -and (Test-Path (Join-Path $LocalRoot "studio\worker.py")) -and (Test-Path (Join-Path $LocalRoot "model\cadence.py"))) {
        $SrcRoot = $LocalRoot
        Write-Ok "Using local checkout."
    } else {
        $SrcZip = Join-Path $CacheDir "cadence-src.zip"
        $SrcTmp = Join-Path $CacheDir "cadence-extract"
        Get-FastFile $RepoZipUrl $SrcZip
        Expand-ZipFast $SrcZip $SrcTmp
        $SrcRoot = (Get-ChildItem -Path $SrcTmp -Directory | Select-Object -First 1).FullName
        Write-Ok "Downloaded Cadence package from GitHub."
    }

    foreach ($sub in @("studio", "model", "tools", "assets")) {
        $src = Join-Path $SrcRoot $sub
        if (-not (Test-Path $src)) { continue }
        $dst = Join-Path $AppDir $sub
        if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
        Copy-Item -Recurse -Force $src $dst
    }
    Copy-Item -Force (Join-Path $SrcRoot "generate.py") (Join-Path $AppDir "generate.py")
    Copy-Item -Force (Join-Path $AppDir "studio\uninstall.ps1") (Join-Path $InstallDir "uninstall.ps1")
    Remove-Item -Recurse -Force (Join-Path $CacheDir "cadence-src.zip"), (Join-Path $CacheDir "cadence-extract") -ErrorAction SilentlyContinue

    # 5. Bootstrap Portable `uv` (Parallel Rust Installer -> 5-10x Faster Setup!)
    Write-Step "Setting up fast Python environment..."
    $UvExe = Join-Path $BinDir "uv.exe"
    if (-not (Test-Path $UvExe)) {
        try {
            $UvZip = Join-Path $CacheDir "uv.zip"
            Get-FastFile "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" $UvZip
            $zip = [IO.Compression.ZipFile]::OpenRead($UvZip)
            try {
                foreach ($entry in $zip.Entries) {
                    if ($entry.Name -eq "uv.exe") {
                        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $UvExe, $true)
                        break
                    }
                }
            } finally { $zip.Dispose() }
            Remove-Item -Force $UvZip -ErrorAction SilentlyContinue
        } catch {
            Write-Warn "Could not fetch portable uv; falling back to standard pip."
        }
    }

    # Find local Python 3.10-3.13 if present (otherwise uv auto-installs portable Python 3.12 inside $InstallDir)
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

    $UseUv = (Test-Path $UvExe)
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path $VenvPy)) {
        if ($UseUv) {
            if ($PyCmd) {
                $parts = $PyCmd.Split(" ")
                $pyPath = if ($parts.Count -eq 2) { & $parts[0] $parts[1] -c "import sys; print(sys.executable)" } else { & $parts[0] -c "import sys; print(sys.executable)" }
                & $UvExe venv $VenvDir --python $pyPath.Trim()
            } else {
                Write-Ok "Fetching isolated Python 3.12 inside $InstallDir..."
                & $UvExe venv $VenvDir --python 3.12
            }
        } else {
            if (-not $PyCmd) { throw "Python 3.10-3.13 is required. Install Python 3.12 via: winget install Python.Python.3.12" }
            $parts = $PyCmd.Split(" ")
            if ($parts.Count -eq 2) { & $parts[0] $parts[1] -m venv $VenvDir } else { & $parts[0] -m venv $VenvDir }
        }
    }

    # 6. Install Hardware-Matched PyTorch + Inference Dependencies (Parallel via uv)
    Write-Step "Installing PyTorch ($Hardware) and inference packages..."
    $ReqTxt = Join-Path $AppDir "studio\requirements.txt"

    if ($UseUv) {
        if ($Hardware -eq "nvidia") {
            & $UvExe pip install --python $VenvPy --index-url https://download.pytorch.org/whl/cu128 torch torchaudio
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "cu128 wheel unavailable for this Python; falling back to cu124..."
                & $UvExe pip install --python $VenvPy --index-url https://download.pytorch.org/whl/cu124 torch torchaudio
                if ($LASTEXITCODE -ne 0) { throw "Failed to install CUDA PyTorch." }
            }
        } elseif ($Hardware -eq "amd") {
            & $UvExe pip install --python $VenvPy torch torchaudio
            & $UvExe pip install --python $VenvPy torch-directml
            if ($LASTEXITCODE -eq 0) {
                Write-Ok "Installed DirectML AMD GPU acceleration."
            } else {
                Write-Warn "torch-directml unavailable on this Python; using Optimized CPU fallback."
            }
        } else {
            & $UvExe pip install --python $VenvPy --index-url https://download.pytorch.org/whl/cpu torch torchaudio
        }
        & $UvExe pip install --python $VenvPy -r $ReqTxt
        if ($LASTEXITCODE -ne 0) { throw "Failed to install Cadence dependencies." }
    } else {
        $VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
        if ($Hardware -eq "nvidia") {
            try { & $VenvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
            catch { & $VenvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124 }
        } elseif ($Hardware -eq "amd") {
            & $VenvPip install torch torchaudio
            try { & $VenvPip install torch-directml } catch { Write-Warn "Using Optimized CPU fallback." }
        } else {
            & $VenvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
        }
        & $VenvPip install -r $ReqTxt
    }
    Write-Ok "Dependencies installed cleanly inside $VenvDir"

    # 7. Finalize Portable FFmpeg (Stream-Extract Only ffmpeg.exe -- No Full Unzip!)
    if ($NeedFfmpeg) {
        Write-Step "Finalizing portable ffmpeg..."
        try {
            if ($FfJob) { $FfJob.WaitForExit() }
            if (-not (Test-Path $FfZip)) { Get-FastFile "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" $FfZip }
            $zip = [IO.Compression.ZipFile]::OpenRead($FfZip)
            try {
                foreach ($entry in $zip.Entries) {
                    if ($entry.Name -eq "ffmpeg.exe") {
                        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $BinDir "ffmpeg.exe"), $true)
                        Write-Ok "Bundled portable ffmpeg inside $BinDir"
                        break
                    }
                }
            } finally { $zip.Dispose() }
            Remove-Item -Force $FfZip -ErrorAction SilentlyContinue
        } catch {
            Write-Warn "Could not bundle ffmpeg; MP3/WAV/OGG still work natively."
        }
    }

    # 8. Finalize Cadence Model Download (Usually Already Finished in Background!)
    Write-Step "Verifying Cadence (70M) weights..."
    if ($ModelJob) {
        if (-not $ModelJob.HasExited) {
            Write-Host "    Waiting for background HuggingFace download to finish..." -ForegroundColor Gray
            $ModelJob.WaitForExit()
        }
        if ((Test-Path $ModelTmp) -and (Get-Item $ModelTmp).Length -gt 50000000) {
            Move-Item -Force $ModelTmp $ModelFile
        } else {
            Remove-Item -Force $ModelTmp -ErrorAction SilentlyContinue
        }
    }
    if (-not (Test-Path $ModelFile) -or (Get-Item $ModelFile).Length -lt 50000000) {
        & $VenvPy (Join-Path $AppDir "studio\worker.py") --prefetch-only
    }
    Write-Ok "Model cached inside $ModelFile"

    # 9. Create Zero-Flash VBS Launcher + Desktop & Start Menu Shortcuts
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

        $CadenceIco = Join-Path $AppDir "assets\cadence.ico"
        $IconLoc = if (Test-Path $CadenceIco) { "$CadenceIco,0" } else { "$env:SystemRoot\System32\imageres.dll,102" }

        foreach ($lnkPath in @($DesktopLnk, $StartLnk)) {
            $sc = $Wsh.CreateShortcut($lnkPath)
            $sc.TargetPath = "$env:SystemRoot\System32\wscript.exe"
            $sc.Arguments = $ArgsStr
            $sc.WorkingDirectory = $InstallDir
            $sc.Description = "Cadence - 4K Rhythm Map & Mapset Generator"
            $sc.IconLocation = $IconLoc
            $sc.Save()
        }
        Write-Ok "Created Desktop and Start Menu shortcuts."
    }

    Remove-Item -Recurse -Force "$CacheDir\uv", "$CacheDir\pip" -ErrorAction SilentlyContinue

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
