<#
.SYNOPSIS
    QuaverAR Studio — Clean Dark PowerShell WPF Launcher & Self-Contained Manager.
.DESCRIPTION
    Zero-console native Windows WPF GUI for QuaverAR Studio:
      - Shows detected GPU/CPU accelerator, HuggingFace model cache status, and Quaver/osu! detection
      - One-click Start & Open Studio (browser UI at http://127.0.0.1:7865)
      - One-click Open Output Folder & Stop Engine
      - One-click Complete Uninstall (removes 100% of files, venv, models, and shortcuts with zero trace)
#>
param(
    [string]$InstallDir = "",
    [int]$Port = 7865,
    [switch]$AutoOpen
)

$ErrorActionPreference = "SilentlyContinue"
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase, System.Windows.Forms

# Resolve InstallDir & AppRoot (works both from self-contained install OR directly from repo!)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $InstallDir) {
    if (Test-Path (Join-Path (Split-Path -Parent $ScriptDir) "venv\Scripts\python.exe")) {
        $InstallDir = Split-Path -Parent $ScriptDir
    } elseif (Test-Path (Join-Path $ScriptDir "venv\Scripts\python.exe")) {
        $InstallDir = $ScriptDir
    } else {
        $InstallDir = Split-Path -Parent $ScriptDir
    }
}

$AppDir = if (Test-Path (Join-Path $InstallDir "app\studio\backend.py")) {
    Join-Path $InstallDir "app"
} else {
    Split-Path -Parent $ScriptDir
}
$BackendPy = Join-Path $AppDir "studio\backend.py"
$VenvPy = Join-Path $InstallDir "venv\Scripts\pythonw.exe"
if (-not (Test-Path $VenvPy)) { $VenvPy = Join-Path $InstallDir "venv\Scripts\python.exe" }
if (-not (Test-Path $VenvPy)) { $VenvPy = (Get-Command python -ErrorAction SilentlyContinue).Source }
$StudioHome = if (Test-Path (Join-Path $InstallDir "venv")) { $InstallDir } else { Join-Path $AppDir "outputs\studio_data" }
$OutputsDir = Join-Path $StudioHome "generated"
$UninstallPs1 = Join-Path $AppDir "studio\uninstall.ps1"
if (-not (Test-Path $UninstallPs1)) { $UninstallPs1 = Join-Path $InstallDir "uninstall.ps1" }

function Get-GpuSummary {
    $gpus = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch "Microsoft Basic|Virtual|Remote" }
    $nv = $gpus | Where-Object { $_.Name -match "NVIDIA|GeForce|RTX|GTX|Quadro" } | Select-Object -First 1
    if ($nv) { return "NVIDIA GPU · $($nv.Name)" }
    $amd = $gpus | Where-Object { $_.Name -match "AMD|Radeon" } | Select-Object -First 1
    if ($amd) { return "AMD GPU · $($amd.Name)" }
    return "CPU Mode (Optimized Multi-Thread)"
}

function Get-BackendProcess {
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match "^python") -and ($_.CommandLine -like "*studio\backend.py*" -or $_.CommandLine -like "*studio/backend.py*")
    }
}

function Test-BackendAlive {
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        return $r
    } catch {
        return $null
    }
}

function Start-StudioBackend {
    if (Test-BackendAlive) { return $true }
    if (-not (Test-Path $BackendPy)) { return $false }

    $env:QUAVER_STUDIO_HOME = $StudioHome
    $env:HF_HOME = Join-Path $StudioHome "cache\hf"
    $env:TORCH_HOME = Join-Path $StudioHome "cache\torch"
    $binDir = Join-Path $StudioHome "bin"
    if (Test-Path $binDir) { $env:PATH = "$binDir;$env:PATH" }

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $VenvPy
    $psi.Arguments = "`"$BackendPy`" --port $Port"
    $psi.WorkingDirectory = $AppDir
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    [System.Diagnostics.Process]::Start($psi) | Out-Null

    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 350
        if (Test-BackendAlive) { return $true }
    }
    return $false
}

function Stop-StudioBackend {
    Get-BackendProcess | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

[xml]$xaml = @"
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="QuaverAR Studio" Height="455" Width="540"
        WindowStartupLocation="CenterScreen" ResizeMode="NoResize"
        Background="#070B12" Foreground="#EEF4FF" FontFamily="Segoe UI">
  <Window.Resources>
    <Style TargetType="Button" x:Key="CardBtn">
      <Setter Property="Background" Value="#141E30"/>
      <Setter Property="Foreground" Value="#EEF4FF"/>
      <Setter Property="BorderBrush" Value="#2A3B58"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="Padding" Value="14,10"/>
      <Setter Property="FontSize" Value="13"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                    BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="10" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="BorderBrush" Value="#4F9CFF"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter TargetName="bd" Property="Opacity" Value="0.5"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
  </Window.Resources>

  <Grid Margin="22">
    <Grid.RowDefinitions>
      <RowDefinition Height="Auto"/>
      <RowDefinition Height="Auto"/>
      <RowDefinition Height="Auto"/>
      <RowDefinition Height="*"/>
      <RowDefinition Height="Auto"/>
    </Grid.RowDefinitions>

    <!-- Header -->
    <StackPanel Grid.Row="0" Orientation="Horizontal" Margin="0,0,0,18">
      <Border Width="44" Height="44" CornerRadius="12" Margin="0,0,14,0">
        <Border.Background>
          <LinearGradientBrush StartPoint="0,0" EndPoint="1,1">
            <GradientStop Color="#4F9CFF" Offset="0"/>
            <GradientStop Color="#22D3EE" Offset="1"/>
          </LinearGradientBrush>
        </Border.Background>
        <TextBlock Text="Q8" FontSize="18" FontWeight="Black" Foreground="#06101D" HorizontalAlignment="Center" VerticalAlignment="Center"/>
      </Border>
      <StackPanel VerticalAlignment="Center">
        <TextBlock Text="QuaverAR Studio" FontSize="20" FontWeight="Bold" Foreground="#EEF4FF"/>
        <TextBlock Text="4K Map &amp; Full Mapset Generator · Quaver &amp; osu!mania" FontSize="12" Foreground="#8EA1C0"/>
      </StackPanel>
    </StackPanel>

    <!-- Status Card -->
    <Border Grid.Row="1" Background="#0E1522" BorderBrush="#23324D" BorderThickness="1" CornerRadius="12" Padding="15" Margin="0,0,0,16">
      <StackPanel>
        <Grid Margin="0,0,0,8">
          <TextBlock Text="HARDWARE" FontSize="10.5" FontWeight="Bold" Foreground="#647A9D"/>
          <TextBlock x:Name="TxtHw" Text="Detecting..." FontSize="12.5" FontWeight="SemiBold" Foreground="#22D3EE" HorizontalAlignment="Right"/>
        </Grid>
        <Grid Margin="0,0,0,8">
          <TextBlock Text="AI ENGINE" FontSize="10.5" FontWeight="Bold" Foreground="#647A9D"/>
          <TextBlock x:Name="TxtEngine" Text="Stopped" FontSize="12.5" FontWeight="SemiBold" Foreground="#94A3B8" HorizontalAlignment="Right"/>
        </Grid>
        <Grid Margin="0,0,0,8">
          <TextBlock Text="MODEL (HF)" FontSize="10.5" FontWeight="Bold" Foreground="#647A9D"/>
          <TextBlock x:Name="TxtModel" Text="JackertheHacker/QuaverAR-v8-70M" FontSize="12" Foreground="#CBD5E1" HorizontalAlignment="Right"/>
        </Grid>
        <Grid>
          <TextBlock Text="INSTALL DIR" FontSize="10.5" FontWeight="Bold" Foreground="#647A9D"/>
          <TextBlock x:Name="TxtDir" Text="" FontSize="11" Foreground="#8EA1C0" HorizontalAlignment="Right" TextTrimming="CharacterEllipsis" MaxWidth="350"/>
        </Grid>
      </StackPanel>
    </Border>

    <!-- Primary Launch Button -->
    <Button x:Name="BtnLaunch" Grid.Row="2" Content="⚡  Launch Map Studio" Height="48" FontSize="15" FontWeight="Bold"
            Foreground="White" BorderBrush="#60A5FA" Margin="0,0,0,12" Style="{StaticResource CardBtn}">
      <Button.Background>
        <LinearGradientBrush StartPoint="0,0" EndPoint="1,1">
          <GradientStop Color="#4F9CFF" Offset="0"/>
          <GradientStop Color="#2563EB" Offset="1"/>
        </LinearGradientBrush>
      </Button.Background>
    </Button>

    <!-- Utility Buttons -->
    <Grid Grid.Row="3" VerticalAlignment="Top">
      <Grid.ColumnDefinitions>
        <ColumnDefinition Width="*"/>
        <ColumnDefinition Width="10"/>
        <ColumnDefinition Width="*"/>
      </Grid.ColumnDefinitions>
      <Button x:Name="BtnOutputs" Grid.Column="0" Content="📁  Generated Maps" Style="{StaticResource CardBtn}"/>
      <Button x:Name="BtnStop" Grid.Column="2" Content="⏹  Stop Engine" Style="{StaticResource CardBtn}"/>
    </Grid>

    <!-- Footer: Zero-Trace Uninstall -->
    <DockPanel Grid.Row="4" Margin="0,12,0,0">
      <TextBlock x:Name="TxtStatus" Text="Ready. Click Launch Map Studio to open." FontSize="11.5" Foreground="#8EA1C0" VerticalAlignment="Center"/>
      <Button x:Name="BtnUninstall" DockPanel.Dock="Right" Content="🗑 Uninstall Completely" Padding="11,7" FontSize="11.5"
              Background="#29121A" Foreground="#FCA5A5" BorderBrush="#7F1D1D" Style="{StaticResource CardBtn}"/>
    </DockPanel>
  </Grid>
</Window>
"@

$reader = New-Object System.Xml.XmlNodeReader $xaml
$window = [Windows.Markup.XamlReader]::Load($reader)

$TxtHw        = $window.FindName("TxtHw")
$TxtEngine    = $window.FindName("TxtEngine")
$TxtModel     = $window.FindName("TxtModel")
$TxtDir       = $window.FindName("TxtDir")
$TxtStatus    = $window.FindName("TxtStatus")
$BtnLaunch    = $window.FindName("BtnLaunch")
$BtnOutputs   = $window.FindName("BtnOutputs")
$BtnStop      = $window.FindName("BtnStop")
$BtnUninstall = $window.FindName("BtnUninstall")

$TxtHw.Text = Get-GpuSummary
$TxtDir.Text = $StudioHome

function Refresh-UiStatus {
    $h = Test-BackendAlive
    if ($h) {
        $TxtEngine.Text = "Running on 127.0.0.1:$Port"
        $TxtEngine.Foreground = [Windows.Media.Brushes]::MediumSpringGreen
        if ($h.hardware -and $h.hardware.label) { $TxtHw.Text = $h.hardware.label }
        if ($h.model) {
            if ($h.model.status -eq "ready") {
                $TxtModel.Text = "QuaverAR v8 (70M) · Ready"
                $TxtModel.Foreground = [Windows.Media.Brushes]::MediumSpringGreen
            } elseif ($h.model.status -eq "downloading") {
                $TxtModel.Text = "Downloading from HuggingFace ($([math]::Round($h.model.pct))%)"
                $TxtModel.Foreground = [Windows.Media.Brushes]::Cyan
            }
        }
        $BtnLaunch.Content = "🌐  Open Map Studio"
    } else {
        $TxtEngine.Text = "Stopped"
        $TxtEngine.Foreground = [Windows.Media.Brushes]::SlateGray
        $BtnLaunch.Content = "⚡  Launch Map Studio"
    }
}

$BtnLaunch.Add_Click({
    $BtnLaunch.IsEnabled = $false
    $TxtStatus.Text = "Starting QuaverAR Studio engine..."
    $window.Dispatcher.Invoke([Action]{}, [Windows.Threading.DispatcherPriority]::Background)
    $ok = Start-StudioBackend
    $BtnLaunch.IsEnabled = $true
    if ($ok) {
        Refresh-UiStatus
        $TxtStatus.Text = "Studio live at http://127.0.0.1:$Port"
        Start-Process "http://127.0.0.1:$Port"
    } else {
        $TxtStatus.Text = "Failed to start backend. Verify installation."
        [System.Windows.MessageBox]::Show("Could not start QuaverAR Studio backend.`nPython: $VenvPy`nScript: $BackendPy", "QuaverAR Studio", "OK", "Error") | Out-Null
    }
})

$BtnOutputs.Add_Click({
    New-Item -ItemType Directory -Force -Path $OutputsDir | Out-Null
    Start-Process "explorer.exe" $OutputsDir
})

$BtnStop.Add_Click({
    Stop-StudioBackend
    Start-Sleep -Milliseconds 300
    Refresh-UiStatus
    $TxtStatus.Text = "Background AI engine stopped."
})

$BtnUninstall.Add_Click({
    $ans = [System.Windows.MessageBox]::Show(
        "Completely uninstall QuaverAR Studio?`n`nThis stops the engine and permanently deletes:`n  $InstallDir`nplus Desktop/Start Menu shortcuts (leaving zero trace).",
        "Uninstall QuaverAR Studio", "YesNo", "Warning"
    )
    if ($ans -eq "Yes") {
        Stop-StudioBackend
        if (Test-Path $UninstallPs1) {
            Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$UninstallPs1`" -InstallDir `"$InstallDir`" -Silent" -WindowStyle Hidden
            $window.Close()
        } else {
            [System.Windows.MessageBox]::Show("Uninstaller script not found at $UninstallPs1", "QuaverAR Studio", "OK", "Error") | Out-Null
        }
    }
})

# Periodic lightweight status refresh
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromSeconds(2)
$timer.Add_Tick({ Refresh-UiStatus })
$timer.Start()

Refresh-UiStatus
if ($AutoOpen) {
    $window.Add_ContentRendered({
        $BtnLaunch.RaiseEvent((New-Object System.Windows.RoutedEventArgs([System.Windows.Controls.Primitives.ButtonBase]::ClickEvent)))
    })
}

$window.ShowDialog() | Out-Null
