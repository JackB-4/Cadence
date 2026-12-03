# Cadence -- Native Dark-Mode PowerShell WPF Desktop App (Zero Web Browser, Zero Console)
param(
    [string]$InstallDir = ""
)

$ErrorActionPreference = "SilentlyContinue"
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase, System.Windows.Forms

# Native Win32 helpers: dark title/DWM rounded corners + hide any host console immediately
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class CadenceWin32 {
    [DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow();
    [DllImport("user32.dll")]   public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("dwmapi.dll")]   public static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int val, int size);
    public static void HideConsole() {
        IntPtr h = GetConsoleWindow();
        if (h != IntPtr.Zero) ShowWindow(h, 0);
    }
    public static void ApplyDarkDwm(IntPtr hwnd) {
        if (hwnd == IntPtr.Zero) return;
        int dark = 1;
        DwmSetWindowAttribute(hwnd, 20, ref dark, sizeof(int));
        int round = 2; // DWMWCP_ROUND on Windows 11
        DwmSetWindowAttribute(hwnd, 33, ref round, sizeof(int));
    }
}
"@
[CadenceWin32]::HideConsole()

# Resolve paths (works both from self-contained install and directly from repo)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $InstallDir) {
    if (Test-Path (Join-Path (Split-Path -Parent $ScriptDir) "venv\Scripts\pythonw.exe")) {
        $InstallDir = Split-Path -Parent $ScriptDir
    } elseif (Test-Path (Join-Path $ScriptDir "venv\Scripts\pythonw.exe")) {
        $InstallDir = $ScriptDir
    } else {
        $InstallDir = Split-Path -Parent $ScriptDir
    }
}

$AppDir = if (Test-Path (Join-Path $InstallDir "app\studio\worker.py")) {
    Join-Path $InstallDir "app"
} else {
    Split-Path -Parent $ScriptDir
}
$WorkerPy = Join-Path $AppDir "studio\worker.py"
$VenvPyw  = Join-Path $InstallDir "venv\Scripts\pythonw.exe"
if (-not (Test-Path $VenvPyw)) {
    $pyCmd = (Get-Command pythonw -ErrorAction SilentlyContinue).Source
    if (-not $pyCmd) { $pyCmd = (Get-Command python -ErrorAction SilentlyContinue).Source }
    $VenvPyw = $pyCmd
}
$CadenceHome  = if (Test-Path (Join-Path $InstallDir "venv")) { $InstallDir } else { Join-Path $AppDir "outputs\studio_data" }
$OutputsDir   = Join-Path $CadenceHome "generated"
$UninstallPs1 = Join-Path $AppDir "studio\uninstall.ps1"
if (-not (Test-Path $UninstallPs1)) { $UninstallPs1 = Join-Path $InstallDir "uninstall.ps1" }

[xml]$xaml = @"
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Cadence" Width="540" Height="866" MinWidth="500" MinHeight="840"
        WindowStartupLocation="CenterScreen" WindowStyle="None" ResizeMode="CanMinimize"
        Background="#0F0F14" Foreground="#F4F4F8" FontFamily="Segoe UI"
        AllowDrop="True">
  <Window.Resources>
    <!-- Dark Rounded TextBox -->
    <Style x:Key="DarkInput" TargetType="TextBox">
      <Setter Property="Background" Value="#101015"/>
      <Setter Property="Foreground" Value="#F4F4F8"/>
      <Setter Property="CaretBrush" Value="#F28FB1"/>
      <Setter Property="BorderBrush" Value="#2D2832"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="Height" Value="31"/>
      <Setter Property="Padding" Value="9,0"/>
      <Setter Property="FontSize" Value="12"/>
      <Setter Property="VerticalContentAlignment" Value="Center"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="TextBox">
            <Border x:Name="bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                    BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="7">
              <Grid>
                <ScrollViewer x:Name="PART_ContentHost" Margin="9,0" VerticalAlignment="Center"/>
                <TextBlock x:Name="ph" Text="{TemplateBinding Tag}" Foreground="#5C5866" FontSize="{TemplateBinding FontSize}"
                           Margin="11,0,8,0" VerticalAlignment="Center" IsHitTestVisible="False" Visibility="Collapsed"/>
              </Grid>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="Text" Value="">
                <Setter TargetName="ph" Property="Visibility" Value="Visible"/>
              </Trigger>
              <Trigger Property="IsFocused" Value="True">
                <Setter TargetName="bd" Property="BorderBrush" Value="#C86D8E"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Primary Rose Button -->
    <Style x:Key="RoseBtn" TargetType="Button">
      <Setter Property="Foreground" Value="#140B10"/>
      <Setter Property="FontSize" Value="14"/>
      <Setter Property="FontWeight" Value="Bold"/>
      <Setter Property="Padding" Value="16,11"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" CornerRadius="10" Padding="{TemplateBinding Padding}" BorderThickness="1" BorderBrush="#F5A3BF">
              <Border.Background>
                <LinearGradientBrush StartPoint="0,0" EndPoint="1,1">
                  <GradientStop Color="#F28FB1" Offset="0"/>
                  <GradientStop Color="#E26D96" Offset="1"/>
                </LinearGradientBrush>
              </Border.Background>
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="Opacity" Value="0.93"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter TargetName="bd" Property="Opacity" Value="0.42"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Secondary Dark Action Button -->
    <Style x:Key="GhostBtn" TargetType="Button">
      <Setter Property="Background" Value="#1B1820"/>
      <Setter Property="Foreground" Value="#E8E4EC"/>
      <Setter Property="BorderBrush" Value="#362A34"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="Padding" Value="12,8"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                    BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="9" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="Background" Value="#281D26"/>
                <Setter TargetName="bd" Property="BorderBrush" Value="#A85D7A"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter TargetName="bd" Property="Opacity" Value="0.38"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Compact Chip Button -->
    <Style x:Key="ChipBtn" TargetType="Button">
      <Setter Property="Background" Value="#1B1820"/>
      <Setter Property="Foreground" Value="#B9B0C0"/>
      <Setter Property="BorderBrush" Value="#322833"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="Padding" Value="10,4"/>
      <Setter Property="Margin" Value="0,0,6,0"/>
      <Setter Property="FontSize" Value="11.5"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}"
                    BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="12" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="BorderBrush" Value="#F28FB1"/>
                <Setter Property="Foreground" Value="#FFFFFF"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Segmented Toggle Pill Button -->
    <Style x:Key="SegBtn" TargetType="Button">
      <Setter Property="Padding" Value="11,5"/>
      <Setter Property="FontSize" Value="11.5"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="BorderThickness" Value="0"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border Background="{TemplateBinding Background}" CornerRadius="6" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Title Bar Window Button -->
    <Style x:Key="WinBtn" TargetType="Button">
      <Setter Property="Width" Value="36"/>
      <Setter Property="Height" Value="30"/>
      <Setter Property="Background" Value="Transparent"/>
      <Setter Property="Foreground" Value="#A6A0B0"/>
      <Setter Property="BorderThickness" Value="0"/>
      <Setter Property="FontSize" Value="12"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" CornerRadius="6">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="Background" Value="#26222C"/>
                <Setter Property="Foreground" Value="#FFFFFF"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <!-- Sleek Dark Rose Slider -->
    <Style x:Key="RoseSlider" TargetType="Slider">
      <Setter Property="Height" Value="24"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Slider">
            <Grid VerticalAlignment="Center">
              <Border Height="6" CornerRadius="3" Background="#28212A"/>
              <Track x:Name="PART_Track">
                <Track.DecreaseRepeatButton>
                  <RepeatButton Command="Slider.DecreaseLarge" IsTabStop="False">
                    <RepeatButton.Template>
                      <ControlTemplate TargetType="RepeatButton">
                        <Border Height="6" CornerRadius="3,0,0,3" Background="#F28FB1"/>
                      </ControlTemplate>
                    </RepeatButton.Template>
                  </RepeatButton>
                </Track.DecreaseRepeatButton>
                <Track.IncreaseRepeatButton>
                  <RepeatButton Command="Slider.IncreaseLarge" IsTabStop="False">
                    <RepeatButton.Template>
                      <ControlTemplate TargetType="RepeatButton">
                        <Border Height="6" Background="Transparent"/>
                      </ControlTemplate>
                    </RepeatButton.Template>
                  </RepeatButton>
                </Track.IncreaseRepeatButton>
                <Track.Thumb>
                  <Thumb Width="18" Height="18" Cursor="Hand">
                    <Thumb.Template>
                      <ControlTemplate TargetType="Thumb">
                        <Ellipse Fill="#F28FB1" Stroke="#140B10" StrokeThickness="2"/>
                      </ControlTemplate>
                    </Thumb.Template>
                  </Thumb>
                </Track.Thumb>
              </Track>
            </Grid>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
  </Window.Resources>

  <!-- Outer Dark Frame -->
  <Border BorderBrush="#332630" BorderThickness="1" CornerRadius="10" Background="#0F0F14">
    <Grid>
      <Grid.RowDefinitions>
        <RowDefinition Height="42"/>
        <RowDefinition Height="*"/>
        <RowDefinition Height="38"/>
      </Grid.RowDefinitions>

      <!-- Custom Dark Title Bar -->
      <Border x:Name="TitleBar" Grid.Row="0" Background="#14131A" BorderBrush="#261F28" BorderThickness="0,0,0,1" CornerRadius="10,10,0,0" Padding="14,0,8,0">
        <Grid>
          <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
            <Border Width="22" Height="22" CornerRadius="6" Background="#F28FB1" Margin="0,0,9,0">
              <TextBlock Text="C" FontSize="13" FontWeight="Black" Foreground="#140B10" HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <TextBlock Text="Cadence" FontSize="14" FontWeight="Bold" Foreground="#F6F4FA" VerticalAlignment="Center"/>
            <TextBlock Text="  4K Beatmap Generator" FontSize="11.5" Foreground="#7A7385" VerticalAlignment="Center" Margin="2,1,0,0"/>
          </StackPanel>
          <StackPanel Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center">
            <Button x:Name="BtnMin" Content="&#x2014;" Style="{StaticResource WinBtn}"/>
            <Button x:Name="BtnClose" Content="&#x2715;" Style="{StaticResource WinBtn}"/>
          </StackPanel>
        </Grid>
      </Border>

      <!-- Main Surface (No Ugly Scrollbar; Everything Fits Cleanly) -->
      <ScrollViewer Grid.Row="1" VerticalScrollBarVisibility="Hidden" Padding="15,12,15,10">
        <StackPanel>

          <!-- STEP 1 CARD: ADD A SONG -->
          <Border Background="#15141B" BorderBrush="#462D3B" BorderThickness="1" CornerRadius="14" Padding="14" Margin="0,0,0,10">
            <StackPanel>
              <Grid Margin="0,0,0,10">
                <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                  <Border Width="24" Height="24" CornerRadius="7" Background="#F28FB1" Margin="0,0,10,0">
                    <TextBlock Text="1" FontSize="13" FontWeight="Bold" Foreground="#140B10" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                  </Border>
                  <TextBlock Text="Add a song" FontSize="15.5" FontWeight="Bold" Foreground="#F7F5FA" VerticalAlignment="Center"/>
                </StackPanel>
                <Button x:Name="BtnPreview" Content="&#x25B6; Preview" Style="{StaticResource ChipBtn}" HorizontalAlignment="Right" Visibility="Collapsed"/>
              </Grid>

              <!-- Dashed Drop Zone -->
              <Grid x:Name="DropZone" Height="156" Cursor="Hand" AllowDrop="True" Margin="0,0,0,10">
                <Border x:Name="DropBg" Background="#22141D" CornerRadius="12"/>
                <Rectangle x:Name="DropDash" RadiusX="12" RadiusY="12" Stroke="#9E5E79" StrokeThickness="1.2" StrokeDashArray="4 3" IsHitTestVisible="False"/>
                <StackPanel VerticalAlignment="Center" HorizontalAlignment="Center" Margin="14,0">
                  <Border Width="42" Height="42" CornerRadius="11" Background="#471F33" HorizontalAlignment="Center" Margin="0,0,0,11">
                    <TextBlock x:Name="DropIcon" Text="&#x2191;" FontSize="20" FontWeight="Bold" Foreground="#F28FB1" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                  </Border>
                  <TextBlock x:Name="DropTitle" Text="Drop a song, or click to choose" FontSize="15" FontWeight="Bold" Foreground="#F7F5FA" TextAlignment="Center" TextTrimming="CharacterEllipsis" MaxWidth="430"/>
                  <TextBlock x:Name="DropSub" Text="MP3  &#xB7;  M4A  &#xB7;  FLAC  &#xB7;  OGG  &#xB7;  WAV  &#xB7;  OPUS  &#xB7;  .qp / .osz" FontFamily="Consolas" FontSize="11" Foreground="#9E94A6" TextAlignment="Center" Margin="0,6,0,0"/>
                </StackPanel>
              </Grid>

              <!-- Optional Song Title & Artist -->
              <Grid>
                <Grid.ColumnDefinitions>
                  <ColumnDefinition Width="*"/>
                  <ColumnDefinition Width="10"/>
                  <ColumnDefinition Width="*"/>
                </Grid.ColumnDefinitions>
                <StackPanel Grid.Column="0">
                  <TextBlock Text="Song title (optional)" FontSize="10.5" FontWeight="SemiBold" Foreground="#9B94A6" Margin="2,0,0,3"/>
                  <TextBox x:Name="InTitle" Style="{StaticResource DarkInput}" Tag="taken from the file name"/>
                </StackPanel>
                <StackPanel Grid.Column="2">
                  <TextBlock Text="Song artist (optional)" FontSize="10.5" FontWeight="SemiBold" Foreground="#9B94A6" Margin="2,0,0,3"/>
                  <TextBox x:Name="InArtist" Style="{StaticResource DarkInput}" Tag="the singer or band"/>
                </StackPanel>
              </Grid>
            </StackPanel>
          </Border>

          <!-- STEP 2 CARD: DIFFICULTY & MODE -->
          <Border Background="#15141B" BorderBrush="#382834" BorderThickness="1" CornerRadius="14" Padding="14" Margin="0,0,0,10">
            <StackPanel>
              <Grid Margin="0,0,0,10">
                <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                  <Border Width="24" Height="24" CornerRadius="7" Background="#F28FB1" Margin="0,0,10,0">
                    <TextBlock Text="2" FontSize="13" FontWeight="Bold" Foreground="#140B10" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                  </Border>
                  <TextBlock Text="Difficulty &amp; mode" FontSize="15.5" FontWeight="Bold" Foreground="#F7F5FA" VerticalAlignment="Center"/>
                </StackPanel>

                <!-- Segmented Toggle: Single Map vs 4-Diff Mapset -->
                <Border Background="#101015" BorderBrush="#2D2632" BorderThickness="1" CornerRadius="9" Padding="3" HorizontalAlignment="Right">
                  <StackPanel Orientation="Horizontal">
                    <Button x:Name="BtnModeSingle" Content="Single Map" Style="{StaticResource SegBtn}" Background="#3B2130" Foreground="#F7F5FA"/>
                    <Button x:Name="BtnModeMapset" Content="4-Diff Mapset" Style="{StaticResource SegBtn}" Background="Transparent" Foreground="#8E8698"/>
                  </StackPanel>
                </Border>
              </Grid>

              <!-- Single Map Difficulty Pane -->
              <StackPanel x:Name="PaneSingle">
                <Grid Margin="0,0,0,4">
                  <TextBlock Text="Target difficulty" FontSize="12" Foreground="#9C95A8" VerticalAlignment="Bottom" HorizontalAlignment="Left"/>
                  <TextBlock x:Name="TxtDiffVal" Text="15.0 &#x2605;" FontFamily="Consolas" FontSize="21" FontWeight="Bold" Foreground="#F28FB1" HorizontalAlignment="Right"/>
                </Grid>
                <Slider x:Name="SliderDiff" Minimum="1" Maximum="30" Value="15" TickFrequency="0.5" IsSnapToTickEnabled="True" Style="{StaticResource RoseSlider}" Margin="0,2,0,9"/>
                <StackPanel Orientation="Horizontal">
                  <Button x:Name="Pre6"  Content="6&#x2605; Chill"  Style="{StaticResource ChipBtn}"/>
                  <Button x:Name="Pre11" Content="11&#x2605; Normal" Style="{StaticResource ChipBtn}"/>
                  <Button x:Name="Pre15" Content="15&#x2605; Hard"   Style="{StaticResource ChipBtn}"/>
                  <Button x:Name="Pre20" Content="20&#x2605; Insane" Style="{StaticResource ChipBtn}"/>
                  <Button x:Name="Pre25" Content="25&#x2605; Expert" Style="{StaticResource ChipBtn}"/>
                </StackPanel>
              </StackPanel>

              <!-- 4-Diff Mapset Pane -->
              <StackPanel x:Name="PaneMapset" Visibility="Collapsed">
                <StackPanel Orientation="Horizontal" Margin="0,0,0,9">
                  <Button x:Name="SpCasual"   Content="Casual (4/8/12/16)"    Style="{StaticResource ChipBtn}"/>
                  <Button x:Name="SpStandard" Content="Standard (6/11/16/22)" Style="{StaticResource ChipBtn}"/>
                  <Button x:Name="SpPro"      Content="Pro (12/17/22/27)"     Style="{StaticResource ChipBtn}"/>
                </StackPanel>
                <Grid>
                  <Grid.ColumnDefinitions>
                    <ColumnDefinition Width="*"/>
                    <ColumnDefinition Width="8"/>
                    <ColumnDefinition Width="*"/>
                    <ColumnDefinition Width="8"/>
                    <ColumnDefinition Width="*"/>
                    <ColumnDefinition Width="8"/>
                    <ColumnDefinition Width="*"/>
                  </Grid.ColumnDefinitions>
                  <StackPanel Grid.Column="0">
                    <TextBlock Text="Easy &#x2605;" FontSize="11" Foreground="#9C95A8" Margin="2,0,0,4"/>
                    <TextBox x:Name="Ms0" Text="6" Style="{StaticResource DarkInput}" HorizontalContentAlignment="Center"/>
                  </StackPanel>
                  <StackPanel Grid.Column="2">
                    <TextBlock Text="Normal &#x2605;" FontSize="11" Foreground="#9C95A8" Margin="2,0,0,4"/>
                    <TextBox x:Name="Ms1" Text="11" Style="{StaticResource DarkInput}" HorizontalContentAlignment="Center"/>
                  </StackPanel>
                  <StackPanel Grid.Column="4">
                    <TextBlock Text="Hard &#x2605;" FontSize="11" Foreground="#9C95A8" Margin="2,0,0,4"/>
                    <TextBox x:Name="Ms2" Text="16" Style="{StaticResource DarkInput}" HorizontalContentAlignment="Center"/>
                  </StackPanel>
                  <StackPanel Grid.Column="6">
                    <TextBlock Text="Insane &#x2605;" FontSize="11" Foreground="#9C95A8" Margin="2,0,0,4"/>
                    <TextBox x:Name="Ms3" Text="22" Style="{StaticResource DarkInput}" HorizontalContentAlignment="Center"/>
                  </StackPanel>
                </Grid>
              </StackPanel>

              <!-- Primary Generate Button -->
              <Button x:Name="BtnGenerate" Content="Generate 4K Map" Style="{StaticResource RoseBtn}" Margin="0,12,0,0"/>

              <!-- Clean Embedded Loading / Progress Bar Area -->
              <Border x:Name="ProgCard" Background="#100F15" BorderBrush="#2D2430" BorderThickness="1" CornerRadius="10" Padding="12,9" Margin="0,10,0,0">
                <StackPanel>
                  <Grid Margin="0,0,0,6">
                    <TextBlock x:Name="TxtProgStage" Text="Initializing engine..." FontSize="12.5" FontWeight="SemiBold" Foreground="#ECE8F2" HorizontalAlignment="Left" TextTrimming="CharacterEllipsis" MaxWidth="340"/>
                    <TextBlock x:Name="TxtProgRight" Text="" FontFamily="Consolas" FontSize="12" FontWeight="Bold" Foreground="#F28FB1" HorizontalAlignment="Right"/>
                  </Grid>
                  <Border Height="7" CornerRadius="4" Background="#251E28" ClipToBounds="True">
                    <Border x:Name="ProgBarFill" HorizontalAlignment="Left" Width="0" CornerRadius="4">
                      <Border.Background>
                        <LinearGradientBrush StartPoint="0,0" EndPoint="1,0">
                          <GradientStop Color="#E26D96" Offset="0"/>
                          <GradientStop Color="#F5A3C0" Offset="1"/>
                        </LinearGradientBrush>
                      </Border.Background>
                    </Border>
                  </Border>
                  <TextBlock x:Name="TxtProgDetail" Text="Starting Cadence AI worker..." FontSize="11" Foreground="#898194" Margin="0,5,0,0" HorizontalAlignment="Left" TextTrimming="CharacterEllipsis"/>
                </StackPanel>
              </Border>
            </StackPanel>
          </Border>

          <!-- STEP 3 CARD: EXPORT & DIRECT IMPORT -->
          <Border Background="#15141B" BorderBrush="#382834" BorderThickness="1" CornerRadius="14" Padding="14">
            <StackPanel>
              <Grid Margin="0,0,0,8">
                <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                  <Border Width="24" Height="24" CornerRadius="7" Background="#F28FB1" Margin="0,0,10,0">
                    <TextBlock Text="3" FontSize="13" FontWeight="Bold" Foreground="#140B10" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                  </Border>
                  <TextBlock Text="Export &amp; import" FontSize="15.5" FontWeight="Bold" Foreground="#F7F5FA" VerticalAlignment="Center"/>
                </StackPanel>
                <TextBlock x:Name="TxtResultBadge" Text="Generate a map first" FontFamily="Consolas" FontSize="11" Foreground="#7A7385" HorizontalAlignment="Right" VerticalAlignment="Center"/>
              </Grid>

              <TextBlock x:Name="TxtResultSummary" Text="Exports playable Quaver (.qp) and osu!mania 4K (.osz) packages with synced audio." FontSize="11.5" Foreground="#9B93A6" TextWrapping="Wrap" Margin="0,0,0,10"/>

              <Grid>
                <Grid.RowDefinitions>
                  <RowDefinition Height="Auto"/>
                  <RowDefinition Height="8"/>
                  <RowDefinition Height="Auto"/>
                </Grid.RowDefinitions>
                <Grid.ColumnDefinitions>
                  <ColumnDefinition Width="*"/>
                  <ColumnDefinition Width="8"/>
                  <ColumnDefinition Width="*"/>
                </Grid.ColumnDefinitions>

                <Button x:Name="BtnImpQuaver" Grid.Row="0" Grid.Column="0" Content="Import to Quaver" Style="{StaticResource GhostBtn}" IsEnabled="False"/>
                <Button x:Name="BtnImpOsu"    Grid.Row="0" Grid.Column="2" Content="Import to osu!"   Style="{StaticResource GhostBtn}" IsEnabled="False"/>
                <Button x:Name="BtnExpQp"     Grid.Row="2" Grid.Column="0" Content="Export .qp (Quaver)" Style="{StaticResource GhostBtn}" IsEnabled="False"/>
                <Button x:Name="BtnExpOsz"    Grid.Row="2" Grid.Column="2" Content="Export .osz (osu!mania)" Style="{StaticResource GhostBtn}" IsEnabled="False"/>
              </Grid>
            </StackPanel>
          </Border>

        </StackPanel>
      </ScrollViewer>

      <!-- Dark Footer Bar -->
      <Border Grid.Row="2" Background="#14131A" BorderBrush="#261F28" BorderThickness="0,1,0,0" CornerRadius="0,0,10,10" Padding="14,0">
        <Grid>
          <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
            <Ellipse x:Name="DotStatus" Width="7" Height="7" Fill="#F28FB1" Margin="0,0,7,0"/>
            <TextBlock x:Name="TxtHwFoot" Text="Detecting GPU..." FontSize="11" Foreground="#968FA3" VerticalAlignment="Center" TextTrimming="CharacterEllipsis" MaxWidth="310"/>
          </StackPanel>
          <StackPanel Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center">
            <Button x:Name="BtnOpenDir" Content="Maps Folder" Padding="8,3" FontSize="11" Margin="0,0,6,0" Style="{StaticResource ChipBtn}"/>
            <Button x:Name="BtnUninstall" Content="Uninstall" Padding="8,3" FontSize="11" Background="#251319" Foreground="#F39AAA" BorderBrush="#5C2434" Style="{StaticResource ChipBtn}"/>
          </StackPanel>
        </Grid>
      </Border>
    </Grid>
  </Border>
</Window>
"@

$reader = New-Object System.Xml.XmlNodeReader $xaml
$window = [Windows.Markup.XamlReader]::Load($reader)

# Apply Windows 11 DWM dark mode + rounded corners once HWND exists
$window.Add_SourceInitialized({
    $helper = New-Object System.Windows.Interop.WindowInteropHelper $window
    [CadenceWin32]::ApplyDarkDwm($helper.Handle)
})

# Bind controls
$TitleBar         = $window.FindName("TitleBar")
$BtnMin           = $window.FindName("BtnMin")
$BtnClose         = $window.FindName("BtnClose")
$DropZone         = $window.FindName("DropZone")
$DropBg           = $window.FindName("DropBg")
$DropDash         = $window.FindName("DropDash")
$DropIcon         = $window.FindName("DropIcon")
$DropTitle        = $window.FindName("DropTitle")
$DropSub          = $window.FindName("DropSub")
$BtnPreview       = $window.FindName("BtnPreview")
$InTitle          = $window.FindName("InTitle")
$InArtist         = $window.FindName("InArtist")
$BtnModeSingle    = $window.FindName("BtnModeSingle")
$BtnModeMapset    = $window.FindName("BtnModeMapset")
$PaneSingle       = $window.FindName("PaneSingle")
$PaneMapset       = $window.FindName("PaneMapset")
$SliderDiff       = $window.FindName("SliderDiff")
$TxtDiffVal       = $window.FindName("TxtDiffVal")
$Ms0              = $window.FindName("Ms0")
$Ms1              = $window.FindName("Ms1")
$Ms2              = $window.FindName("Ms2")
$Ms3              = $window.FindName("Ms3")
$BtnGenerate      = $window.FindName("BtnGenerate")
$ProgBarFill      = $window.FindName("ProgBarFill")
$TxtProgStage     = $window.FindName("TxtProgStage")
$TxtProgRight     = $window.FindName("TxtProgRight")
$TxtProgDetail    = $window.FindName("TxtProgDetail")
$TxtResultBadge   = $window.FindName("TxtResultBadge")
$TxtResultSummary = $window.FindName("TxtResultSummary")
$BtnImpQuaver     = $window.FindName("BtnImpQuaver")
$BtnImpOsu        = $window.FindName("BtnImpOsu")
$BtnExpQp         = $window.FindName("BtnExpQp")
$BtnExpOsz        = $window.FindName("BtnExpOsz")
$DotStatus        = $window.FindName("DotStatus")
$TxtHwFoot        = $window.FindName("TxtHwFoot")
$BtnOpenDir       = $window.FindName("BtnOpenDir")
$BtnUninstall     = $window.FindName("BtnUninstall")

# Title bar drag & window controls
$TitleBar.Add_MouseLeftButtonDown({ $window.DragMove() })
$BtnMin.Add_Click({ $window.WindowState = "Minimized" })
$BtnClose.Add_Click({ $window.Close() })

# App state
$script:SelectedAudio = ""
$script:GenMode       = "single"
$script:IsGenerating  = $false
$script:WorkerReady   = $false
$script:ModelReady    = $false
$script:LastResult    = $null
$script:GenStartTime  = $null
$script:LastPct       = 0.0
$script:AudioPlayer   = New-Object System.Windows.Media.MediaPlayer
$script:IsPlaying     = $false
$script:WorkerProc    = $null
$script:MsgQueue      = New-Object "System.Collections.Concurrent.ConcurrentQueue[string]"

function Set-ProgressBar([double]$pct) {
    $clamped = [math]::Max(0.0, [math]::Min(100.0, $pct))
    $parent = $ProgBarFill.Parent
    $fullW = if ($parent -and $parent.ActualWidth -gt 10) { $parent.ActualWidth } else { 448.0 }
    $ProgBarFill.Width = ($fullW * $clamped / 100.0)
}

function Stop-AudioPreview {
    if ($script:IsPlaying) {
        $script:AudioPlayer.Stop()
        $script:AudioPlayer.Close()
        $script:IsPlaying = $false
        $BtnPreview.Content = ([char]0x25B6) + " Preview"
    }
}

function Set-SelectedSong([string]$path) {
    if (-not $path -or -not (Test-Path $path)) { return }
    Stop-AudioPreview
    $fi = Get-Item $path
    $script:SelectedAudio = $fi.FullName
    $DropTitle.Text = $fi.Name
    $mb = [math]::Round($fi.Length / 1MB, 2)
    $DropSub.Text = "$mb MB  ·  Ready to generate (drop or click to replace)"
    $DropIcon.Text = [char]0x2713
    $DropDash.Stroke = [Windows.Media.BrushConverter]::new().ConvertFromString("#F28FB1")
    $ext = $fi.Extension.ToLower()
    if ($ext -in @(".mp3", ".wav", ".m4a", ".wma")) {
        $BtnPreview.Visibility = "Visible"
    } else {
        $BtnPreview.Visibility = "Collapsed"
    }
}

$BtnPreview.Add_Click({
    if (-not $script:SelectedAudio) { return }
    if ($script:IsPlaying) {
        Stop-AudioPreview
    } else {
        try {
            $script:AudioPlayer.Open([Uri]$script:SelectedAudio)
            $script:AudioPlayer.Play()
            $script:IsPlaying = $true
            $BtnPreview.Content = ([char]0x25A0) + " Stop"
        } catch {}
    }
})

# Drag & Drop + Click Browse
$DropZone.Add_MouseLeftButtonUp({
    $dlg = New-Object Microsoft.Win32.OpenFileDialog
    $dlg.Title = "Choose a song"
    $dlg.Filter = "Audio & Beatmaps|*.mp3;*.wav;*.ogg;*.flac;*.m4a;*.opus;*.qp;*.osz|All Files|*.*"
    if ($dlg.ShowDialog() -eq $true) {
        Set-SelectedSong $dlg.FileName
    }
})

$bc = New-Object System.Windows.Media.BrushConverter
$DropZone.Add_DragEnter({
    param($s, $e)
    if ($e.Data.GetDataPresent([Windows.DataFormats]::FileDrop)) {
        $e.Effects = [Windows.DragDropEffects]::Copy
        $DropBg.Background = $bc.ConvertFromString("#301A27")
        $DropDash.Stroke   = $bc.ConvertFromString("#F28FB1")
    }
})
$DropZone.Add_DragLeave({
    $DropBg.Background = $bc.ConvertFromString("#22141D")
    if (-not $script:SelectedAudio) { $DropDash.Stroke = $bc.ConvertFromString("#9E5E79") }
})
$DropZone.Add_Drop({
    param($s, $e)
    $DropBg.Background = $bc.ConvertFromString("#22141D")
    if ($e.Data.GetDataPresent([Windows.DataFormats]::FileDrop)) {
        $files = $e.Data.GetData([Windows.DataFormats]::FileDrop)
        if ($files -and $files.Length -gt 0) { Set-SelectedSong $files[0] }
    }
})

# Mode & Difficulty controls
function Update-ModeUi([string]$m) {
    $script:GenMode = $m
    if ($m -eq "single") {
        $BtnModeSingle.Background = $bc.ConvertFromString("#3B2130")
        $BtnModeSingle.Foreground = $bc.ConvertFromString("#F7F5FA")
        $BtnModeMapset.Background = [Windows.Media.Brushes]::Transparent
        $BtnModeMapset.Foreground = $bc.ConvertFromString("#8E8698")
        $PaneSingle.Visibility = "Visible"
        $PaneMapset.Visibility = "Collapsed"
        if (-not $script:IsGenerating) { $BtnGenerate.Content = "Generate 4K Map" }
    } else {
        $BtnModeMapset.Background = $bc.ConvertFromString("#3B2130")
        $BtnModeMapset.Foreground = $bc.ConvertFromString("#F7F5FA")
        $BtnModeSingle.Background = [Windows.Media.Brushes]::Transparent
        $BtnModeSingle.Foreground = $bc.ConvertFromString("#8E8698")
        $PaneSingle.Visibility = "Collapsed"
        $PaneMapset.Visibility = "Visible"
        if (-not $script:IsGenerating) { $BtnGenerate.Content = "Generate 4-Diff Mapset" }
    }
}
$BtnModeSingle.Add_Click({ Update-ModeUi "single" })
$BtnModeMapset.Add_Click({ Update-ModeUi "mapset" })

$SliderDiff.Add_ValueChanged({
    $TxtDiffVal.Text = ("{0:F1} " -f $SliderDiff.Value) + [char]0x2605
})
$window.FindName("Pre6").Add_Click({  $SliderDiff.Value = 6 })
$window.FindName("Pre11").Add_Click({ $SliderDiff.Value = 11 })
$window.FindName("Pre15").Add_Click({ $SliderDiff.Value = 15 })
$window.FindName("Pre20").Add_Click({ $SliderDiff.Value = 20 })
$window.FindName("Pre25").Add_Click({ $SliderDiff.Value = 25 })

$window.FindName("SpCasual").Add_Click({   $Ms0.Text="4";  $Ms1.Text="8";  $Ms2.Text="12"; $Ms3.Text="16" })
$window.FindName("SpStandard").Add_Click({ $Ms0.Text="6";  $Ms1.Text="11"; $Ms2.Text="16"; $Ms3.Text="22" })
$window.FindName("SpPro").Add_Click({      $Ms0.Text="12"; $Ms1.Text="17"; $Ms2.Text="22"; $Ms3.Text="27" })

# Silent Python Worker Management (ZERO console window, ZERO taskbar entry)
function Send-WorkerJson([hashtable]$obj) {
    if ($script:WorkerProc -and -not $script:WorkerProc.HasExited) {
        $json = ($obj | ConvertTo-Json -Compress -Depth 6)
        $script:WorkerProc.StandardInput.WriteLine($json)
        $script:WorkerProc.StandardInput.Flush()
    }
}

function Start-SilentWorker {
    if (-not $VenvPyw -or -not (Test-Path $WorkerPy)) {
        $TxtProgStage.Text = "Python worker not found"
        $TxtProgDetail.Text = "Verify Cadence installation."
        return
    }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $VenvPyw
    $psi.Arguments = "-u `"$WorkerPy`""
    $psi.WorkingDirectory = $AppDir
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Hidden
    $psi.RedirectStandardInput  = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError  = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.EnvironmentVariables["CADENCE_HOME"] = $CadenceHome
    $psi.EnvironmentVariables["HF_HOME"]      = Join-Path $CadenceHome "cache\hf"
    $psi.EnvironmentVariables["TORCH_HOME"]   = Join-Path $CadenceHome "cache\torch"
    $psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8"

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    $queueRef = $script:MsgQueue
    $proc.add_OutputDataReceived({
        param($sender, $ev)
        if ($ev.Data) { $queueRef.Enqueue($ev.Data) }
    })
    $proc.Start() | Out-Null
    $proc.BeginOutputReadLine()
    $script:WorkerProc = $proc
}

function Parse-DiffSafe([string]$s, [double]$fallback) {
    $clean = $s -replace '[^0-9.]', ''
    $val = 0.0
    if ([double]::TryParse($clean, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$val)) {
        return [math]::Max(1.0, [math]::Min(30.0, $val))
    }
    return $fallback
}

# Generate click
$BtnGenerate.Add_Click({
    if (-not $script:SelectedAudio) {
        $TxtProgStage.Text  = "Drop or select a song first"
        $TxtProgDetail.Text = "Click the drop zone in Step 1 or drag an audio file onto the window."
        return
    }
    if (-not $script:WorkerReady) {
        $TxtProgStage.Text  = "Engine still starting..."
        $TxtProgDetail.Text = "Please wait a moment for Cadence to finish initializing."
        return
    }
    Stop-AudioPreview
    $script:IsGenerating = $true
    $script:GenStartTime = [DateTime]::UtcNow
    $script:LastPct      = 2.0
    $BtnGenerate.IsEnabled = $false
    $BtnGenerate.Content   = "Generating..."
    $BtnImpQuaver.IsEnabled = $false
    $BtnImpOsu.IsEnabled    = $false
    $BtnExpQp.IsEnabled     = $false
    $BtnExpOsz.IsEnabled    = $false
    $TxtProgStage.Text  = "Starting generation..."
    $TxtProgRight.Text  = "2%  0.0s"
    $TxtProgDetail.Text = [IO.Path]::GetFileName($script:SelectedAudio)
    Set-ProgressBar 2.0

    $payload = @{
        cmd        = "generate"
        audio_path = $script:SelectedAudio
        mode       = $script:GenMode
        diff       = [double]$SliderDiff.Value
        title      = $InTitle.Text
        artist     = $InArtist.Text
        mapset_tiers = @(
            @{ name = "Easy";   diff = (Parse-DiffSafe $Ms0.Text 6.0) },
            @{ name = "Normal"; diff = (Parse-DiffSafe $Ms1.Text 11.0) },
            @{ name = "Hard";   diff = (Parse-DiffSafe $Ms2.Text 16.0) },
            @{ name = "Insane"; diff = (Parse-DiffSafe $Ms3.Text 22.0) }
        )
    }
    Send-WorkerJson $payload
})

# Export & Direct Import handlers
$BtnImpQuaver.Add_Click({
    if ($script:LastResult) {
        $TxtProgDetail.Text = "Importing into Quaver..."
        Send-WorkerJson @{ cmd = "import"; game = "quaver"; path = $script:LastResult.qp_path }
    }
})
$BtnImpOsu.Add_Click({
    if ($script:LastResult) {
        $TxtProgDetail.Text = "Importing into osu!..."
        Send-WorkerJson @{ cmd = "import"; game = "osu"; path = $script:LastResult.osz_path }
    }
})
$BtnExpQp.Add_Click({
    if (-not $script:LastResult -or -not (Test-Path $script:LastResult.qp_path)) { return }
    $dlg = New-Object Microsoft.Win32.SaveFileDialog
    $dlg.Filter = "Quaver Mapset (*.qp)|*.qp"
    $dlg.FileName = [IO.Path]::GetFileName($script:LastResult.qp_path)
    if ($dlg.ShowDialog() -eq $true) {
        Copy-Item -Force $script:LastResult.qp_path $dlg.FileName
        $TxtProgDetail.Text = "Saved Quaver package: $($dlg.FileName)"
    }
})
$BtnExpOsz.Add_Click({
    if (-not $script:LastResult -or -not (Test-Path $script:LastResult.osz_path)) { return }
    $dlg = New-Object Microsoft.Win32.SaveFileDialog
    $dlg.Filter = "osu! Beatmap Package (*.osz)|*.osz"
    $dlg.FileName = [IO.Path]::GetFileName($script:LastResult.osz_path)
    if ($dlg.ShowDialog() -eq $true) {
        Copy-Item -Force $script:LastResult.osz_path $dlg.FileName
        $TxtProgDetail.Text = "Saved osu!mania package: $($dlg.FileName)"
    }
})

$BtnOpenDir.Add_Click({
    New-Item -ItemType Directory -Force -Path $OutputsDir | Out-Null
    Start-Process "explorer.exe" $OutputsDir
})

$BtnUninstall.Add_Click({
    $ans = [System.Windows.MessageBox]::Show(
        "Completely uninstall Cadence?`n`nThis stops Cadence and permanently deletes:`n  $InstallDir`nplus Desktop and Start Menu shortcuts (zero trace remaining).",
        "Uninstall Cadence", "YesNo", "Warning"
    )
    if ($ans -eq "Yes") {
        Stop-AudioPreview
        if ($script:WorkerProc -and -not $script:WorkerProc.HasExited) {
            try { $script:WorkerProc.Kill() } catch {}
        }
        if (Test-Path $UninstallPs1) {
            $vbs = Join-Path $InstallDir "Cadence.vbs"
            if (Test-Path $vbs) {
                Start-Process wscript.exe -ArgumentList "//B //Nologo `"$vbs`" `"$UninstallPs1`" `"$InstallDir`" -Silent"
            } else {
                Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$UninstallPs1`" -InstallDir `"$InstallDir`" -Silent" -WindowStyle Hidden
            }
            $window.Close()
        }
    }
})

# 80ms UI message pump (keeps WPF silky smooth, never freezes)
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(80)
$timer.Add_Tick({
    # Live smooth timer & gentle monotonic progress creep during generation
    if ($script:IsGenerating -and $script:GenStartTime) {
        $el = ([DateTime]::UtcNow - $script:GenStartTime).TotalSeconds
        if ($script:LastPct -lt 95.0) { $script:LastPct = [math]::Min(95.0, $script:LastPct + 0.05) }
        Set-ProgressBar $script:LastPct
        $TxtProgRight.Text = ("{0}%  {1:F1}s" -f [math]::Round($script:LastPct), $el)
    }

    $line = $null
    while ($script:MsgQueue.TryDequeue([ref]$line)) {
        try { $m = $line | ConvertFrom-Json } catch { continue }
        switch ($m.type) {
            "ready" {
                $script:WorkerReady = $true
                if ($m.hardware -and $m.hardware.label) { $TxtHwFoot.Text = $m.hardware.label }
                $DotStatus.Fill = $bc.ConvertFromString("#34D399")
                if ($m.games) {
                    if ($m.games.quaver.installed) { $BtnImpQuaver.Content = "Import to Quaver " + [char]0x2713 }
                    if ($m.games.osu.installed) {
                        $v = if ($m.games.osu.variant) { $m.games.osu.variant } else { "osu!" }
                        $BtnImpOsu.Content = "Import to $v " + [char]0x2713
                    }
                }
            }
            "model_status" {
                if ($m.status -eq "downloading") {
                    $TxtProgStage.Text  = "Downloading Cadence 70M from HuggingFace..."
                    $TxtProgDetail.Text = $m.detail
                    $TxtProgRight.Text  = ("{0}%" -f [math]::Round([double]$m.pct))
                    Set-ProgressBar ([double]$m.pct)
                } elseif ($m.status -eq "ready") {
                    $script:ModelReady = $true
                    if (-not $script:IsGenerating) {
                        $TxtProgStage.Text  = "Ready"
                        $TxtProgDetail.Text = "Cadence 70M loaded · drop a song and click Generate"
                        $TxtProgRight.Text  = ""
                        Set-ProgressBar 0
                    }
                } elseif ($m.status -eq "error") {
                    $TxtProgStage.Text  = "Model download failed"
                    $TxtProgDetail.Text = $m.detail
                }
            }
            "progress" {
                $p = [double]$m.pct
                if ($p -gt $script:LastPct) { $script:LastPct = $p }
                Set-ProgressBar $script:LastPct
                if ($m.stage)  { $TxtProgStage.Text  = $m.stage }
                if ($m.detail) { $TxtProgDetail.Text = $m.detail }
                if ($script:GenStartTime) {
                    $el = ([DateTime]::UtcNow - $script:GenStartTime).TotalSeconds
                    $TxtProgRight.Text = ("{0}%  {1:F1}s" -f [math]::Round($script:LastPct), $el)
                }
            }
            "result" {
                $script:IsGenerating = $false
                $script:LastResult   = $m.data
                $BtnGenerate.IsEnabled = $true
                $BtnGenerate.Content = if ($script:GenMode -eq "mapset") { "Generate 4-Diff Mapset" } else { "Generate 4K Map" }
                Set-ProgressBar 100.0
                $TxtProgStage.Text  = if ($m.data.mode -eq "mapset") { "4-Difficulty Mapset Ready!" } else { "4K Map Ready!" }
                $TxtProgRight.Text  = ("100%  {0}s" -f $m.data.elapsed_s)
                $TxtProgDetail.Text = "$($m.data.artist) - $($m.data.title) · $($m.data.bpm) BPM"

                $BtnImpQuaver.IsEnabled = $true
                $BtnImpOsu.IsEnabled    = $true
                $BtnExpQp.IsEnabled     = $true
                $BtnExpOsz.IsEnabled    = $true

                if ($m.data.mode -eq "mapset" -and $m.data.tiers) {
                    $parts = @()
                    foreach ($t in $m.data.tiers) { $parts += "$($t.name) $($t.actual_diff)" + [char]0x2605 }
                    $TxtResultBadge.Text = "4 Diffs Ready"
                    $TxtResultBadge.Foreground = $bc.ConvertFromString("#34D399")
                    $TxtResultSummary.Text = ($parts -join "  ·  ") + "  ·  $($m.data.bpm) BPM"
                } else {
                    $TxtResultBadge.Text = ("{0}" -f $m.data.actual_diff) + [char]0x2605 + " Ready"
                    $TxtResultBadge.Foreground = $bc.ConvertFromString("#34D399")
                    $TxtResultSummary.Text = "Measured $($m.data.actual_diff)" + [char]0x2605 + " (target $($m.data.target_diff)" + [char]0x2605 + ")  ·  $($m.data.notes) notes  ·  $($m.data.ln_pct)% LN  ·  $($m.data.bpm) BPM"
                }
            }
            "import_result" {
                $TxtProgDetail.Text = $m.message
                if ($m.ok) { $TxtProgStage.Text = "Imported!" }
            }
            "error" {
                $script:IsGenerating = $false
                $BtnGenerate.IsEnabled = $true
                $BtnGenerate.Content = if ($script:GenMode -eq "mapset") { "Generate 4-Diff Mapset" } else { "Generate 4K Map" }
                $TxtProgStage.Text  = "Error"
                $TxtProgDetail.Text = $m.message
            }
        }
    }
})

# Clean shutdown: stop preview & worker immediately when window closes (zero lingering processes!)
$window.Add_Closed({
    $timer.Stop()
    Stop-AudioPreview
    if ($script:WorkerProc -and -not $script:WorkerProc.HasExited) {
        try { Send-WorkerJson @{ cmd = "quit" } } catch {}
        Start-Sleep -Milliseconds 150
        try { if (-not $script:WorkerProc.HasExited) { $script:WorkerProc.Kill() } } catch {}
    }
})

$window.Add_ContentRendered({
    Start-SilentWorker
    $timer.Start()
})

$window.ShowDialog() | Out-Null
