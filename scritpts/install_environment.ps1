$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$Project = 'E:\machine learning'
$Conda = 'E:\minicoda\Scripts\conda.exe'
$Evidence = Join-Path $Project 'artifacts\environment'
New-Item -ItemType Directory -Force -Path $Evidence | Out-Null
Set-Location $Project
$Host.UI.RawUI.WindowTitle = 'PromptBERT - Environment Installation Evidence'
Start-Transcript -Path (Join-Path $Evidence 'installation.log') -Append
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type @'
using System;
using System.Runtime.InteropServices;
public class EvidenceWindow {
 [DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow();
 [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int cmd);
 [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
}
'@
function Save-Evidence([string]$Name) {
    Write-Host "Evidence time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')"
    Write-Host "Project: $Project"
    $h = [EvidenceWindow]::GetConsoleWindow()
    if ($h -ne [IntPtr]::Zero) {
        [void][EvidenceWindow]::ShowWindow($h, 3)
        [void][EvidenceWindow]::SetForegroundWindow($h)
    }
    Start-Sleep -Seconds 2
    $bounds = [Windows.Forms.SystemInformation]::VirtualScreen
    $image = New-Object Drawing.Bitmap $bounds.Width, $bounds.Height
    $graphics = [Drawing.Graphics]::FromImage($image)
    try {
        $graphics.CopyFromScreen($bounds.Location, [Drawing.Point]::Empty, $bounds.Size)
        $path = Join-Path $Evidence $Name
        $image.Save($path, [Drawing.Imaging.ImageFormat]::Png)
        "$(Get-Date -Format o)`t$Name`t$Project" | Add-Content (Join-Path $Evidence 'screenshots.tsv')
    } finally { $graphics.Dispose(); $image.Dispose() }
}
function Run-Step([string]$Label, [string]$Program, [string[]]$Arguments) {
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    Write-Host ('> ' + $Program + ' ' + ($Arguments -join ' '))
    & $Program @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}
try {
    'running' | Set-Content (Join-Path $Evidence 'status.txt')
    Clear-Host
    Write-Host 'PromptBERT course project: actual environment installation'
    Write-Host "Started: $(Get-Date -Format o)"
    Run-Step 'Conda version' $Conda @('--version')
    Run-Step 'GPU driver and hardware' 'nvidia-smi.exe' @('--query-gpu=name,driver_version,memory.total', '--format=csv')
    Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version | Format-List
    Get-CimInstance Win32_ComputerSystem | Select-Object @{n='RAM_GB';e={[math]::Round($_.TotalPhysicalMemory / 1GB, 1)}} | Format-List
    Save-Evidence '01-system-and-conda.png'
    $Py = 'E:\minicoda\envs\promptbert\python.exe'
    if (!(Test-Path $Py)) {
        Run-Step 'Create isolated Python 3.11 environment (conda-forge)' $Conda @('create','-n','promptbert','--override-channels','-c','https://conda.anaconda.org/conda-forge','python=3.11','pip','-y')
    } else {
        Write-Host 'Reusing existing isolated promptbert environment (no deletion).'
    }
    if (!(Test-Path $Py)) { throw 'Expected environment Python not found' }
    Run-Step 'Python version' $Py @('--version')
    Run-Step 'Update packaging tools' $Py @('-m','pip','install','--upgrade','pip','setuptools','wheel')
    Save-Evidence '02-python-environment.png'
    Run-Step 'Install CUDA-enabled PyTorch' $Py @('-m','pip','install','torch==2.7.1','--index-url','https://download.pytorch.org/whl/cu128')
    Clear-Host
    Write-Host 'PromptBERT: PyTorch CUDA verification (real execution)'
    Run-Step 'Verify real GPU computation' $Py @((Join-Path $Project 'scripts\verify_gpu.py'))
    Save-Evidence '03-pytorch-gpu.png'
    Run-Step 'Install experiment and reporting packages' $Py @('-m','pip','install','-r',(Join-Path $Project 'requirements-environment.txt'))
    Clear-Host
    Write-Host 'PromptBERT course project: final environment verification'
    Run-Step 'Dependency consistency' $Py @('-m','pip','check')
    Run-Step 'Verify packages and document generation' $Py @((Join-Path $Project 'scripts\verify_environment.py'))
    Run-Step 'Verify real GPU computation' $Py @((Join-Path $Project 'scripts\verify_gpu.py'))
    & $Py -m pip freeze | Out-File -Encoding utf8 (Join-Path $Project 'requirements-lock.txt')
    if ($LASTEXITCODE -ne 0) { throw 'pip freeze failed' }
    & $Conda env export -n promptbert --no-builds | Out-File -Encoding utf8 (Join-Path $Project 'environment.yml')
    if ($LASTEXITCODE -ne 0) { throw 'Conda environment export failed' }
    Write-Host "Environment: E:\minicoda\envs\promptbert" -ForegroundColor Green
    Write-Host 'Base environment was not modified. No training was performed.'
    Write-Host "Evidence: $Evidence"
    Save-Evidence '04-dependencies-verified.png'
    'success' | Set-Content (Join-Path $Evidence 'status.txt')
} catch {
    Write-Host $_ -ForegroundColor Red
    $_ | Out-File -Encoding utf8 (Join-Path $Evidence 'error.txt')
    'failed' | Set-Content (Join-Path $Evidence 'status.txt')
    try { Save-Evidence 'failure.png' } catch { Write-Host "Screenshot failed: $_" }
} finally {
    Stop-Transcript
}
