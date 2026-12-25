$ErrorActionPreference = "Stop"

$repoRoot = "E:\gemini-neko-pet"
$entry = Join-Path $repoRoot "runtime\node_modules\dsh-pet\lib\standalone.js"
$companion = Join-Path $repoRoot "scripts\pet_companion.py"
$logDir = Join-Path $repoRoot "runtime\logs"

New-Item -ItemType Directory -Path $logDir -Force | Out-Null

# 1. Start dsh-pet standalone (with duplicate-instance guard)
$escapedEntry = [regex]::Escape($entry)
$existingPet = Get-CimInstance Win32_Process -Filter "Name = 'node.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match $escapedEntry }
if (-not $existingPet) {
    $nodeExe = (Get-Command node.exe -ErrorAction Stop).Source
    $stdoutLog = Join-Path $logDir "pet.out.log"
    $stderrLog = Join-Path $logDir "pet.err.log"

    # Pass --dsh so it always loads C:\Users\<user>\.dsh\dsh-pet (never empty node_modules\...\data)
    Start-Process `
        -FilePath $nodeExe `
        -ArgumentList @("`"$entry`"", "--dsh") `
        -WorkingDirectory $repoRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog | Out-Null
}

# 2. Start P2 bidirectional menu companion daemon (with duplicate-instance guard)
if (Test-Path $companion) {
    $escapedCompanion = [regex]::Escape($companion)
    $existingComp = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object {
            ($_.Name -eq 'pythonw.exe' -or $_.Name -eq 'python.exe') -and
            $_.CommandLine -match $escapedCompanion
        }
    if (-not $existingComp) {
        $pyExe = $null
        $pywCmd = Get-Command pythonw.exe -ErrorAction SilentlyContinue
        if ($pywCmd -and $pywCmd.Source -notlike '*\WindowsApps\*') {
            $pyExe = $pywCmd.Source
        }
        if (-not $pyExe) {
            $pyCmd = Get-Command python.exe -ErrorAction SilentlyContinue
            if ($pyCmd -and $pyCmd.Source -notlike '*\WindowsApps\*') {
                $pyExe = $pyCmd.Source
            }
        }
        if (-not $pyExe) {
            $pyLauncher = Get-Command pyw.exe -ErrorAction SilentlyContinue
            if ($pyLauncher) { $pyExe = $pyLauncher.Source }
        }
        if ($pyExe) {
            Start-Process `
                -FilePath $pyExe `
                -ArgumentList @("`"$companion`"") `
                -WorkingDirectory $repoRoot `
                -WindowStyle Hidden | Out-Null
        }
    }
}
