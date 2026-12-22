$ErrorActionPreference = "Stop"

$repoRoot = "E:\gemini-neko-pet"
$entry = Join-Path $repoRoot "runtime\node_modules\dsh-pet\lib\standalone.js"
$logDir = Join-Path $repoRoot "runtime\logs"

# Prevent duplicate instances by checking live standalone.js command lines directly
$escapedEntry = [regex]::Escape($entry)
$existing = Get-CimInstance Win32_Process -Filter "Name = 'node.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match $escapedEntry }
if ($existing) {
    exit 0
}

$nodeExe = (Get-Command node.exe -ErrorAction Stop).Source
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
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
