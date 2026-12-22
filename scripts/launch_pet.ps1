$ErrorActionPreference = "Stop"

$repoRoot = "E:\gemini-neko-pet"
$entry = Join-Path $repoRoot "runtime\node_modules\dsh-pet\lib\standalone.js"
$runtimeFile = Join-Path $env:USERPROFILE ".dsh\dsh-pet\standalone-runtime.json"
$logDir = Join-Path $repoRoot "runtime\logs"

# Prevent duplicate pet instances if already running
if (Test-Path $runtimeFile) {
    try {
        $rt = Get-Content $runtimeFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($rt.pid) {
            $proc = Get-Process -Id ([int]$rt.pid) -ErrorAction SilentlyContinue
            if ($proc -and $proc.ProcessName -match "node") {
                exit 0
            }
        }
    } catch {
        # Ignore stale or unreadable runtime metadata and proceed to launch
    }
}

$nodeExe = (Get-Command node.exe -ErrorAction Stop).Source
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$stdoutLog = Join-Path $logDir "pet.out.log"
$stderrLog = Join-Path $logDir "pet.err.log"

Start-Process `
    -FilePath $nodeExe `
    -ArgumentList "`"$entry`"" `
    -WorkingDirectory $repoRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog | Out-Null
