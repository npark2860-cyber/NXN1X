[CmdletBinding()]
param(
    [string]$Game,
    [ValidateSet('', 'nvn', 'emulation')]
    [string]$GpuPath = '',
    [ValidateRange(0, 30)]
    [int]$Delay = 4
)

# dlssmap: runs NXN1X with the recorder on (NXN1X_DLSSMAP, log only), walks the player through a capture with sound cues,
# then gathers the logs and shader listings and writes the report (tools/dlssmap.py). docs/DLSSMAP.md has the details.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$exe = Get-Item -LiteralPath (Join-Path $repo 'build\release\bin\NXN1X.exe')
$archive = Join-Path $repo 'logs_dlssmap'
if (Get-Process -Name NXN1X -ErrorAction SilentlyContinue) {
    throw 'NXN1X가 이미 실행 중입니다. 종료한 뒤 다시 실행하세요. (기록과 로그가 이번 실행의 것이어야 합니다)'
}
if ($Game) { $Game = (Get-Item -LiteralPath $Game).FullName }

$now = Get-Date
$dir = Join-Path (Join-Path $archive $now.ToString('yyyy-MM-dd')) ($now.ToString('HHmmss_fff') + '_' + $PID)
[void][IO.Directory]::CreateDirectory($dir)
$trigger = Join-Path $dir 'capture.trigger'
$status = Join-Path $dir 'status.txt'
$env:NXN1X_DLSSMAP = '1'
$env:NXN1X_DLSSMAP_DIR = $dir
$env:NXN1X_DLSSMAP_TRIGGER = $trigger
if ($GpuPath) { $env:NXN1X_GPU_PATH = $GpuPath }

function Read-Status {
    try { $line = [IO.File]::ReadAllText($status) } catch { return $null }
    $fields = @{}
    foreach ($part in $line.Trim().Split(' ')) {
        $pair = $part.Split('=', 2)
        if ($pair.Count -eq 2) { $fields[$pair[0]] = $pair[1] }
    }
    if ($fields.ContainsKey('phase')) { return $fields }
    return $null
}
function Play-Cue([int]$Count, [int]$Milliseconds = 150) {
    for ($i = 0; $i -lt $Count; $i++) {
        try { [Console]::Beep(1200, $Milliseconds) } catch { return }
        if ($i + 1 -lt $Count) { Start-Sleep -Milliseconds 90 }
    }
}

$steps = @{
    'still'       = @{ Cue = 0; Text = '정지 장면 기록 중입니다. 조작하지 말고 그대로 두세요.' }
    'wait_rotate' = @{ Cue = 1; Text = '[삐 1번] 카메라만 천천히 돌리세요. 다음 소리가 날 때까지 계속 돌립니다. (캐릭터는 세워 둡니다)' }
    'wait_walk'   = @{ Cue = 2; Text = '[삐 2번] 카메라는 놓고 앞으로 걸으세요. 다음 소리가 날 때까지 계속 걷습니다.' }
    'wait_object' = @{ Cue = 3; Text = '[삐 3번] 멈춰 서서 카메라는 놓고 캐릭터만 움직이세요 (제자리 점프나 공격). 긴 소리가 날 때까지 계속합니다. 움직이는 적이나 물체가 보여도 됩니다.' }
    'drain'       = @{ Cue = 0; Text = '기록을 마무리하는 중입니다.' }
}

Write-Host ("dlssmap | NXN1X 빌드 {0:yyyy-MM-dd HH:mm:ss}" -f $exe.LastWriteTime)
Write-Host "기록 폴더: $dir"
Write-Host ''
Write-Host '순서: 살펴볼 장면(카메라를 돌릴 수 있는 플레이 화면)에서 멈춰 선 뒤 이 창에서 Enter를 누르고 게임으로 돌아갑니다.'
Write-Host "       $Delay 초 뒤 기록이 시작되고, 소리에 맞춰 1번 카메라 회전, 2번 걷기, 3번 캐릭터만 움직이기 순서이고, 소리 사이는 4~5초 이상, 전체는 20초쯤 걸립니다. 긴 소리가 나면 끝입니다."
Write-Host '       다른 장면에서 Enter를 다시 누르면 한 번 더 기록합니다 (최대 4번). 다 했으면 게임을 종료하세요.'
Write-Host ''
$launch = @{ FilePath = $exe.FullName; WorkingDirectory = $repo; PassThru = $true }
if ($Game) { $launch.ArgumentList = '"' + $Game + '"' }
$process = Start-Process @launch

$phase = ''
$sets = 0
$armAt = $null
$seen = $false
while (-not $process.HasExited) {
    $state = Read-Status
    if ($state) {
        if (-not $seen) {
            $seen = $true
            Write-Host '기록기가 켜졌습니다. 준비되면 Enter를 누르세요.'
        }
        if ($state['phase'] -ne $phase) {
            $manual = $state['auto'] -eq '0'
            if ($manual -and $steps.ContainsKey($state['phase'])) {
                $step = $steps[$state['phase']]
                Write-Host $step.Text
                Play-Cue $step.Cue
            }
            if ($state['phase'] -eq 'track' -and $phase -eq 'drain') {
                if ($manual) {
                    $sets++
                    Write-Host "[긴 소리] 기록 $sets 번 완료. 다른 장면에서 Enter를 누르면 더 기록하고, 다 했으면 게임을 종료하세요."
                    Play-Cue 1 700
                } else {
                    Write-Host '(자동 기록 한 세트가 끝났습니다)'
                }
            }
            $phase = $state['phase']
        }
    }
    if (-not [Console]::IsInputRedirected -and [Console]::KeyAvailable) {
        if ([Console]::ReadKey($true).Key -eq [ConsoleKey]::Enter) {
            if (-not $seen) {
                Write-Host '기록기가 아직 켜지지 않았습니다. 게임 화면이 나온 뒤에 누르세요.'
            } elseif ($phase -ne 'track' -or $armAt) {
                Write-Host '기록이 진행 중입니다. 끝난 뒤에 누르세요.'
            } else {
                $armAt = (Get-Date).AddSeconds($Delay)
                Write-Host "$Delay 초 뒤 시작합니다. 게임으로 돌아가 가만히 서 계세요."
            }
        }
    }
    if ($armAt -and (Get-Date) -ge $armAt) {
        [IO.File]::WriteAllBytes($trigger, [byte[]]@())
        $armAt = $null
    }
    Start-Sleep -Milliseconds 100
}

$portable = Join-Path $exe.DirectoryName 'user'
$logDir = if (Test-Path -LiteralPath $portable -PathType Container) { Join-Path $portable 'log' } else { Join-Path $env:APPDATA 'NXN1X\log' }
$since = $now.ToUniversalTime()
$appLog = Get-Item -LiteralPath (Join-Path $logDir 'nxn1x_log.txt') -ErrorAction SilentlyContinue
if ($appLog -and $appLog.LastWriteTimeUtc -ge $since) {
    Copy-Item -LiteralPath $appLog.FullName -Destination (Join-Path $dir 'nxn1x_log.txt')
}
$listings = @(Get-ChildItem -LiteralPath $logDir -File -Filter 'nvn2_ir_*.txt' -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTimeUtc -ge $since })
foreach ($listing in $listings) {
    Copy-Item -LiteralPath $listing.FullName -Destination (Join-Path $dir $listing.Name)
}

$trace = Join-Path $dir 'dlssmap.jsonl'
if (-not (Test-Path -LiteralPath $trace)) {
    Write-Host '기록 파일이 없습니다. 이 게임이 NVN 경로로 실행되지 않았을 수 있습니다 (로그의 "GPU path" 줄 확인).'
    Write-Host 'NVN 경로로 강제하려면 RUN_DLSSMAP.cmd -GpuPath nvn 으로 다시 실행하세요.'
    Write-Host "실행 폴더: $dir"
    exit 1
}
Write-Host ("기록 {0:N1} MB, 셰이더 목록 {1}개, 수동 기록 {2}번" -f ((Get-Item -LiteralPath $trace).Length / 1MB), $listings.Count, $sets)

$python = $null
$pythonArgs = @()
$py = Get-Command py.exe -ErrorAction SilentlyContinue
if ($py) {
    $python = $py.Source
    $pythonArgs = @('-3')
} elseif (Test-Path -LiteralPath 'C:\msys64\clangarm64\bin\python.exe') {
    $python = 'C:\msys64\clangarm64\bin\python.exe'
} else {
    foreach ($name in @('python3.exe', 'python.exe')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*\Microsoft\WindowsApps\*') {
            $python = $cmd.Source
            break
        }
    }
}
if (-not $python) {
    throw "분석에는 Python 3이 필요합니다. 기록은 남아 있습니다: $dir"
}
$env:PYTHONUTF8 = '1'
Write-Host '기록을 분석하는 중입니다. 1분쯤 걸립니다. 이 창을 닫지 마세요.'
& $python @pythonArgs (Join-Path $PSScriptRoot 'dlssmap.py') $dir --out $dir
$analysisExit = $LASTEXITCODE
$report = Join-Path $dir 'report.md'
if (Test-Path -LiteralPath $report) { Write-Host "보고서: $report" }
Write-Host "실행 폴더: $dir"
if ($analysisExit) { exit $analysisExit }
exit $process.ExitCode
