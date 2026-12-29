# Repository-only helpers for Run-DlssMap and Run-DrawDiff.
function Get-Nxn1xTraceExecutable([string]$Repo) {
    Get-Item -LiteralPath (Join-Path $Repo 'build\release\bin\NXN1X.exe')
}

function Start-Nxn1xTraceProcess([IO.FileInfo]$Executable, [string]$Repo, [string]$Game) {
    $launch = @{ FilePath = $Executable.FullName; WorkingDirectory = $Repo; PassThru = $true }
    if ($Game) { $launch.ArgumentList = '"' + $Game + '"' }
    Start-Process @launch
}

# Return the log directory so DLSS Map can also archive the shader listings.
function Copy-Nxn1xTraceLog([IO.FileInfo]$Executable, [datetime]$SinceUtc, [string]$Destination) {
    $portable = Join-Path $Executable.DirectoryName 'user'
    $logDir = if (Test-Path -LiteralPath $portable -PathType Container) {
        Join-Path $portable 'log'
    } else {
        Join-Path $env:APPDATA 'NXN1X\log'
    }
    $appLog = Get-Item -LiteralPath (Join-Path $logDir 'nxn1x_log.txt') -ErrorAction SilentlyContinue
    if ($appLog -and $appLog.LastWriteTimeUtc -ge $SinceUtc) {
        Copy-Item -LiteralPath $appLog.FullName -Destination (Join-Path $Destination $appLog.Name)
    }
    return $logDir
}

function Find-Nxn1xTracePython {
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($py) { return @{ Path = $py.Source; Arguments = @('-3') } }

    $msys = 'C:\msys64\clangarm64\bin\python.exe'
    if (Test-Path -LiteralPath $msys) { return @{ Path = $msys; Arguments = @() } }

    foreach ($name in @('python3.exe', 'python.exe')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*\Microsoft\WindowsApps\*') {
            return @{ Path = $cmd.Source; Arguments = @() }
        }
    }
}
