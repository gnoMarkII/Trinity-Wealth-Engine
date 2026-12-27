[CmdletBinding()]
param(
    [string]$TaskName = 'InvestAgents-StockArena'
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
# pythonw opens no window; one would pop up twice an hour otherwise.
$PythonPath = Join-Path $ProjectRoot '.venv\Scripts\pythonw.exe'
$ArenaScript = Join-Path $ProjectRoot 'scripts\run_arena.py'

foreach ($RequiredPath in @($PythonPath, $ArenaScript, (Join-Path $ProjectRoot '.env'))) {
    if (-not (Test-Path -LiteralPath $RequiredPath -PathType Leaf)) {
        throw "Required project file is missing: $RequiredPath"
    }
}

$ExistingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($ExistingTask) {
    $Actions = @($ExistingTask.Actions)
    $ExpectedArguments = '"{0}"' -f $ArenaScript
    if ($Actions.Count -ne 1 -or
        $Actions[0].Execute -ine $PythonPath -or
        $Actions[0].Arguments -ine $ExpectedArguments) {
        throw "Task '$TaskName' already exists with a different action; refusing to replace it."
    }
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonPath `
    -Argument ('"{0}"' -f $ArenaScript) `
    -WorkingDirectory $ProjectRoot

# Every half hour. The script itself knows what is due, so the exact time does not matter.
$Trigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date).Date `
    -RepetitionInterval (New-TimeSpan -Minutes 30)

$Identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Principal = New-ScheduledTaskPrincipal `
    -UserId $Identity `
    -LogonType Interactive `
    -RunLevel Limited

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 25) `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

$RegisteredTask = Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Principal $Principal `
    -Settings $Settings `
    -Description 'Book finished sessions and open monthly rounds of the simulated stock league.' `
    -Force

[pscustomobject]@{
    TaskName = $RegisteredTask.TaskName
    TaskPath = $RegisteredTask.TaskPath
    State = $RegisteredTask.State
    RunAs = $Identity
    LogonType = 'Interactive; runs while this user is logged on'
    LocalSchedule = 'Every 30 minutes'
    WorkingDirectory = $ProjectRoot
    Action = ('{0} "{1}"' -f $PythonPath, $ArenaScript)
} | Format-List
