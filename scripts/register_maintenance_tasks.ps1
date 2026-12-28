# Registers two data jobs: a backup every Sunday at 12:30 and a search index refresh every day at 13:00.
# A run missed while the computer was off starts when it is next on.
$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$BackupScript = Join-Path $ProjectRoot 'scripts\backup_data.py'
$IndexScript = Join-Path $ProjectRoot 'scripts\refresh_search_index.py'

foreach ($RequiredPath in @($PythonPath, $BackupScript, $IndexScript)) {
    if (-not (Test-Path -LiteralPath $RequiredPath -PathType Leaf)) {
        throw "Required project file is missing: $RequiredPath"
    }
}

$Identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Principal = New-ScheduledTaskPrincipal -UserId $Identity -LogonType Interactive -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

$Tasks = @(
    @{
        Name = 'InvestAgents-Backup'
        Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At '12:30PM'
        Script = $BackupScript
        Arguments = '"{0}"' -f $BackupScript
        Description = 'Back up the vault and data folders into one encrypted file.'
    },
    @{
        Name = 'InvestAgents-SearchIndex'
        Trigger = New-ScheduledTaskTrigger -Daily -At '1:00PM'
        Script = $IndexScript
        Arguments = '"{0}"' -f $IndexScript
        Description = 'Add new and changed notes to the search index.'
    }
)

foreach ($Task in $Tasks) {
    $Existing = Get-ScheduledTask -TaskName $Task.Name -ErrorAction SilentlyContinue
    if ($Existing -and -not "$($Existing.Actions.Arguments)".Contains($Task.Script)) {
        throw "Task '$($Task.Name)' already exists with a different action; refusing to replace it."
    }
    $Action = New-ScheduledTaskAction -Execute $PythonPath -Argument $Task.Arguments -WorkingDirectory $ProjectRoot
    Register-ScheduledTask `
        -TaskName $Task.Name `
        -Action $Action `
        -Trigger $Task.Trigger `
        -Principal $Principal `
        -Settings $Settings `
        -Description $Task.Description `
        -Force | Select-Object TaskName, State
}
