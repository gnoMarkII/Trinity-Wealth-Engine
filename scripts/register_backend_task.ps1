# Registers the web app's backend, which also serves the web pages, to start when this user signs in.
# Stop it until the next sign-in:  Stop-ScheduledTask InvestAgents-Backend
# Start it again:                  Start-ScheduledTask InvestAgents-Backend
[CmdletBinding()]
param(
    [string]$TaskName = 'InvestAgents-Backend'
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonPath = Join-Path $ProjectRoot '.venv\Scripts\pythonw.exe'
$BackendScript = Join-Path $ProjectRoot 'scripts\run_backend.py'
$WebPage = Join-Path $ProjectRoot 'web\dist\index.html'

foreach ($RequiredPath in @($PythonPath, $BackendScript, $WebPage, (Join-Path $ProjectRoot '.env'))) {
    if (-not (Test-Path -LiteralPath $RequiredPath -PathType Leaf)) {
        throw "Required project file is missing: $RequiredPath"
    }
}

$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($Existing -and -not "$($Existing.Actions.Arguments)".Contains($BackendScript)) {
    throw "Task '$TaskName' already exists with a different action; refusing to replace it."
}

$Identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Task = @{
    TaskName = $TaskName
    Description = 'Run the web app at http://localhost:8000 while this user is signed in.'
    Action = New-ScheduledTaskAction -Execute $PythonPath -Argument ('"{0}"' -f $BackendScript) -WorkingDirectory $ProjectRoot
    Trigger = New-ScheduledTaskTrigger -AtLogOn -User $Identity
    Principal = New-ScheduledTaskPrincipal -UserId $Identity -LogonType Interactive -RunLevel Limited
    # No time limit, and normal priority: a scheduled task otherwise runs below everything else.
    Settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -Priority 5 -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
}
Register-ScheduledTask @Task -Force | Select-Object TaskName, State
