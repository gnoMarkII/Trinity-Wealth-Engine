# Saves the passphrase for cloud backups, encrypted by Windows for this user on this computer.
# Keep a copy of the passphrase somewhere else: without it the cloud backups cannot be opened.
$ErrorActionPreference = 'Stop'

function ConvertTo-PlainText([securestring]$Value) {
    (New-Object System.Net.NetworkCredential('', $Value)).Password
}

$First = Read-Host 'New backup passphrase (at least 14 characters)' -AsSecureString
$Second = Read-Host 'Type it again' -AsSecureString
$Plain = ConvertTo-PlainText $First
if ($Plain.Length -lt 14) { throw 'The passphrase must have at least 14 characters. Nothing was saved.' }
if ($Plain -cne (ConvertTo-PlainText $Second)) { throw 'The two entries differ. Nothing was saved.' }

$Target = Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..')).Path 'data\backup_passphrase.dpapi'
ConvertFrom-SecureString $First | Set-Content -LiteralPath $Target -Encoding ascii
Write-Host 'Saved. Now keep a copy of the passphrase outside this computer.'
