#Requires -Version 5.1
<#
  Remiqora Video - agrandit le page file Windows pour MiniMax H3 (et les autres gros modeles).

  Regle un page file fixe pour que RAM + page file atteignent environ -TotalGB Go
  (100 Go par defaut). Sur un PC de 32 Go de RAM : page file de 70 Go (71 680 Mo),
  sur le disque fixe qui a le plus d'espace libre.

  Redemarrage de Windows obligatoire pour que le nouveau page file soit actif.

  Utilisation : double-cliquer sur set_pagefile.bat (il demande les droits administrateur).
  Options : -TotalGB 100 | -PageFileGB 70 | -Drive H: | -Revert | -DryRun
#>
param(
    [int]$TotalGB = 100,
    [int]$PageFileGB = 0,
    [string]$Drive = '',
    [switch]$Revert,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$mm = 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management'
$backup = Join-Path $env:TEMP 'remiqora_pagefile_backup.txt'
$log = Join-Path $env:TEMP 'remiqora_pagefile.log'
$utf8 = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = $utf8

function Write-Log([string]$line) {
    try { Add-Content -LiteralPath $log -Value ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $line) -Encoding UTF8 } catch { }
}

function Fail([string]$msg) {
    Write-Host ''
    Write-Host ("ERREUR : " + $msg) -ForegroundColor Red
    Write-Log ("ERREUR: " + $msg)
    exit 1
}

function Ask-Reboot([string]$title) {
    Write-Host ''
    Write-Host $title -ForegroundColor Yellow
    Write-Host "Redemarre Windows pour que le nouveau page file soit pris en compte."
    $ans = Read-Host "Redemarrer Windows maintenant ? [O/N]"
    if ($ans -match '^(o|oui|y|yes)$') {
        Write-Log 'Redemarrage demande par l utilisateur'
        Restart-Computer -Force
    } else {
        Write-Host "Pas de redemarrage maintenant : pense a redemarrer Windows avant de lancer MiniMax H3 final."
    }
}

# --- Droits administrateur (sauf DryRun, qui ne change rien) ---
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin -and -not $DryRun) {
    Write-Host ''
    Write-Host "Ce script a besoin des droits administrateur (il modifie le page file Windows)." -ForegroundColor Yellow
    Write-Host "Double-clique sur set_pagefile.bat : il demandera l'autorisation Windows (UAC)."
    exit 1
}

# --- Retour arriere : remet l'ancienne valeur sauvegardee ---
if ($Revert) {
    if (-not (Test-Path -LiteralPath $backup)) { Fail "Aucune sauvegarde trouvee ($backup)." }
    $old = @(Get-Content -LiteralPath $backup -Encoding UTF8 | Where-Object { $_.Trim() })
    if ($old.Count -eq 0) { Fail "La sauvegarde est vide ($backup)." }
    Write-Host ("Ancienne valeur du page file : " + ($old -join ' | '))
    if ($DryRun) {
        Write-Host ("[DryRun] PagingFiles serait remis a : " + ($old -join ' | '))
        exit 0
    }
    $cs = Get-CimInstance Win32_ComputerSystem
    if ($cs.AutomaticManagedPagefile) { Set-CimInstance -InputObject $cs -Property @{ AutomaticManagedPagefile = $false } }
    Set-ItemProperty -Path $mm -Name PagingFiles -Value ([string[]]$old)
    Write-Log ("Revert: " + ($old -join ' | '))
    Write-Host ("Page file remis a la valeur d'avant : " + ($old -join ' | ')) -ForegroundColor Green
    Ask-Reboot "Valeur restauree."
    exit 0
}

# --- RAM et taille du page file ---
$os = Get-CimInstance Win32_OperatingSystem
$ramGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
$autoSize = $PageFileGB -le 0
if ($PageFileGB -le 0) {
    $need = $TotalGB - $ramGB
    if ($need -lt 8) { $need = 8 }
    $PageFileGB = [int]([math]::Ceiling($need / 5.0) * 5)
}
if ($PageFileGB -lt 8 -or $PageFileGB -gt 2048) { Fail "Taille de page file invalide : $PageFileGB Go (attendu : 8 a 2048 Go)." }
$mb = [int]($PageFileGB * 1024)
$needBytes = [int64]$mb * 1MB + 5GB

Write-Host ("RAM : $ramGB Go")
if ($autoSize) { Write-Host ("Objectif : RAM + page file = environ $TotalGB Go -> page file de $PageFileGB Go ($mb Mo), taille fixe") } else { Write-Host ("Page file impose : $PageFileGB Go ($mb Mo), taille fixe") }

# --- Disque : celui qui a le plus d'espace libre, sauf -Drive ---
$all = @(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Sort-Object FreeSpace -Descending)
if (-not $Drive) {
    $pick = $all | Where-Object { $_.FreeSpace -ge $needBytes } | Select-Object -First 1
    if (-not $pick) { Fail "Aucun disque fixe n'a assez d'espace libre pour $PageFileGB Go de page file (il faut environ $($PageFileGB + 5) Go libres)." }
    $Drive = $pick.DeviceID
} else {
    if ($Drive -match '^([A-Za-z]):?\\?$') { $Drive = $Matches[1].ToUpper() + ':' } else { Fail "Disque invalide : $Drive (exemple : H:)." }
    $pick = $all | Where-Object { $_.DeviceID -eq $Drive } | Select-Object -First 1
    if (-not $pick) { Fail "Disque $Drive introuvable." }
    if ($pick.FreeSpace -lt $needBytes) {
        $free = [math]::Round($pick.FreeSpace / 1GB, 1)
        Fail "Pas assez d'espace libre sur $Drive ($free Go libres ; il faut environ $($PageFileGB + 5) Go)."
    }
}
$freeGB = [math]::Round($pick.FreeSpace / 1GB, 1)
$path = "$Drive\pagefile.sys"
$value = "$path $mb $mb"

# --- Etat actuel ---
$old = @((Get-ItemProperty -Path $mm -Name PagingFiles).PagingFiles)
$used = @(Get-CimInstance Win32_PageFileUsage)
Write-Host ("Page file actuel (registre) : " + ($old -join ' | '))
foreach ($u in $used) { Write-Host ("  actif : $($u.Name) - $($u.AllocatedBaseSize) Mo (utilise $($u.CurrentUsage) Mo)") }

Write-Host ("Nouveau page file : $path - $mb Mo, fixe (disque $Drive, $freeGB Go libres)")

if ($DryRun) {
    Write-Host '[DryRun] Rien n''a ete modifie.'
    exit 0
}

# --- Sauvegarde de l'ancienne valeur (une seule fois) puis reglage ---
if (-not (Test-Path -LiteralPath $backup)) {
    Set-Content -LiteralPath $backup -Value (($old | Where-Object { $_ }) -join "`n") -Encoding UTF8
    Write-Log ("Sauvegarde: " + ($old -join ' | ') + " -> " + $backup)
}
$cs = Get-CimInstance Win32_ComputerSystem
if ($cs.AutomaticManagedPagefile) {
    Set-CimInstance -InputObject $cs -Property @{ AutomaticManagedPagefile = $false }
    Write-Log 'Gestion automatique du page file desactivee'
}
Set-ItemProperty -Path $mm -Name PagingFiles -Value ([string[]]@($value))
$check = @((Get-ItemProperty -Path $mm -Name PagingFiles).PagingFiles)
if (($check -join '|') -ne $value) { Fail "Ecriture du registre non verifiee (lu : $($check -join ' | '))." }
Write-Log ("PagingFiles: " + ($old -join ' | ') + " -> " + $value)

Write-Host ''
Write-Host ("Page file regle : $path, $mb Mo ($PageFileGB Go).") -ForegroundColor Green
Write-Host ("Memoire totale apres redemarrage : environ $([math]::Round($ramGB + $PageFileGB, 0)) Go (RAM + page file).")
Write-Host "L'ancien page file d'un autre disque, s'il y en a un, sera supprime par Windows au redemarrage."
Ask-Reboot "Il reste une etape : redemarrer Windows pour appliquer le nouveau page file."
exit 0
