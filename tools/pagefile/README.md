# Page file pour MiniMax H3 (outil Windows)

Cet outil agrandit le **page file Windows** (la mémoire virtuelle sur disque) pour que
RAM + page file atteignent environ **100 Go**. Sur un PC de 32 Go de RAM, il règle un
page file fixe de **70 Go** (71 680 Mo) : le contrôle mémoire de Remiqora Video
(« Not enough memory (RAM + page file) for MiniMax H3: 41.6 GB needed ») ne bloque plus,
et MiniMax H3 en qualité finale peut se charger.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `set_pagefile.bat` | Lanceur : double-clique dessus. Il demande les droits administrateur (UAC) puis lance le script. |
| `set_pagefile.ps1` | Le script PowerShell : calcule la taille, choisit le disque, écrit le réglage Windows. |
| `README.md` | Ce mode d'emploi. |

## Utilisation

1. Double-clique sur **`set_pagefile.bat`**.
2. Windows demande l'autorisation (Contrôle de compte d'utilisateur) : clique sur **Oui**.
   Le script a besoin des droits administrateur pour modifier un réglage système.
3. Lis le résumé affiché : RAM, taille du page file, disque choisi.
4. À la question « Redémarrer Windows maintenant ? [O/N] » :
   - réponds `O` pour redémarrer tout de suite ;
   - ou `N` pour redémarrer plus tard.
5. **Redémarre Windows : c'est obligatoire pour que le nouveau page file soit actif.**
   Sans redémarrage, l'application voit encore l'ancienne taille.

## Après le redémarrage

- Vérifie le page file actif dans PowerShell :

      Get-CimInstance Win32_PageFileUsage | Select-Object Name, AllocatedBaseSize

  Tu dois voir `H:\pagefile.sys` avec `71680` Mo (selon le disque choisi).
- Dans l'application, le panneau mémoire de l'en-tête (ou « Settings » → « General »)
  doit montrer une limite d'environ 101 Go (RAM + page file).
- L'ancien page file d'un autre disque (ici `I:` avec 40 Go) est supprimé par Windows
  au redémarrage : environ 40 Go sont libérés sur ce disque.
- Relance MiniMax H3 en qualité finale.

## Options

Le lanceur transmet les options au script. Exemples (dans une invite de commandes,
dans ce dossier) :

    set_pagefile.bat -TotalGB 120
    set_pagefile.bat -PageFileGB 80
    set_pagefile.bat -Drive H:
    set_pagefile.bat -DryRun
    set_pagefile.bat -Revert

- `-TotalGB 100` : total visé RAM + page file, en Go (100 par défaut). La taille du
  page file est arrondie au multiple de 5 Go supérieur (32 Go de RAM → 70 Go).
- `-PageFileGB 70` : impose la taille du page file en Go.
- `-Drive H:` : impose le disque (par défaut : le disque fixe avec le plus d'espace libre).
- `-DryRun` : affiche ce que ferait le script, sans rien modifier (pas besoin
  d'administrateur).
- `-Revert` : remet l'ancienne valeur du page file, enregistrée lors du premier lancement.

## Retour arrière

- `set_pagefile.bat -Revert`, puis redémarre Windows ; ou
- Panneau de configuration → Système → Paramètres système avancés → onglet Avancé →
  Performances → Paramètres → Mémoire virtuelle : remets l'ancienne valeur, puis redémarre.

La sauvegarde de l'ancienne valeur est dans `%TEMP%\remiqora_pagefile_backup.txt` et le
journal dans `%TEMP%\remiqora_pagefile.log`.

## Remarques

- Il faut environ 75 Go libres sur le disque choisi (taille du page file + marge de
  5 Go). Le script refuse s'il n'y a pas assez de place.
- Le page file est en taille fixe (minimum = maximum) : Windows ne le redimensionne plus
  tout seul. Le script désactive aussi la gestion automatique si elle était activée.
- L'écriture dans le page file se fait sur le SSD. Un page file de 70 Go peut être
  beaucoup sollicité par MiniMax H3 final : c'est le prix pour que le modèle tienne en
  mémoire.
- L'application Remiqora Video ne modifie jamais le page file elle-même : ce réglage
  appartient au propriétaire du PC. Cet outil le fait pour toi, à la demande.

## English (short)

Run `set_pagefile.bat` (accept the UAC prompt). It sets a fixed 70 GB page file on the
fixed disk with the most free space so RAM + page file reach about 100 GB (32 GB RAM
PC). **Reboot Windows** to apply, then start MiniMax H3 final again. Options:
`-TotalGB <GB>`, `-PageFileGB <GB>`, `-Drive H:`, `-DryRun`, `-Revert`. Log and backup
of the old value: `%TEMP%\remiqora_pagefile.log` and
`%TEMP%\remiqora_pagefile_backup.txt`.
