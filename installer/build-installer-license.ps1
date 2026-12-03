# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
#
# Assembles installer\INSTALLER_LICENSE.txt for Inno Setup (LoraForge.iss) from
# the three authoritative root license documents (COMMERCIAL_LICENSE.md,
# RESELL_COMMERCIAL_LICENSE.md, and verbatim GNU AGPLv3 LICENSE) so the Windows
# installer license screen always presents all 3 licenses in sync.

param(
  [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$OutFile = (Join-Path $PSScriptRoot "INSTALLER_LICENSE.txt")
)

$ErrorActionPreference = "Stop"

function Read-NormalizedText([string]$Path) {
  if (-not (Test-Path $Path)) {
    throw "Required license source file not found: $Path"
  }
  $raw = [System.IO.File]::ReadAllText($Path, [System.Text.UTF8Encoding]::new($false))
  $raw = $raw -replace "`r`n", "`n" -replace "`r", "`n"
  return $raw.TrimEnd("`n")
}

$commercialText = Read-NormalizedText (Join-Path $RepoRoot "COMMERCIAL_LICENSE.md")
$resellText     = Read-NormalizedText (Join-Path $RepoRoot "RESELL_COMMERCIAL_LICENSE.md")
$agplText       = Read-NormalizedText (Join-Path $RepoRoot "LICENSE")

$preamble = @"
==============================================================================
LoRA Forge - MULTI-LICENSING AGREEMENT (3 LICENSES)
Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
==============================================================================

LoRA Forge is multi-licensed under THREE licenses. Depending on how you use,
embed, host, or redistribute this software, one of the following applies:

  1. GNU AFFERO GENERAL PUBLIC LICENSE v3.0 (AGPLv3) - FREE / OPEN SOURCE
     Free for personal, academic, research, and AGPLv3-compliant open-source
     use (including full Section 13 network-interaction source disclosure).
     Full verbatim text: Section 3 below (installed as: LICENSE).

  2. COMMERCIAL LICENSE - PROPRIETARY / ENTERPRISE / HOSTED SAAS
     Required for closed-source embedding (LoraForge.Core / LoraForge.App),
     proprietary SaaS / hosted APIs, or enterprise deployment without AGPLv3
     source disclosure.
     Full text: Section 1 below (installed as: COMMERCIAL_LICENSE.md).

  3. RESELL, MARKETPLACE & OEM COMMERCIAL LICENSE
     Required for commercial redistribution, paid or metered AI agent skill
     marketplaces, white-label multi-tenant platforms, or OEM bundles.
     Full text: Section 2 below (installed as: RESELL_COMMERCIAL_LICENSE.md).

YOUR OUTPUTS ARE 100% YOURS (ZERO COPYLEFT ON YOUR WEIGHTS):
Datasets you organize, captions (.txt / metadata.jsonl) you generate or clean,
and trained LoRA weights (.safetensors) produced by running LoRA Forge belong
100% to you under whatever license you choose - even under GNU AGPLv3.

Commercial & Resell Licensing: ssfdre38@gmail.com
Official Repository          : https://github.com/ssfdre38/lora-forge

By accepting this agreement and installing LoRA Forge without a separate
countersigned Commercial or Resell Commercial License from Barrer Software,
you accept and agree to comply with the GNU Affero General Public License
v3.0 (AGPLv3) set forth in Section 3 below. All three license documents
(LICENSE, COMMERCIAL_LICENSE.md, RESELL_COMMERCIAL_LICENSE.md) plus NOTICE
are also installed in the application directory.

==============================================================================
SECTION 1 - COMMERCIAL LICENSE (COMMERCIAL_LICENSE.md)
==============================================================================

$commercialText

==============================================================================
SECTION 2 - RESELL, MARKETPLACE & OEM COMMERCIAL LICENSE
            (RESELL_COMMERCIAL_LICENSE.md)
==============================================================================

$resellText

==============================================================================
SECTION 3 - GNU AFFERO GENERAL PUBLIC LICENSE v3.0 (LICENSE - VERBATIM)
==============================================================================

$agplText
"@

# Normalize to Windows CRLF and write UTF-8 WITH BOM so Inno Setup 6 RichEdit
# renders Unicode characters cleanly across all Windows system locales.
$crlf = ($preamble -replace "`r`n", "`n" -replace "`r", "`n") -replace "`n", "`r`n"
$crlf = $crlf + "`r`n"
$utf8Bom = New-Object System.Text.UTF8Encoding($true)
[System.IO.File]::WriteAllText($OutFile, $crlf, $utf8Bom)

Write-Host "[LoRA Forge] Generated 3-license installer agreement: $OutFile ($($crlf.Length) chars)"
