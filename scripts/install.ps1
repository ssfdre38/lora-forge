# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
#
# LoRA Forge Windows x64 1-Line Installer (WPF Workbench + CLI + Headless Web UI)
# Usage:
#   irm https://raw.githubusercontent.com/ssfdre38/lora-forge/main/scripts/install.ps1 | iex
#   .\install.ps1 -Version v0.3.0

param(
  [string]$Version = "latest",
  [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\LoRA Forge"),
  [switch]$NoPath,
  [switch]$NoShortcuts,
  [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$Repo = "ssfdre38/lora-forge"

function Remove-FromUserPath([string]$Dir) {
  $cur = [Environment]::GetEnvironmentVariable("Path", "User")
  if ([string]::IsNullOrWhiteSpace($cur)) { return }
  $parts = $cur.Split(';', [StringSplitOptions]::RemoveEmptyEntries) | Where-Object {
    $_.TrimEnd('\') -ine $Dir.TrimEnd('\')
  }
  [Environment]::SetEnvironmentVariable("Path", ($parts -join ';'), "User")
}

function Add-ToUserPath([string]$Dir) {
  $cur = [Environment]::GetEnvironmentVariable("Path", "User")
  $parts = if ([string]::IsNullOrWhiteSpace($cur)) { @() } else { $cur.Split(';', [StringSplitOptions]::RemoveEmptyEntries) }
  if ($parts | Where-Object { $_.TrimEnd('\') -ieq $Dir.TrimEnd('\') }) { return }
  [Environment]::SetEnvironmentVariable("Path", (($parts + $Dir) -join ';'), "User")
}

$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\LoRA Forge"

if ($Uninstall) {
  Write-Host "[LoRA Forge] Uninstalling from $InstallDir..."
  Remove-FromUserPath $InstallDir
  if (Test-Path $StartMenuDir) { Remove-Item $StartMenuDir -Recurse -Force }
  if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
  Write-Host "[LoRA Forge] Uninstalled cleanly (cached venvs under %LOCALAPPDATA%\LoraForge were preserved)."
  exit 0
}

if ($Version -eq "latest") {
  Write-Host "[LoRA Forge] Resolving latest GitHub release..."
  $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "LoRA-Forge-Installer" }
  $Version = $rel.tag_name
  if ([string]::IsNullOrWhiteSpace($Version)) {
    throw "Could not determine latest release tag. Pass -Version v0.3.0 explicitly."
  }
}

$Asset = "LoraForge-$Version-win-x64.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("loraforge_install_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $ZipPath = Join-Path $TmpDir $Asset
  $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

  Write-Host "[LoRA Forge] Downloading $Asset and SHA256SUMS.txt..."
  Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ZipPath -UseBasicParsing
  Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing

  Write-Host "[LoRA Forge] Verifying SHA-256 checksum..."
  $expectedLine = (Get-Content $SumsPath) | Where-Object { $_ -match "\s+$([Regex]::Escape($Asset))$" } | Select-Object -First 1
  if (-not $expectedLine) { throw "Checksum entry for $Asset not found in SHA256SUMS.txt." }
  $expectedHash = ($expectedLine.Trim() -split '\s+')[0].ToLowerInvariant()
  $actualHash = (Get-FileHash $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actualHash -ne $expectedHash) {
    throw "SHA-256 mismatch for $Asset! Expected $expectedHash, got $actualHash."
  }

  Write-Host "[LoRA Forge] Installing into $InstallDir..."
  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force

  if (-not $NoPath) {
    Add-ToUserPath $InstallDir
  }

  if (-not $NoShortcuts) {
    New-Item -ItemType Directory -Path $StartMenuDir -Force | Out-Null
    $wsh = New-Object -ComObject WScript.Shell

    $sc1 = $wsh.CreateShortcut((Join-Path $StartMenuDir "LoRA Forge.lnk"))
    $sc1.TargetPath = Join-Path $InstallDir "LoraForge.exe"
    $sc1.WorkingDirectory = $InstallDir
    $sc1.Description = "LoRA Forge Diffusion Dataset & Training Studio"
    $sc1.Save()

    $sc2 = $wsh.CreateShortcut((Join-Path $StartMenuDir "LoRA Forge Web UI (Headless Server).lnk"))
    $sc2.TargetPath = Join-Path $InstallDir "lora-forge.exe"
    $sc2.Arguments = "serve --host 127.0.0.1 --port 7865 --open"
    $sc2.WorkingDirectory = $InstallDir
    $sc2.Description = "Launch LoRA Forge browser studio & REST/SSE API"
    $sc2.Save()
  }

  Write-Host ""
  & (Join-Path $InstallDir "lora-forge.exe") --version
  Write-Host ""
  Write-Host "Installed! Launch 'LoRA Forge' from the Start Menu, or open a new terminal and run:"
  Write-Host "  lora-forge serve --open      # Headless Web UI + REST/SSE API at http://127.0.0.1:7865/"
}
finally {
  Remove-Item $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
