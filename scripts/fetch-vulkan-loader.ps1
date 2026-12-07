<#
.SYNOPSIS
  Fetch the pinned LunarG Vulkan loader (vulkan-1.dll, x64) into crates/app/binaries/vulkan/.

.DESCRIPTION
  whisper.cpp's ggml-vulkan is linked into aks-app.exe / cli.exe, so they import vulkan-1.dll.
  A PC without a Vulkan runtime (no GPU driver that ships one) would fail to start the exe, so
  the Windows installer ships the loader next to it (crates/app/tauri.vulkan.conf.json). With
  the loader present but no driver (ICD), ggml_backend_vk_reg() catches the init error and
  whisper falls back to the CPU.

  Source: the "Vulkan Runtime Components" zip of the pinned LunarG SDK release, which holds
  x64/vulkan-1.dll and VulkanRT-License.txt (Apache-2.0 + MIT; Khronos/LunarG/Valve).
  The folder is gitignored (crates/app/binaries/). Both the zip and the dll are sha256-checked.

  Usage: pwsh scripts/fetch-vulkan-loader.ps1 [-Dest <dir>]
#>
param(
  [string]$Dest = ""
)
$ErrorActionPreference = "Stop"

$Version = "1.4.309.0"
$ZipUrl = "https://sdk.lunarg.com/sdk/download/$Version/windows/vulkan-runtime-components.zip?Human=true"
$ZipSha256 = "7d969f4d7b44e387667d3148f61559497c22d50cbe3d50adc9e5409afbce2df1"
$DllSha256 = "6f6b53f86d2be29c77fdcd69e8aa2034bb90fd116b0b9dc403cf091835a88d70"

$Root = Split-Path -Parent $PSScriptRoot
if (-not $Dest) { $Dest = Join-Path $Root "crates/app/binaries/vulkan" }

function Get-Sha256([string]$Path) {
  (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

$DestDll = Join-Path $Dest "vulkan-1.dll"
if ((Test-Path $DestDll) -and (Get-Sha256 $DestDll) -eq $DllSha256 -and (Test-Path (Join-Path $Dest "LICENSE.txt"))) {
  Write-Host "vulkan-1.dll $Version already present at $Dest"
  return
}

$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("aks-vulkan-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $Tmp | Out-Null
try {
  $Zip = Join-Path $Tmp "rt.zip"
  Write-Host "downloading Vulkan runtime components $Version"
  Invoke-WebRequest -Uri $ZipUrl -OutFile $Zip -UseBasicParsing
  $actual = Get-Sha256 $Zip
  if ($actual -ne $ZipSha256) { throw "sha256 mismatch for the runtime zip: expected $ZipSha256, got $actual" }

  Expand-Archive -LiteralPath $Zip -DestinationPath (Join-Path $Tmp "x")
  $Dir = Join-Path $Tmp "x/VulkanRT-$Version-Components"
  $Dll = Join-Path $Dir "x64/vulkan-1.dll"
  $actual = Get-Sha256 $Dll
  if ($actual -ne $DllSha256) { throw "sha256 mismatch for vulkan-1.dll: expected $DllSha256, got $actual" }

  New-Item -ItemType Directory -Force -Path $Dest | Out-Null
  Copy-Item -LiteralPath $Dll -Destination $DestDll -Force
  Copy-Item -LiteralPath (Join-Path $Dir "VulkanRT-License.txt") -Destination (Join-Path $Dest "LICENSE.txt") -Force
  Write-Host "vulkan-1.dll $Version -> $Dest"
} finally {
  Remove-Item -Recurse -Force -LiteralPath $Tmp -ErrorAction SilentlyContinue
}
