; Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
; SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
;
; LoRA Forge Windows Installer (Inno Setup 6)
; Build via CI or locally:
;   iscc /DAppVersion=0.3.0 /DStageDir=path\to\staged /DOutDir=path\to\out installer\LoraForge.iss

#ifndef AppVersion
  #define AppVersion "0.3.0"
#endif
#ifndef StageDir
  #define StageDir "..\dist\win-x64"
#endif
#ifndef OutDir
  #define OutDir "..\dist"
#endif

[Setup]
AppId={{8E92C4A1-6D3B-4A7E-9B2C-1F84A3D9E512}
AppName=LoRA Forge
AppVersion={#AppVersion}
AppVerName=LoRA Forge {#AppVersion}
AppPublisher=Barrer Software
AppPublisherURL=https://github.com/ssfdre38/lora-forge
AppSupportURL=https://github.com/ssfdre38/lora-forge/issues
AppUpdatesURL=https://github.com/ssfdre38/lora-forge/releases
DefaultDirName={autopf}\LoRA Forge
DefaultGroupName=LoRA Forge
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir={#OutDir}
OutputBaseFilename=LoraForge-Setup-v{#AppVersion}-win-x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
ChangesAssociations=yes
UninstallDisplayIcon={app}\LoraForge.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Add lora-forge CLI & Web UI server to PATH"; GroupDescription: "System Integration:"
Name: "associateproj"; Description: "Associate .loraforge.json project files with LoRA Forge"; GroupDescription: "System Integration:"

[Files]
Source: "{#StageDir}\LoraForge.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\lora-forge.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\NOTICE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\COMMERCIAL_LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\RESELL_COMMERCIAL_LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\SECURITY.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\LoRA Forge"; Filename: "{app}\LoraForge.exe"; Comment: "LoRA Forge Diffusion Dataset & Training Studio"
Name: "{group}\LoRA Forge Web UI (Headless Server)"; Filename: "{app}\lora-forge.exe"; Parameters: "serve --host 127.0.0.1 --port 7865 --open"; Comment: "Launch LoRA Forge browser studio & REST/SSE API"
Name: "{group}\Uninstall LoRA Forge"; Filename: "{uninstallexe}"
Name: "{autodesktop}\LoRA Forge"; Filename: "{app}\LoraForge.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.loraforge.json"; ValueType: string; ValueName: ""; ValueData: "LoraForge.Project"; Flags: uninsdeletevalue; Tasks: associateproj
Root: HKA; Subkey: "Software\Classes\LoraForge.Project"; ValueType: string; ValueName: ""; ValueData: "LoRA Forge Project Profile"; Flags: uninsdeletekey; Tasks: associateproj
Root: HKA; Subkey: "Software\Classes\LoraForge.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\LoraForge.exe,0"; Tasks: associateproj
Root: HKA; Subkey: "Software\Classes\LoraForge.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\LoraForge.exe"" ""%1"""; Tasks: associateproj

[Run]
Filename: "{app}\LoraForge.exe"; Description: "Launch LoRA Forge Studio"; Flags: nowait postinstall skipifsilent

[Code]
procedure EnvAddPath(PathToAdd: string);
var
  RootKey: Integer;
  SubKey, Paths: string;
begin
  if IsAdminInstallMode then
  begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end
  else
  begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;

  if not RegQueryStringValue(RootKey, SubKey, 'Path', Paths) then
    Paths := '';

  if Pos(';' + Uppercase(PathToAdd) + ';', ';' + Uppercase(Paths) + ';') > 0 then
    Exit;

  if (Length(Paths) > 0) and (Paths[Length(Paths)] <> ';') then
    Paths := Paths + ';';
  Paths := Paths + PathToAdd;
  RegWriteExpandStringValue(RootKey, SubKey, 'Path', Paths);
end;

procedure EnvRemovePath(PathToRemove: string);
var
  RootKey: Integer;
  SubKey, Paths, UpperPath, UpperTarget: string;
  P: Integer;
begin
  if IsAdminInstallMode then
  begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end
  else
  begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;

  if not RegQueryStringValue(RootKey, SubKey, 'Path', Paths) then
    Exit;

  UpperPath := ';' + Uppercase(Paths) + ';';
  UpperTarget := ';' + Uppercase(PathToRemove) + ';';
  P := Pos(UpperTarget, UpperPath);
  if P = 0 then
    Exit;

  Delete(Paths, P, Length(PathToRemove) + 1);
  if (Length(Paths) > 0) and (Paths[Length(Paths)] = ';') then
    Delete(Paths, Length(Paths), 1);
  if (Length(Paths) > 0) and (Paths[1] = ';') then
    Delete(Paths, 1, 1);

  RegWriteExpandStringValue(RootKey, SubKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    EnvAddPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    EnvRemovePath(ExpandConstant('{app}'));
end;
