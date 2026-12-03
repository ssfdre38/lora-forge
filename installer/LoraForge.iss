; Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
; SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-LoraForge-Commercial
;
; LoRA Forge Windows Installer (Inno Setup 6)
; Build via CI or locally:
;   iscc /DAppVersion=0.4.2 /DStageDir=path\to\staged /DOutDir=path\to\out installer\LoraForge.iss

#ifndef AppVersion
  #define AppVersion "0.4.2"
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
SetupIconFile=..\assets\lora-forge.ico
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
Name: "{group}\LoRA Forge Web UI (Headless Server)"; Filename: "{app}\lora-forge.exe"; Parameters: "serve --open"; Comment: "Launch LoRA Forge browser studio & REST/SSE API (uses saved server.json IP/port)"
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
var
  ServerPage: TInputQueryWizardPage;

function IsLoopbackHost(const Host: string): Boolean;
var
  H: string;
begin
  H := Lowercase(Trim(Host));
  Result := (H = '') or (H = '127.0.0.1') or (H = 'localhost') or (H = '::1') or (H = '[::1]');
end;

function JsonEscape(const S: string): string;
begin
  Result := S;
  StringChangeEx(Result, '\', '\\', True);
  StringChangeEx(Result, '"', '\"', True);
  StringChangeEx(Result, #13, '\r', True);
  StringChangeEx(Result, #10, '\n', True);
  StringChangeEx(Result, #9, '\t', True);
end;

procedure InitializeWizard;
begin
  ServerPage := CreateInputQueryPage(
    wpSelectTasks,
    'Headless Web UI & Server Network Settings',
    'Optional: bind LoRA Forge to a custom IP address (LAN / VPN) or custom port.',
    'Keep 127.0.0.1 and port 7865 for local-only access, or specify a LAN/VPN IP (e.g. NetBird/Tailscale/WireGuard 100.x.x.x or 192.168.x.x) and an alternate port if 7865 is in use. Non-loopback bindings require a Bearer API Key.');
  ServerPage.Add('Bind IP Address (127.0.0.1, LAN/VPN IP, or 0.0.0.0):', False);
  ServerPage.Add('TCP Port (1-65535, default 7865):', False);
  ServerPage.Add('Bearer API Key (required if IP is not 127.0.0.1):', False);
  ServerPage.Values[0] := '127.0.0.1';
  ServerPage.Values[1] := '7865';
  ServerPage.Values[2] := '';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  BindHost, PortText, ApiKey: string;
  BindPort: Integer;
begin
  Result := True;
  if CurPageID = ServerPage.ID then
  begin
    BindHost := Trim(ServerPage.Values[0]);
    if BindHost = '' then
      BindHost := '127.0.0.1';
    PortText := Trim(ServerPage.Values[1]);
    ApiKey := Trim(ServerPage.Values[2]);

    BindPort := StrToIntDef(PortText, -1);
    if (BindPort < 1) or (BindPort > 65535) then
    begin
      MsgBox('Please enter a valid TCP port between 1 and 65535 (for example, 7865 or 8865).', mbError, MB_OK);
      Result := False;
      Exit;
    end;

    if (not IsLoopbackHost(BindHost)) and (ApiKey = '') then
    begin
      MsgBox('Binding to a non-loopback address (' + BindHost + ') requires a Bearer API Key to protect your server. Enter an API key or keep 127.0.0.1.', mbError, MB_OK);
      Result := False;
      Exit;
    end;
  end;
end;

procedure WriteServerConfig;
var
  ConfigDir, ConfigPath, BindHost, ApiKey, JsonText: string;
  BindPort: Integer;
  Customized: Boolean;
begin
  BindHost := Trim(ServerPage.Values[0]);
  if BindHost = '' then
    BindHost := '127.0.0.1';
  BindPort := StrToIntDef(Trim(ServerPage.Values[1]), 7865);
  if (BindPort < 1) or (BindPort > 65535) then
    BindPort := 7865;
  ApiKey := Trim(ServerPage.Values[2]);

  ConfigDir := ExpandConstant('{localappdata}\LoraForge');
  ConfigPath := ConfigDir + '\server.json';
  Customized := (BindHost <> '127.0.0.1') or (BindPort <> 7865) or (ApiKey <> '');

  // Preserve an existing custom server.json on silent or default-click upgrades
  if FileExists(ConfigPath) and (not Customized) then
    Exit;

  ForceDirectories(ConfigDir);
  JsonText := '{' + #13#10 +
    '  "host": "' + JsonEscape(BindHost) + '",' + #13#10 +
    '  "port": ' + IntToStr(BindPort) + ',' + #13#10;
  if ApiKey <> '' then
    JsonText := JsonText + '  "api_key": "' + JsonEscape(ApiKey) + '",' + #13#10;
  JsonText := JsonText +
    '  "allow_insecure_remote": false' + #13#10 +
    '}' + #13#10;

  SaveStringToFile(ConfigPath, JsonText, False);
end;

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
  if CurStep = ssPostInstall then
  begin
    WriteServerConfig;
    if WizardIsTaskSelected('addtopath') then
      EnvAddPath(ExpandConstant('{app}'));
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    EnvRemovePath(ExpandConstant('{app}'));
end;
