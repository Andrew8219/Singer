; Windows installer for Singer (Inno Setup 6), 2026-09-28.
;
; Build dist\Singer first (tools\build_exe.py), then:
;   ISCC.exe /DAppVersion=0.2.0 tools\singer.iss
; Result: dist\Singer-<version>-windows-x64-setup.exe. GitHub Actions does both steps
; (.github/workflows/build.yml).
;
; Installs for the current user (no administrator prompt) into
; %LOCALAPPDATA%\Programs\Singer; the app keeps what it writes in the user's
; folders anyway (Documents\Singer\Songs, %USERPROFILE%\.singer), so an
; uninstall or an update never touches songs, takes or settings.

#ifndef AppVersion
  #error AppVersion must be supplied by the release build
#endif

[Setup]
AppId={{6C0F3B7E-5A3D-4E8B-9C21-5E4B1F7A2D90}
AppName=Singer
AppVersion={#AppVersion}
AppPublisher=Singer
DefaultDirName={autopf}\Singer
DefaultGroupName=Singer
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Singer-{#AppVersion}-windows-x64-setup
SetupIconFile=..\singer\assets\singer.ico
UninstallDisplayIcon={app}\Singer.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\Singer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Singer"; Filename: "{app}\Singer.exe"
Name: "{group}\{cm:UninstallProgram,Singer}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Singer"; Filename: "{app}\Singer.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Singer.exe"; Description: "{cm:LaunchProgram,Singer}"; Flags: nowait postinstall skipifsilent
