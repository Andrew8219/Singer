; Windows installer for Singer (Inno Setup 6), 2026-09-28.
;
; Build dist\Singer first (tools\build_exe.py), then:
;   "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" /DAppVersion=0.1.0 tools\singer.iss
; Result: dist\Singer-<version>-setup.exe.  GitHub Actions does both steps
; (.github/workflows/build.yml).
;
; Installs for the current user (no administrator prompt) into
; %LOCALAPPDATA%\Programs\Singer; the app keeps what it writes in the user's
; folders anyway (Documents\Singer\Songs, %USERPROFILE%\.singer), so an
; uninstall or an update never touches songs, takes or settings.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppId={{6C0F3B7E-5A3D-4E8B-9C21-5E4B1F7A2D90}
AppName=Singer
AppVersion={#AppVersion}
AppPublisher=Andrew8219
AppPublisherURL=https://github.com/Andrew8219/Singer
AppSupportURL=https://github.com/Andrew8219/Singer/issues
LicenseFile=..\LICENSE
DefaultDirName={autopf}\Singer
DefaultGroupName=Singer
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Singer-{#AppVersion}-setup
SetupIconFile=..\singer\assets\singer.ico
UninstallDisplayIcon={app}\Singer.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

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
