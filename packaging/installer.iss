; Scriba 1.0.0
; Per-user install, no elevation, bootstrap first-run environment, upgrade in place.

[Setup]
AppId=ba8cdf1e-a21f-428c-9833-338db643a689
AppName=Scriba
AppVersion=1.0.0
AppVerName=Scriba 1.0.0
AppPublisher=R0U5
AppPublisherURL=https://github.com/R0U5/Scriba
AppSupportURL=https://github.com/R0U5/Scriba/issues
AppUpdatesURL=https://github.com/R0U5/Scriba/releases
VersionInfoVersion=1.0.0
VersionInfoCompany=R0U5
VersionInfoDescription=Scriba Installer
DefaultDirName={localappdata}\Programs\Scriba
DefaultGroupName=Scriba
DisableProgramGroupPage=yes
DisableDirPage=auto
UsePreviousAppDir=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Scriba-Setup-1.0.0
SetupIconFile=assets\app.ico
WizardStyle=modern
WizardImageFile=assets\wizard.bmp
WizardSmallImageFile=assets\wizard_small.bmp
Compression=lzma2/max
SolidCompression=yes
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
UninstallDisplayIcon={app}\bootstrap.cmd
UninstallDisplayName=Scriba
ChangesAssociations=no
; Signing is off by default. Configure a sign tool in Inno, then uncomment:
;SignTool=signtool
;SignedUninstaller=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs restartreplace
Source: "..\dist\launcher.cmd"; DestDir: "{app}"; Flags: ignoreversion restartreplace
Source: "..\dist\version.json"; DestDir: "{app}"; Flags: ignoreversion restartreplace

[Icons]
Name: "{group}\Scriba"; Filename: "{app}\bootstrap.cmd"; WorkingDir: "{app}"; Comment: "Launch Scriba"
Name: "{autodesktop}\Scriba"; Filename: "{app}\bootstrap.cmd"; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "Launch Scriba"

[Run]
Filename: "{app}\bootstrap.cmd"; Description: "{cm:LaunchProgram,Scriba}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
procedure WriteVersionInfoFile;
var
  VersionInfo: String;
  VersionInfoFile: String;
  Timestamp: String;
begin
  Timestamp := GetDateTimeString('yyyy-mm-dd hh:nn:ss', '-', ':');
  VersionInfo := '{' + #13#10 +
                 '  "app": "scriba",' + #13#10 +
                 '  "version": "1.0.0",' + #13#10 +
                 '  "installed": "' + Timestamp + '",' + #13#10 +
                 '  "appid": "ba8cdf1e-a21f-428c-9833-338db643a689",' + #13#10 +
                 '  "needsNetwork": true,' + #13#10 +
                 '  "needsGpu": true' + #13#10 +
                 '}';
  VersionInfoFile := ExpandConstant('{app}\version.json');
  ForceDirectories(ExpandConstant('{app}'));
  SaveStringToFile(VersionInfoFile, VersionInfo, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteVersionInfoFile;
  end;
end;