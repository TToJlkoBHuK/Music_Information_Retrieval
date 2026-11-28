; Установщик «Расшифровки нот» (#45). Собирается командой run app-dist,
; когда установлен Inno Setup 6.3+: winget install JRSoftware.InnoSetup
;
; Ставится в папку пользователя без прав администратора: программа сама
; дописывает в свой Python распознавание звука (pip), и папка должна быть
; доступна на запись.

#ifndef AppVersion
  #define AppVersion "0.7.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\MIR"
#endif
#define AppName "Расшифровка нот"

[Setup]
AppId={{8F3C2A51-6B0E-4E43-9C2D-5A7E1F0B9D21}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=TToJlkoBHuK
AppPublisherURL=https://github.com/TToJlkoBHuK/Music_Information_Retrieval
DefaultDirName={autopf}\MIR
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputBaseFilename=MIR-setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
SetupIconFile=..\resources\icons\mir.ico
UninstallDisplayIcon={app}\MIR.exe
InfoAfterFile={#SourceDir}\README.txt

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: ".mir-dist"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\MIR.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\MIR.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MIR.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; PyTorch, поставленный из программы, установщик не знает по именам файлов.
Type: filesandordirs; Name: "{app}\python"
