Option Explicit
Dim shell
Set shell = CreateObject("WScript.Shell")
shell.Run "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""E:\gemini-neko-pet\scripts\launch_pet.ps1""", 0, False
Set shell = Nothing
