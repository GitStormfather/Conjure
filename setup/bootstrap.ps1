# Automated Judge - first step of the setup.
# Finds a Python 3.10-3.13 that is already on this computer (preferring the one that already has the most of the
# libraries this program uses, so nothing is downloaded twice), or offers to install Python into a folder you pick.
# Then it makes the program's own environment (venv) on top of that Python and opens the setup window.
# -ListPythons: only show the Pythons it would choose from, change nothing.
param([switch]$ListPythons)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
$App = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $App "venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$PyVersion = "3.12.10"
$PyUrl = "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-amd64.exe"

function Say($text) { Write-Host $text }
function Ask($text, $title = "Automated Judge setup") {
    return [System.Windows.Forms.MessageBox]::Show($text, $title, "YesNo", "Question") -eq "Yes"
}
function Tell($text, $icon = "Information") {
    [void][System.Windows.Forms.MessageBox]::Show($text, "Automated Judge setup", "OK", $icon)
}

# ---- a Python this program can use: 3.10-3.13 with tkinter (the windows) and venv -------------------------------
$Probe = @'
import sys, importlib.util as u
ok = (3, 10) <= sys.version_info[:2] <= (3, 13) and u.find_spec("tkinter") is not None and u.find_spec("venv") is not None
have = sum(u.find_spec(m) is not None for m in ("torch", "transformers", "faster_whisper", "av", "numpy", "PIL", "ddgs"))
print("%d %d %d.%d %s" % (ok, have, sys.version_info[0], sys.version_info[1], sys.executable))
'@
$ProbeFile = Join-Path $env:TEMP "judge_python_probe.py"
Set-Content -Path $ProbeFile -Value $Probe -Encoding ASCII

function Test-Python($exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $null }
    if ($exe -like "*\WindowsApps\*") { return $null }          # the Microsoft Store stub, not a real Python
    try {
        $out = & $exe -I $ProbeFile 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        $parts = "$out".Trim().Split(" ", 4)
        if ($parts[0] -ne "1") { return $null }
        return [pscustomobject]@{ Exe = $parts[3]; Have = [int]$parts[1]; Version = $parts[2] }
    } catch { return $null }
}

function Find-Pythons {
    $seen = @{}; $list = @()
    $cands = @()
    try { $cands += (& py -0p 2>$null) | ForEach-Object { ($_ -split "\s+")[-1] } } catch {}
    try { $cands += (& where.exe python 2>$null) } catch {}
    foreach ($root in @("HKCU:\Software\Python\PythonCore", "HKLM:\Software\Python\PythonCore", "HKLM:\Software\WOW6432Node\Python\PythonCore")) {
        if (Test-Path $root) {
            Get-ChildItem $root -ErrorAction SilentlyContinue | ForEach-Object {
                $ip = Join-Path $_.PSPath "InstallPath"
                if (Test-Path $ip) {
                    $v = (Get-ItemProperty $ip -ErrorAction SilentlyContinue)
                    if ($v.ExecutablePath) { $cands += $v.ExecutablePath }
                    elseif ($v.'(default)') { $cands += (Join-Path $v.'(default)' "python.exe") }
                }
            }
        }
    }
    foreach ($pat in @("$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe", "C:\Python3*\python.exe", "$env:ProgramFiles\Python3*\python.exe")) {
        $cands += (Get-ChildItem $pat -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    }
    foreach ($c in $cands) {
        if (-not $c) { continue }
        $key = "$c".Trim().ToLower()
        if ($seen.ContainsKey($key)) { continue }
        $seen[$key] = 1
        $p = Test-Python "$c".Trim()
        if ($p -and -not $seen.ContainsKey("exe:" + $p.Exe.ToLower())) { $seen["exe:" + $p.Exe.ToLower()] = 1; $list += $p }
    }
    return $list
}

if ($ListPythons) {
    Find-Pythons | Sort-Object -Property @{Expression = "Have"; Descending = $true}, @{Expression = "Version"; Descending = $true} |
        ForEach-Object { "{0}  Python {1}  ({2} of 7 libraries)" -f $_.Exe, $_.Version, $_.Have }
    exit 0
}
Say "Automated Judge setup"
Say "======================"
$Ready = (Test-Path $VenvPy) -and (Test-Python $VenvPy)
if ($Ready) {
    Say "The program's Python environment is already here: $Venv"
} else {
    if (Test-Path $Venv) {
        Say "The venv folder is not usable (made with another Python?) - making it again."
        Remove-Item -Recurse -Force $Venv
    }
    Say "Looking for Python on this computer..."
    $found = @(Find-Pythons | Sort-Object -Property @{Expression = "Have"; Descending = $true}, @{Expression = "Version"; Descending = $true})
    $base = $null
    if ($found.Count -gt 0) {
        $best = $found[0]
        Say ("Found: " + (($found | ForEach-Object { "$($_.Exe) (Python $($_.Version), $($_.Have) of 7 libraries already installed)" }) -join "`n       "))
        if (Ask ("Use this Python?`n`n$($best.Exe)`nPython $($best.Version), already has $($best.Have) of the 7 libraries this program uses.`n`nLibraries it already has are used as they are, not downloaded again.`n`n(No = pick a different python.exe)")) {
            $base = $best.Exe
        } else {
            $dlg = New-Object System.Windows.Forms.OpenFileDialog
            $dlg.Title = "Pick python.exe (Python 3.10 to 3.13)"; $dlg.Filter = "python.exe|python.exe"
            if ($dlg.ShowDialog() -eq "OK") {
                $p = Test-Python $dlg.FileName
                if ($p) { $base = $p.Exe } else { Tell "That Python cannot be used: it must be version 3.10 to 3.13 and include tkinter." "Warning" }
            }
        }
    }
    if (-not $base) {
        if (-not (Ask "No usable Python (3.10 to 3.13) was found.`n`nDownload Python $PyVersion from python.org (about 25 MB) and install it into a folder you choose?`n`nIt is installed for your user only and is not added to PATH.")) {
            Tell "Setup stopped. Install Python 3.10-3.13 (python.org), then run Setup again." "Warning"; exit 1
        }
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        $dlg.Description = "Folder to install Python into (a new 'Python312' folder is made inside it)"
        $dlg.SelectedPath = $App
        if ($dlg.ShowDialog() -ne "OK") { Tell "Setup stopped." "Warning"; exit 1 }
        $target = Join-Path $dlg.SelectedPath "Python312"
        $inst = Join-Path $env:TEMP "python-$PyVersion-amd64.exe"
        Say "Downloading $PyUrl ..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        (New-Object Net.WebClient).DownloadFile($PyUrl, $inst)
        Say "Installing Python into $target ..."
        $pyArgs = @("/quiet", "InstallAllUsers=0", "TargetDir=`"$target`"", "PrependPath=0", "Include_launcher=0", "Include_test=0",
                  "Include_doc=0", "Shortcuts=0", "AssociateFiles=0", "Include_tcltk=1", "Include_pip=1")
        $p = Start-Process -FilePath $inst -ArgumentList $pyArgs -Wait -PassThru
        Remove-Item $inst -ErrorAction SilentlyContinue
        $exe = Join-Path $target "python.exe"
        $ok = Test-Python $exe
        if (-not $ok) { Tell "Python did not install correctly (installer exit code $($p.ExitCode))." "Error"; exit 1 }
        $base = $ok.Exe
    }
    Say "Making the program's environment in $Venv (it can see the libraries $base already has)..."
    & $base -m venv --system-site-packages $Venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) { Tell "Could not make the venv folder with $base." "Error"; exit 1 }
}
Remove-Item $ProbeFile -ErrorAction SilentlyContinue
Say "Opening the setup window..."
& $VenvPy (Join-Path $App "setup_wizard.py")
exit $LASTEXITCODE
