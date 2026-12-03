# Launch this project's virtual environment through its Windows short path.
# This avoids native DLL loader path limits in deeply nested checkouts.
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $PythonArguments
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot

if (-not ('EcxEnvironment.NativePaths' -as [type])) {
    Add-Type -Namespace EcxEnvironment -Name NativePaths -MemberDefinition @'
[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
public static extern uint GetShortPathName(
    string longPath, System.Text.StringBuilder shortPath, uint bufferLength);
'@
}

$shortPath = New-Object System.Text.StringBuilder 32768
$length = [EcxEnvironment.NativePaths]::GetShortPathName(
    $projectRoot, $shortPath, $shortPath.Capacity
)
if ($length -eq 0 -or $length -ge $shortPath.Capacity) {
    throw 'Cannot obtain the project short path. Use a shorter checkout path and recreate .venv there.'
}
$python = Join-Path $shortPath.ToString() '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project Python is missing. Create .venv with 64-bit CPython 3.12 first; see docs/DEVELOPMENT_ENVIRONMENT.md.'
}
if ($shortPath.Length -gt 120) {
    throw 'This filesystem does not provide a sufficiently short project alias. Use a shorter checkout path and recreate .venv there.'
}

& $python @PythonArguments
exit $LASTEXITCODE
