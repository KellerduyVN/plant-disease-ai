param(
    [switch]$RequireInference,
    [switch]$RequireCamera,
    [int]$Port = 8501
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$entryPoint = Join-Path $repoRoot 'app\main.py'
$requirementsFile = Join-Path $repoRoot 'requirements.txt'
$venvPython = Join-Path $repoRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $entryPoint -PathType Leaf)) {
    Write-Error "App entry point is missing: $entryPoint"
    exit 2
}
if (-not (Test-Path -LiteralPath $requirementsFile -PathType Leaf)) {
    Write-Error "Dependency manifest is missing: $requirementsFile"
    exit 2
}

$pythonCommand = $null
$pythonPrefix = @()
if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
    $pythonCommand = $venvPython
    Write-Host "Using repository virtual environment: $venvPython"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonCommand = 'py'
    $pythonPrefix = @('-3.12')
    Write-Host 'Using Python Launcher selection: Python 3.12 (no repository .venv found).'
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCommand = 'python'
    Write-Warning 'No repository .venv or Python Launcher found; checking PATH Python.'
} else {
    Write-Error 'Python was not found. Install Python 3.12 and retry; this script does not install software.'
    exit 2
}

$versionText = & $pythonCommand @pythonPrefix -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
if ($LASTEXITCODE -ne 0) {
    Write-Error 'Could not run the selected Python interpreter.'
    exit 2
}
if ($versionText -notmatch '^3\.(11|12)\.') {
    Write-Error "This project supports Python 3.11 and 3.12; selected interpreter is $versionText. Use py -3.12 -m venv .venv, then run this script again."
    exit 2
}
if ($versionText -match '^3\.11\.') {
    Write-Warning 'Using Python 3.11 from the repository virtual environment; dependency pins will be checked before startup. Python 3.12 remains the default when no .venv exists.'
}
Write-Host "Python version: $versionText"

$moduleRequirements = @(
    @{ Module = 'streamlit'; Distribution = 'streamlit'; Role = 'application startup' },
    @{ Module = 'numpy'; Distribution = 'numpy'; Role = 'inference adapter and application services' },
    @{ Module = 'PIL'; Distribution = 'Pillow'; Role = 'image upload and preview' }
)
if ($RequireInference) {
    $moduleRequirements += @{ Module = 'tensorflow'; Distribution = 'tensorflow'; Role = 'loading a trained Keras checkpoint' }
}
if ($RequireCamera) {
    $moduleRequirements += @{ Module = 'streamlit_webrtc'; Distribution = 'streamlit-webrtc'; Role = 'continuous browser camera in the optional demo' }
}

$missingModules = @()
foreach ($dependency in $moduleRequirements) {
    & $pythonCommand @pythonPrefix -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$($dependency.Module)') else 1)" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        $missingModules += $dependency
    }
}

if ($missingModules.Count -gt 0) {
    Write-Host 'Required dependencies are missing:' -ForegroundColor Yellow
    foreach ($dependency in $missingModules) {
        Write-Host "  - $($dependency.Distribution): $($dependency.Role)"
    }
    Write-Host ''
    Write-Host 'After reviewing the pinned dependencies, install manually in the project environment:'
    Write-Host '  py -3.12 -m venv .venv'
    Write-Host '  .\.venv\Scripts\python.exe -m pip install --upgrade pip'
    Write-Host '  .\.venv\Scripts\python.exe -m pip install -r requirements.txt'
    if ($RequireCamera -and ($missingModules.Module -contains 'streamlit_webrtc')) {
        Write-Host '  .\.venv\Scripts\python.exe -m pip install streamlit-webrtc'
    }
    Write-Host 'Then run: .\scripts\run_app.ps1'
    exit 3
}

$versionScript = "import importlib.util as u, importlib.metadata as m, json; names={'streamlit':'streamlit','numpy':'numpy','PIL':'Pillow','tensorflow':'tensorflow','yaml':'PyYAML','matplotlib':'matplotlib','streamlit_webrtc':'streamlit-webrtc'}; print(json.dumps({mod:m.version(dist) for mod,dist in names.items() if u.find_spec(mod)}))"
$versionOutput = & $pythonCommand @pythonPrefix -c $versionScript
if ($LASTEXITCODE -eq 0) {
    Write-Host "Detected package versions: $versionOutput"
    $installedVersions = $versionOutput | ConvertFrom-Json
    $expectedVersions = @{ streamlit = '1.66.1'; numpy = '1.26.4'; PIL = '12.3.0'; yaml = '6.0.3'; tensorflow = '2.21.0' }
    foreach ($moduleName in $expectedVersions.Keys) {
        $actual = $installedVersions.PSObject.Properties[$moduleName].Value
        if ($actual -and $actual -ne $expectedVersions[$moduleName]) {
            Write-Warning "$moduleName version $actual differs from the project pin $($expectedVersions[$moduleName]); startup may work, but ML compatibility is unverified."
        }
    }
}

if (-not $RequireInference) {
    & $pythonCommand @pythonPrefix -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('tensorflow') else 1)" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Warning 'TensorFlow is unavailable. The UI can start, but model inference will not work until it is installed and a valid checkpoint is present.'
    }
}

if (Test-NetConnection -ComputerName 127.0.0.1 -Port $Port -InformationLevel Quiet) {
    [Console]::Error.WriteLine("ERROR: Port $Port is already in use. Leave the existing process running and retry with -Port <free-port>.")
    exit 4
}

Write-Host "Starting Streamlit: $entryPoint (port $Port)"
Push-Location $repoRoot
try {
    & $pythonCommand @pythonPrefix -m streamlit run $entryPoint --server.port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
