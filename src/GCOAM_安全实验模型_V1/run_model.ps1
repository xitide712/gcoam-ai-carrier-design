$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $MyInvocation.MyCommand.Path
$Candidates = @('python', 'py')
foreach ($Candidate in $Candidates) {
  try { & $Candidate "$Project\code\safety_model_v1.py" --project-root "$Project"; if ($LASTEXITCODE -eq 0) { exit 0 } } catch {}
}
throw '未找到带numpy的Python环境。现成结果仍可直接查看；如需重算，请先安装requirements.txt。'
