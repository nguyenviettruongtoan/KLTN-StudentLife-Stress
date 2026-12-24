# Trust only this project for this invocation; no global safe.directory change.
$taskRepository = (Split-Path -Parent $PSScriptRoot)
$taskGit = Join-Path $taskRepository '.tools/git/cmd/git.exe'
if (-not (Test-Path -LiteralPath $taskGit)) {
    $taskGit = (Get-Command git -ErrorAction Stop).Source
}
& $taskGit -c "safe.directory=$taskRepository" -C $taskRepository @args
exit $LASTEXITCODE
