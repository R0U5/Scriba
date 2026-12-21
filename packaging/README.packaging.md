# Scriba 1.0.0 - Windows packaging

Download: [Scriba-Setup-1.0.0.exe](https://github.com/R0U5/Scriba/releases/download/v1.0.0/Scriba-Setup-1.0.0.exe)

## Summary

- Stack: local Python transcription CLI/web app. The installer does not freeze PyTorch/NeMo; it installs the app into a per-user virtual environment on first run and starts the CLI or web UI.
- Launcher: `bootstrap.cmd` (launcher target) runs `bootstrap.ps1` with `-ExecutionPolicy Bypass` for that file only, enforces a single-instance mutex, installs Python/dependencies when needed, logs, and supports `--version` and pass-through CLI arguments.
- Installer: Inno Setup 6.x, per-user install under `%LOCALAPPDATA%\Programs\Scriba`, no elevation, real uninstaller, same AppId for in-place upgrades, `%APPDATA%` and `%LOCALAPPDATA%\Scriba` data preserved on uninstall.
- Validation: static checks and the Linux build flow pass with a stub Inno compiler; the real Inno compile and full Windows install/uninstall matrix are not run here, so status is `build-draft` until the Windows host runs `build.ps1` and `validate.ps1`. A clean-VM check has not been run; call it out when the matrix lands.
- Must supply: a code-signing certificate if you want to remove the SmartScreen warning; otherwise ship unsigned with this note. WebView2 is not used. Network is required for Python/dependencies on first run and for model weights; the app itself is local.

## First run / GPU extras

- Base install: `faster-whisper` plus CPU/CUDA runtime as detected. If `nvidia-smi` is present, the `cuda` extra is installed.
- Parakeet/Canary-Qwen need PyTorch/NeMo. Run the installed `bootstrap.cmd --Nvidia` to add the `nvidia` extra; this is a several-GB download.
- Model weights are downloaded on first use (Whisper large-v3 is about 3 GB). The app shows progress; later runs use the cache.
- CLI pass-through: `bootstrap.cmd transcribe <url>` runs the CLI; no arguments starts the web UI.

## SmartScreen / unsigned note

This installer is not code-signed (unless a signing certificate is supplied). Windows may show "Windows protected your PC" or a SmartScreen warning. If you trust the source, choose "More info" -> "Run anyway".

## Verify the download

```powershell
Get-FileHash .\Scriba-Setup-1.0.0.exe -Algorithm SHA256
```

Compare the result with `SHA256SUMS.txt` published with the release. The hash must match exactly.

Note: installer hashes vary between builds by design (`builtUtc` and Inno timestamps). Always verify against the `SHA256SUMS.txt` published with the exact installer.

## Install / upgrade / uninstall

- Per-user install to `%LOCALAPPDATA%\Programs\Scriba` (no UAC prompt).
- In-place upgrade keeps the same AppId and rewrites `version.json`.
- Remove from Settings -> Apps -> Installed apps. `%APPDATA%` and `%LOCALAPPDATA%\Scriba` data are never deleted by the uninstaller.
- Desktop shortcut is optional; Start Menu entry always created.
- Launch from Start Menu, Desktop shortcut (if selected), or `bootstrap.cmd`.

## Logs and diagnostics

Logs: `%LOCALAPPDATA%\Scriba\logs\bootstrap.log` and the app's own log under `%LOCALAPPDATA%\Scriba`.

Run the installed `bootstrap.cmd --version` to verify the environment/entry point (exit 0 = OK).

## Requirements

Windows 10/11 x64. No developer tools or user-installed Python are required for normal use: the bootstrap installs Python 3.12 via winget if absent and creates an isolated venv. Network is required on first run for Python/dependencies and model weights. GPU acceleration is optional; CPU works with faster-whisper.

## Development launcher

The repo's source remains the development entry point (`python -m scriba` / `pip install -e .`). The packaged build uses the bootstrap so end users do not need a pre-configured Python environment.