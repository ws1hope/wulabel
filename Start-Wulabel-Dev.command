#!/bin/zsh -l
set -e

cd -- "${0:A:h}/apps/desktop"

# Finder 启动的终端也能找到 rustup 安装的工具链。
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"

if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
  print -u2 '请先安装 Node.js 22 或更高版本。'
  exit 1
fi

if ! cargo --version >/dev/null 2>&1 || ! rustc --version >/dev/null 2>&1; then
  print -u2 '请先用 rustup 安装 Rust stable 工具链。'
  exit 1
fi

if [[ ! -x node_modules/.bin/tauri ]]; then
  npm install
fi

exec npm run tauri dev -- "$@"
