# DuelloWeb

Browser-based GUI for [Duello](https://github.com/mlund/duello) -- compute osmotic second virial coefficients (B2) and dissociation constants (Kd) for rigid macromolecules using WebGPU.

[![Run in Browser](https://img.shields.io/badge/Run_in_Browser!-WebGPU-orange?style=for-the-badge&logo=webassembly)](https://mlund.github.io/duello-web/)

## Run in Browser

Visit **https://mlund.github.io/duello-web/** (requires a WebGPU-capable browser: Chrome 113+, Edge 113+, or Safari 18+).

This opens the newest release. Every release stays available, unchanged, at
`https://mlund.github.io/duello-web/vX.Y.Z/` for reproducing earlier results; switch
with the version menu in the header, which also shows the duello version the release
was built with.

## Releasing

DuelloWeb is versioned on its own; the duello it uses is pinned in `Cargo.toml` and
`Cargo.lock`. Set `version` in `Cargo.toml`, commit, and push a matching tag (`vX.Y.Z`). The deploy
workflow builds that tag once, attaches the build to the GitHub release, and republishes
the site with all releases.

## Run Locally

### Native Desktop App

```sh
cargo run --release
```

Runs as a native desktop application with GPU acceleration. Without a GPU,
scans run exact pairs on the CPU, more slowly.

### WASM Development Server

Requires [Trunk](https://trunkrs.dev/):

```sh
cargo install trunk
rustup target add wasm32-unknown-unknown
trunk serve
```

Opens at http://127.0.0.1:8080/. Use `trunk serve --release` for an optimized build.

> **Safari users:** Use `http://127.0.0.1:8080/` (not `localhost`).
> Safari requires a secure context for WebGPU, and `127.0.0.1` is treated as secure while `localhost` is not.

## Features

- Upload PDB files or fetch directly from RCSB by PDB ID
- Coarse-grain with CALVADOS 3, Kim-Hummer, or Pasquier force fields
- GPU-accelerated 6D angular scan via WebGPU (browser) or wgpu (native)
- Interactive PMF plot with free energy and average energy
- Reports B2, reduced B2, Kd, molecular weights, and net charges
- Download CG structures (.xyz), topology (.yaml), and PMF data (.csv)
