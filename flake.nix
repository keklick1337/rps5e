# RustPS5Emu (RPS5E)
# Copyright (C) 2026 Vladislav Tislenko aka keklick1337
# SPDX-License-Identifier: GPL-2.0-only
#
# NixOS package.
{
  description = "A PlayStation 5 emulator written in Rust";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;
      manifest = builtins.fromTOML (builtins.readFile ./Cargo.toml);

      runtimeLibraries = with pkgs; [
        alsa-lib
        ffmpeg-headless
        libGL
        libopus
        libxkbcommon
        sdl3
        vulkan-loader
        wayland
        libx11
        libxcursor
        libxi
        libxrandr
      ];

      libraryPath = lib.makeLibraryPath runtimeLibraries;

      rps5e = pkgs.rustPlatform.buildRustPackage {
        pname = "rps5e";
        version = manifest.workspace.package.version;
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./Cargo.toml
            ./Cargo.lock
            ./crates
            ./assets
            ./packaging
            ./rps5e-input.example.toml
          ];
        };

        cargoLock.lockFile = ./Cargo.lock;
        cargoBuildFlags = [
          "--package"
          "rps5e-cli"
          "--bin"
          "rps5e"
          "--bin"
          "rps5e-cli"
        ];

        nativeBuildInputs = with pkgs; [
          makeWrapper
          pkg-config
        ];
        buildInputs = [ pkgs.openssl ] ++ runtimeLibraries;

        doCheck = false;

        installPhase = ''
          runHook preInstall
          install -Dm755 target/${pkgs.stdenv.hostPlatform.rust.rustcTarget}/release/rps5e $out/bin/rps5e
          install -Dm755 target/${pkgs.stdenv.hostPlatform.rust.rustcTarget}/release/rps5e-cli $out/bin/rps5e-cli
          install -Dm644 packaging/rps5e.desktop $out/share/applications/rps5e.desktop
          for icon in assets/icons/rps5e-*.png; do
            size="''${icon##*rps5e-}"
            size="''${size%.png}"
            install -Dm644 "$icon" "$out/share/icons/hicolor/''${size}x''${size}/apps/rps5e.png"
          done
          install -Dm644 assets/rps5e-logo.svg $out/share/icons/hicolor/scalable/apps/rps5e.svg
          runHook postInstall
        '';

        postInstall = ''
          for program in rps5e rps5e-cli; do
            wrapProgram $out/bin/$program \
              --prefix LD_LIBRARY_PATH : ${libraryPath}
          done
        '';

        doInstallCheck = true;
        installCheckPhase = ''
          runHook preInstallCheck
          $out/bin/rps5e-cli --version
          runHook postInstallCheck
        '';

        meta = {
          description = "A PlayStation 5 emulator written in Rust";
          homepage = manifest.workspace.package.homepage;
          license = lib.licenses.gpl2Only;
          mainProgram = "rps5e";
          platforms = [ system ];
        };
      };
    in
    {
      packages.${system}.default = rps5e;
    };
}
