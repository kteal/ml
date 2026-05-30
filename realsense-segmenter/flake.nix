{
  description = "Real-time object segmentation and classification for Intel RealSense cameras";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs, ... }:
    let
      supportedSystems = [
        "aarch64-linux"
        "x86_64-linux"
      ];

      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;

      pythonFor =
        pkgs:
        pkgs.python312.override {
          packageOverrides = final: prev: {
            opencv4 = prev.opencv4.override { enableGtk3 = true; };

            pyrealsense2 = prev.pyrealsense2.overrideAttrs (old: {
              postPatch =
                (old.postPatch or "")
                + ''
                  substituteInPlace wrappers/python/pyrs_frame.cpp \
                    --replace-fail \
                      '.def_property_readonly("data", get_frame_data, "Data from the frame handle. Identical to calling get_data.", py::keep_alive<0, 1>())' \
                      '.def_property_readonly("data", py::cpp_function(get_frame_data, py::keep_alive<0, 1>()), "Data from the frame handle. Identical to calling get_data.")'
                '';
            });
          };
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pythonFor pkgs;
          py = python.pkgs;
        in
        rec {
          realsense-segmenter = py.buildPythonApplication {
            pname = "realsense-segmenter";
            version = "0.1.0";
            src = ./.;
            pyproject = true;

            build-system = [
              py.setuptools
            ];

            dependencies = [
              py.numpy
              py.opencv4
              py.pyrealsense2
              py.ultralytics
            ];

            pythonRemoveDeps = [
              "pyrealsense2"
            ];

            pythonImportsCheck = [
              "realsense_segmenter"
            ];
          };

          default = realsense-segmenter;
        }
      );

      apps = forAllSystems (
        system:
        let
          package = self.packages.${system}.default;
        in
        {
          default = {
            type = "app";
            program = "${package}/bin/realsense-segmenter";
          };
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          package = self.packages.${system}.default;
          python = (pythonFor pkgs).withPackages (ps: [
            ps.numpy
            ps.opencv4
            ps.pip
            ps.pyrealsense2
            ps.setuptools
            ps.ultralytics
          ]);
        in
        {
          default = pkgs.mkShell {
            packages = [
              package
              python
              pkgs.librealsense
              pkgs.ruff
            ];

            shellHook = ''
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              echo "RealSense segmenter dev shell"
              echo "Run: realsense-segmenter"
            '';
          };
        }
      );
    };
}
