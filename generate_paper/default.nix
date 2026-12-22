{ inputs, pkgs, ... }:
let
  python = pkgs.python3;
in
inputs.flake-conventions.lib.mkPythonPackage {
  inherit pkgs;
  executable = true;
  meta = {
    description = "Sparsely activated networks";
    homepage = "https://arxiv.org/abs/1907.06592";
    longDescription = ''
      Publication: https://ieeexplore.ieee.org/abstract/document/9072295/
      Project website: https://pbizopoulos.github.io/sparsely-activated-networks/
    '';
  };
  nativeCheckInputs = [
    python.pkgs.pandas-stubs
    python.pkgs.scipy-stubs
  ];
  propagatedBuildInputs = [
    inputs.flake-conventions.packages.${pkgs.stdenv.hostPlatform.system}.manuscript
    inputs.self.packages.${pkgs.stdenv.hostPlatform.system}.wfdb
    python.pkgs.torchvision
  ];
  src = ./.;
}
