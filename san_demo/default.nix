{ inputs, pkgs, ... }:
inputs.flake-conventions.lib.mkHtmlPackage {
  inherit pkgs;
  meta = {
    description = "Interactive demonstration of sparsely activated networks and signal reconstruction";
    homepage = "https://pbizopoulos.github.io/sparsely-activated-networks/";
  };
  src = ./.;
}
