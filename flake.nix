{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      artifacts = {
        otherPackages = [
          "san_demo"
          "wfdb"
        ];
        packages.generate_paper = [ "ms.pdf" ];
        repository = "github.com/pbizopoulos/sparsely-activated-networks";
      };
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
