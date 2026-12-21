{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      artifacts = {
        packages.generate_paper = [ "ms.pdf" ];
        repository = "github.com/pbizopoulos/sparsely-activated-networks";
        roles = {
          san_demo = "server";
          wfdb = "cli";
        };
      };
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
