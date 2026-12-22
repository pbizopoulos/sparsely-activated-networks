{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      artifacts = {
        packages = {
          generate_paper.files = [ "ms.pdf" ];
          san_demo.role = "server";
          wfdb.role = "cli";
        };
        repository = "github.com/pbizopoulos/sparsely-activated-networks";
      };
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
