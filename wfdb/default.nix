{ pkgs, pname }:
let
  physionet = python.pkgs.buildPythonPackage (finalAttrs: {
    format = "wheel";
    pname = "physionet";
    propagatedBuildInputs = [
      python.pkgs.boto3
      python.pkgs.fsspec
      python.pkgs.openpyxl
      python.pkgs.pandas
      python.pkgs.requests
      python.pkgs.tqdm
    ];
    pythonImportsCheck = [ finalAttrs.pname ];
    src = pkgs.fetchPypi {
      inherit (finalAttrs) pname version;
      dist = "py3";
      format = "wheel";
      hash = "sha256-IGKwuDhKwa7U5c3st5JxzRlXBj8VM4FAPasqxkFXylw=";
      python = "py3";
    };
    version = "0.11.0";
  });
  python = pkgs.python3;
in
python.pkgs.buildPythonPackage (finalAttrs: {
  inherit pname;
  format = "wheel";
  meta.description = "Read and write physiological waveform and annotation data in Python";
  propagatedBuildInputs = [
    physionet
    python.pkgs.aiohttp
    python.pkgs.matplotlib
    python.pkgs.scipy
    python.pkgs.soundfile
  ];
  pythonImportsCheck = [ finalAttrs.pname ];
  src = pkgs.fetchPypi {
    inherit (finalAttrs) pname version;
    dist = "py3";
    format = "wheel";
    hash = "sha256-kMrJg9HNYzeP6BEwAGFSxd0qDEtdHtEcmu/UaQvdOkg=";
    python = "py3";
  };
  version = "6.2.0";
})
