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
  meta = {
    description = "Read and write physiological waveform and annotation data in Python";
    homepage = "https://wfdb.readthedocs.io/en/latest/";
    mainProgram = pname;
  };
  propagatedBuildInputs = [
    physionet
    python.pkgs.aiohttp
    python.pkgs.matplotlib
    python.pkgs.scipy
    python.pkgs.soundfile
  ];
  src = pkgs.fetchPypi {
    inherit (finalAttrs) pname version;
    dist = "py3";
    format = "wheel";
    hash = "sha256-oljQV7g4R5cFK0zOkt2HAG5xHrRSV6xYtxJiZrH660E=";
    python = "py3";
  };
  version = "6.3.0";
})
