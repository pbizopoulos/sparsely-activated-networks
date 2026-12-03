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
  doInstallCheck = true;
  format = "wheel";
  installCheckPhase = ''
    runHook preInstallCheck
    PYTHONPATH="$out/${python.sitePackages}:$PYTHONPATH" ${python.interpreter} -m pytest -q -p no:cacheprovider --import-mode=importlib ${./test_main.py}
    runHook postInstallCheck
  '';
  meta.description = "Read and write physiological waveform and annotation data in Python";
  nativeInstallCheckInputs = [ python.pkgs.pytest ];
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
    hash = "sha256-8ZBVgdR2gict/bzyzMmITvdUHy83Enan8G0cxmuqbzA=";
    python = "py3";
  };
  version = "5.16.0";
})
