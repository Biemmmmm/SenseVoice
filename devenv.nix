{ pkgs, ... }:

{
  name = "sensevoice-cpu-asr";

  cachix.enable = false;
  dotenv.enable = true;

  languages.python = {
    enable = true;
    package = pkgs.python312;
    uv.enable = true;
  };

  packages = with pkgs; [
    cmake
    ffmpeg-headless
    libsndfile
    pkg-config
    stdenv.cc
  ];

  env = {
    PYTHONUNBUFFERED = "1";
    PYTHONDONTWRITEBYTECODE = "1";
    SENSEVOICE_DEVICE = "cpu";
    SENSEVOICE_HOST = "127.0.0.1";
    SENSEVOICE_PORT = "50000";
    UV_HTTP_TIMEOUT = "300";
    UV_CONCURRENT_DOWNLOADS = "2";
  };

  processes.api.exec = "uv run uvicorn api:app --host 127.0.0.1 --port 50000";

  scripts = {
    check.exec = "uv run ruff check api.py sensevoice_service torchaudio tests && uv run pytest -q";
    serve.exec = "uv run uvicorn api:app --host \"$SENSEVOICE_HOST\" --port \"$SENSEVOICE_PORT\"";
  };

  enterShell = ''
    echo "SenseVoice CPU ASR environment ready"
    echo "  serve            -> start API on 127.0.0.1:50000"
    echo "  check            -> run static checks and tests"
  '';
}
